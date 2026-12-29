"""Experiment #011 (v2): Real 7B/8B Apple Silicon (M5 Pro MLX) LoRASkillBank Benchmark.

Ports the Lazarus v3/v4 Fast-Weight Skill Bank (`LoRASkillBank` with LoRA-FA fixed `A` basis,
Boltzmann compositional blending, Zero-Delta Anchor escape, and Post-Recall Protection) from
our 49K–65K CPU prototypes (Exp #009 & #010) directly to a real 4-bit quantized 7B/8B LLM
(`Qwen2.5-7B-Instruct-4bit` or `Qwen3-8B-4bit`) running natively on MacBook Pro M5 Pro
(24 Go unified RAM, strict <= 16 Go ceiling via `MLXMemoryGuard`).

v2 upgrades (directly addressing the v1 diagnostic findings):
  1. Full-batch gradient accumulation (`accumulate_batch=True`) + cosine LR decay + early stop
     (`early_stop_loss=0.03`) in `fast_ttt_adapt`, eliminating single-example recency collapse.
  2. Attention + MLP Key-Value LoRA-FA (`q_proj, v_proj, o_proj, down_proj`, `--modules qvod`)
     while still archiving ONLY `B` matrices (~2.75 MB FP16/skill on 7B, 100% linear blending).
  3. Calibrated Boltzmann temperature (`boltzmann_beta=1.8`) for smoother compositional blends.
  4. Saves ALL 6 held-out test predictions per evaluation and writes to `results_exp011_v2_*.json`
     so the v1 diagnostic baseline remains preserved for before/after ablation.

Usage on MacBook Pro M5 Pro:
    .venv/bin/python3 benchmarks/run_exp011_m5_pro_lora_skill_bank.py
    .venv/bin/python3 benchmarks/run_exp011_m5_pro_lora_skill_bank.py --model mlx-community/Qwen3-8B-4bit
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlx.core as mx

from lazarus_cl.config import LazarusCLConfig
from lazarus_cl.mlx_backend import MLXLazarusAgent

Pair = Tuple[str, str]

MODULE_PRESETS: Dict[str, Tuple[str, ...]] = {
    "qv": ("q_proj", "v_proj"),
    "qvo": ("q_proj", "v_proj", "o_proj"),
    "qvod": ("q_proj", "v_proj", "o_proj", "down_proj"),
}


# ---------------------------------------------------------------------------
# Strictly OOD Invented Protocols (Neutral Prompt Schema, Zero Label Leakage)
# ---------------------------------------------------------------------------

SRC_KEYS = ("N1", "N2", "N3")
LVL_KEYS = ("L1", "L2", "L3")

REGIME_SPECS: Dict[str, Dict[str, Any]] = {
    "protocol_alpha": {
        "slot1": {"N1": "VORTEX", "N2": "PRISM", "N3": "HELIX"},
        "slot2": {"L1": "HOLD", "L2": "SHUNT", "L3": "PURGE"},
        "kind": "dual_slot",
    },
    "protocol_beta": {
        "slot1": {"N1": "QUARTZ", "N2": "AMBER", "N3": "ONYX"},
        "slot2": {"L1": "SEAL", "L2": "DRAIN", "L3": "SPARK"},
        "kind": "dual_slot",
    },
    "protocol_gamma": {
        "slot1": {"N1": "DELTA", "N2": "SIGMA", "N3": "OMEGA"},
        "slot2": {"L1": "SYNC", "L2": "DROP", "L3": "FORK"},
        "kind": "dual_slot",
    },
    "hybrid_ab": {
        # Compositional mutation: SLOT1 from Alpha + SLOT2 from Beta (never seen together!)
        "slot1": {"N1": "VORTEX", "N2": "PRISM", "N3": "HELIX"},
        "slot2": {"L1": "SEAL", "L2": "DRAIN", "L3": "SPARK"},
        "kind": "dual_slot",
    },
    "alien_cobalt": {
        # Completely orthogonal syntax & symbols (zero overlap with Alpha/Beta/Gamma)
        "slot1": {"N1": "71", "N2": "84", "N3": "93"},
        "slot2": {"L1": "MIRA", "L2": "KOVA", "L3": "ZETH"},
        "kind": "alien_braced",
    },
}


def _format_pair(regime: str, src: str, lvl: str, pkt_id: int, tag: str) -> Pair:
    spec = REGIME_SPECS[regime]
    prompt = f"Packet: src={src}-{pkt_id:03d} | lvl={lvl} | tag={tag}\nRule output:"
    s1 = spec["slot1"][src]
    s2 = spec["slot2"][lvl]
    if spec["kind"] == "alien_braced":
        completion = f" {{COBALT:{s1}->{s2}}}\n"
    else:
        completion = f" {s1} / {s2}\n"
    return prompt, completion


def build_regime_splits(regime: str, id_offset: int = 0) -> Dict[str, List[Pair]]:
    """Build strictly disjoint train (9), probe (2), and held-out test (6) splits."""
    train: List[Pair] = []
    idx = 0
    for src in SRC_KEYS:
        for lvl in LVL_KEYS:
            train.append(_format_pair(regime, src, lvl, id_offset + 100 + idx * 7, "X"))
            idx += 1

    # 2-shot probe: unseen packet IDs & tag=P (covers 2 distinct src & 2 distinct lvl)
    probe: List[Pair] = [
        _format_pair(regime, "N1", "L2", id_offset + 501, "P"),
        _format_pair(regime, "N3", "L1", id_offset + 509, "P"),
    ]

    # 6 held-out test queries: completely unseen packet IDs & tag=Y (covers all N1..N3 & L1..L3)
    test_coords = [
        ("N1", "L1"),
        ("N1", "L3"),
        ("N2", "L1"),
        ("N2", "L2"),
        ("N3", "L2"),
        ("N3", "L3"),
    ]
    test: List[Pair] = [
        _format_pair(regime, src, lvl, id_offset + 801 + i * 11, "Y")
        for i, (src, lvl) in enumerate(test_coords)
    ]
    return {"train": train, "probe": probe, "test": test}


def evaluate_pairs(
    agent: MLXLazarusAgent,
    pairs: Sequence[Pair],
    regime: str,
) -> Dict[str, Any]:
    """Evaluate conditional NLL, exact match, and per-slot accuracy on held-out pairs."""
    kind = REGIME_SPECS[regime]["kind"]
    nlls: List[float] = []
    exact_hits = 0
    slot_score_sum = 0.0
    samples: List[Dict[str, str]] = []

    for prompt, expected_comp in pairs:
        nll = agent.compute_completion_surprise(prompt, expected_comp)
        nlls.append(nll)

        raw_gen = agent._raw_generate(prompt, max_tokens=12, use_chat_template=False)
        stripped = raw_gen.strip()
        pred_line = stripped.splitlines()[0].strip() if stripped else ""
        exp_line = expected_comp.strip()

        is_exact = pred_line == exp_line
        exact_hits += int(is_exact)

        if kind == "dual_slot" and " / " in exp_line:
            exp_s1, exp_s2 = [x.strip() for x in exp_line.split(" / ", 1)]
            parts = [x.strip() for x in pred_line.split("/", 1)]
            got_s1 = parts[0] if len(parts) >= 1 else ""
            got_s2 = parts[1] if len(parts) >= 2 else ""
            slot_score = 0.5 * int(got_s1 == exp_s1) + 0.5 * int(got_s2 == exp_s2)
        else:
            slot_score = float(is_exact)
        slot_score_sum += slot_score

        samples.append({"expected": exp_line, "predicted": pred_line})

    n = max(len(pairs), 1)
    return {
        "mean_nll": round(sum(nlls) / n, 4),
        "exact_match": round(exact_hits / n, 4),
        "slot_accuracy": round(slot_score_sum / n, 4),
        "n_eval": len(pairs),
        "samples": samples,
    }


def measure_canary(agent: MLXLazarusAgent) -> float:
    vals = [agent.compute_surprise(t) for t in agent.canary_texts]
    return round(sum(vals) / max(len(vals), 1), 4)


def run_benchmark(
    model_id: str,
    epochs: int,
    lr: float,
    target_layers: int,
    target_modules: Tuple[str, ...],
    rank: int,
    boltzmann_beta: float,
    early_stop_loss: float,
    output_path: Path,
) -> Dict[str, Any]:
    slug = model_id.split("/")[-1].lower().replace(".", "_").replace("-", "_")
    storage_dir = Path(f"models/exp011_v2_{slug}")
    if storage_dir.exists():
        shutil.rmtree(storage_dir)

    mx.reset_peak_memory()
    cfg = LazarusCLConfig()
    cfg.memory_budget.max_ram_gb = 16.0
    cfg.olora.rank = rank
    cfg.olora.alpha = float(rank * 2)

    print(f"\n=== [Exp #011 v2 M5 Pro MLX] LoRASkillBank (Full-Batch LoRA-FA) on {model_id} ===")
    print(
        f"    Config: layers={target_layers}, modules={target_modules}, rank={rank}, "
        f"epochs={epochs}, lr={lr}, beta={boltzmann_beta}, early_stop={early_stop_loss}, max_ram=16.0 Go"
    )
    t_load0 = time.perf_counter()
    agent = MLXLazarusAgent(
        model_id=model_id,
        config=cfg,
        storage_dir=storage_dir,
        target_layers=target_layers,
        target_modules=target_modules,
    )
    agent.lora_skill_bank.max_loss_to_crystallize = 1.50
    agent.lora_skill_bank.min_obs_to_crystallize = 4
    agent.lora_skill_bank.min_zero_anchor_gain = 0.35
    agent.lora_skill_bank.boltzmann_beta = boltzmann_beta

    load_s = round(time.perf_counter() - t_load0, 2)
    mem_load = agent.memory_guard.check(phase="after_load")
    canary_start = measure_canary(agent)
    print(
        f"[Phase 0] Loaded in {load_s}s ({len(agent.olora_layers)} LoRA-FA adapters) | "
        f"RAM active={mem_load['active_gb']} Go, peak={mem_load['peak_gb']} Go | Canary NLL={canary_start}"
    )

    # All 5 regimes share the exact same neutral input distribution (id_offset=0),
    # making hidden-regime cues in packet IDs impossible while keeping train/probe/test
    # strictly disjoint within every regime.
    splits = {
        "protocol_alpha": build_regime_splits("protocol_alpha", id_offset=0),
        "protocol_beta": build_regime_splits("protocol_beta", id_offset=0),
        "protocol_gamma": build_regime_splits("protocol_gamma", id_offset=0),
        "hybrid_ab": build_regime_splits("hybrid_ab", id_offset=0),
        "alien_cobalt": build_regime_splits("alien_cobalt", id_offset=0),
    }

    # ------------------------------------------------------------------
    # Phases 1-3: Sequential OOD Regime Acquisition & FP16 Skill Archival
    # ------------------------------------------------------------------
    sequential_phases: List[Dict[str, Any]] = []
    for phase_idx, reg in enumerate(("protocol_alpha", "protocol_beta", "protocol_gamma"), start=1):
        agent.reset_active_lora(keep_a_basis=True)
        ev_before = evaluate_pairs(agent, splits[reg]["test"], reg)
        ttt = agent.fast_ttt_adapt(
            splits[reg]["train"],
            steps=epochs,
            lr=lr,
            freeze_lora_a=True,
            accumulate_batch=True,
            cosine_decay=True,
            early_stop_loss=early_stop_loss,
        )
        ev_after = evaluate_pairs(agent, splits[reg]["test"], reg)
        skill_id = agent.crystallize_lora_skill(
            name=reg,
            trailing_loss=ev_after["mean_nll"],
            n_obs=len(splits[reg]["train"]),
            tags=[f"phase_{phase_idx}", "lora_fa_b_only", "full_batch"],
            only_b=True,
        )
        skill_mb = (
            round(agent.lora_skill_bank.skills[-1].memory_bytes / (1024.0 * 1024.0), 4)
            if agent.lora_skill_bank.skills
            else 0.0
        )
        print(
            f"[Phase {phase_idx} — {reg}] NLL {ev_before['mean_nll']} -> {ev_after['mean_nll']} | "
            f"Exact {ev_before['exact_match']*100:.1f}% -> {ev_after['exact_match']*100:.1f}% | "
            f"Slot {ev_after['slot_accuracy']*100:.1f}% | "
            f"TTT {ttt['steps_done']}/{epochs} ep ({ttt['elapsed_s']}s, train_loss={ttt['loss_end']}) | "
            f"Skill #{skill_id} ({skill_mb:.3f} MB FP16)"
        )
        sequential_phases.append(
            {
                "phase": phase_idx,
                "regime": reg,
                "before_ttt": ev_before,
                "ttt": ttt,
                "after_ttt": ev_after,
                "crystallized_skill_id": skill_id,
                "skill_fp16_mb": skill_mb,
            }
        )

    bank_summary = {
        "n_skills": len(agent.lora_skill_bank),
        "total_fp16_mb": agent.lora_skill_bank.total_memory_mb(),
        "skills": [
            {
                "skill_id": s.skill_id,
                "name": s.name,
                "crystallized_loss": round(s.crystallized_loss, 4),
                "fp16_mb": round(s.memory_bytes / (1024.0 * 1024.0), 4),
            }
            for s in agent.lora_skill_bank.skills
        ],
    }
    print(
        f"\n[Skill Bank] {bank_summary['n_skills']} crystallized LoRA-FA skills | "
        f"Total FP16 footprint = {bank_summary['total_fp16_mb']} MB"
    )

    # ------------------------------------------------------------------
    # Phase 4.1: Exact Return to Regime A (2-Shot Probe)
    # Flush-Only TTT vs 1-Shot Recall + Post-Recall Protection Ablation
    # ------------------------------------------------------------------
    print("\n[Phase 4.1] Exact Return to `protocol_alpha` (2 unseen probe examples)...")
    probe_a = splits["protocol_alpha"]["probe"]
    test_a = splits["protocol_alpha"]["test"]

    # (a) Flush-Only TTT from Zero-Anchor (full-batch on the 2 probes)
    agent.reset_active_lora(keep_a_basis=True)
    flush_a_0 = evaluate_pairs(agent, test_a, "protocol_alpha")
    ttt_flush_a_4 = agent.fast_ttt_adapt(
        probe_a, steps=4, lr=lr, freeze_lora_a=True, accumulate_batch=True, cosine_decay=False
    )
    flush_a_4 = evaluate_pairs(agent, test_a, "protocol_alpha")
    ttt_flush_a_12 = agent.fast_ttt_adapt(
        probe_a, steps=8, lr=lr, freeze_lora_a=True, accumulate_batch=True, cosine_decay=True
    )
    flush_a_12 = evaluate_pairs(agent, test_a, "protocol_alpha")

    # (b) Lazarus LoRASkillBank 1-Shot Recall (forward-only, zero gradient steps!)
    agent.reset_active_lora(keep_a_basis=True)
    ret_a = agent.recall_lora_skill(
        probe_a,
        apply_if_adopted=True,
        shift_detected=True,
        only_b=True,
        base_steps=4,
    )
    recalled_snapshot = agent.export_active_lora_weights(only_b=True)
    bank_a_step0 = evaluate_pairs(agent, test_a, "protocol_alpha")

    # (c) Post-Recall Protection (recommended gentle schedule: 1 step @ 0.25x LR)
    ttt_prot = agent.fast_ttt_adapt(
        probe_a,
        steps=ret_a.recommended_steps,
        lr=lr * ret_a.recommended_lr_scale,
        freeze_lora_a=True,
        accumulate_batch=True,
        cosine_decay=False,
    )
    bank_a_protected = evaluate_pairs(agent, test_a, "protocol_alpha")

    # (d) Ablation: Unprotected Recall (8 full-batch steps @ 1.5x LR on 2 probes)
    agent.load_active_lora_weights(recalled_snapshot)
    ttt_unprot = agent.fast_ttt_adapt(
        probe_a,
        steps=8,
        lr=lr * 1.5,
        freeze_lora_a=True,
        accumulate_batch=True,
        cosine_decay=False,
    )
    bank_a_unprotected = evaluate_pairs(agent, test_a, "protocol_alpha")

    print(
        f"  Flush-Only (0->4->12 ep):     NLL {flush_a_0['mean_nll']} -> {flush_a_4['mean_nll']} -> {flush_a_12['mean_nll']} | "
        f"Exact {flush_a_0['exact_match']*100:.1f}% -> {flush_a_4['exact_match']*100:.1f}% -> {flush_a_12['exact_match']*100:.1f}%"
    )
    print(
        f"  SkillBank Recall (Step 0!):   mode={ret_a.mode} (id={ret_a.best_skill_id}, {ret_a.probe_latency_ms}ms) | "
        f"NLL {bank_a_step0['mean_nll']} | Exact {bank_a_step0['exact_match']*100:.1f}% | Slot {bank_a_step0['slot_accuracy']*100:.1f}%"
    )
    print(
        f"  + Protected ({ret_a.recommended_steps}s @ {ret_a.recommended_lr_scale}x LR): "
        f"NLL {bank_a_protected['mean_nll']} | Exact {bank_a_protected['exact_match']*100:.1f}% | Slot {bank_a_protected['slot_accuracy']*100:.1f}%"
    )
    print(
        f"  + Unprotected (8s @ 1.5x LR): NLL {bank_a_unprotected['mean_nll']} | "
        f"Exact {bank_a_unprotected['exact_match']*100:.1f}% | Slot {bank_a_unprotected['slot_accuracy']*100:.1f}%"
    )

    branch_4_1 = {
        "flush_only": {
            "step_0": flush_a_0,
            "step_4": flush_a_4,
            "step_12": flush_a_12,
            "ttt_4": ttt_flush_a_4,
            "ttt_8_more": ttt_flush_a_12,
        },
        "skill_bank": {
            "retrieval": {
                "adopted": ret_a.adopted,
                "mode": ret_a.mode,
                "best_skill_id": ret_a.best_skill_id,
                "zero_loss": ret_a.zero_loss,
                "selected_loss": ret_a.selected_loss,
                "weights": ret_a.weights,
                "probe_latency_ms": ret_a.probe_latency_ms,
                "recommended_steps": ret_a.recommended_steps,
                "recommended_lr_scale": ret_a.recommended_lr_scale,
            },
            "step_0_recall": bank_a_step0,
            "protected_after_ttt": bank_a_protected,
            "protected_ttt": ttt_prot,
            "unprotected_ablation_after_ttt": bank_a_unprotected,
            "unprotected_ttt": ttt_unprot,
        },
    }

    # ------------------------------------------------------------------
    # Phase 4.2: Compositional Hybrid Mutation `A+B` (Never Seen!)
    # ------------------------------------------------------------------
    print("\n[Phase 4.2] Compositional Hybrid `hybrid_ab` (SLOT1=Alpha, SLOT2=Beta)...")
    probe_ab = splits["hybrid_ab"]["probe"]
    test_ab = splits["hybrid_ab"]["test"]

    # Diagnostic: single Skill A and single Skill B alone on Hybrid A+B
    single_skill_diag: Dict[str, Any] = {}
    for sk in agent.lora_skill_bank.skills:
        if sk.name in ("protocol_alpha", "protocol_beta"):
            agent.load_active_lora_weights(sk.weights)
            single_skill_diag[sk.name] = evaluate_pairs(agent, test_ab, "hybrid_ab")

    # (a) Flush-Only TTT from Zero-Anchor (full-batch on 2 probes)
    agent.reset_active_lora(keep_a_basis=True)
    flush_ab_0 = evaluate_pairs(agent, test_ab, "hybrid_ab")
    agent.fast_ttt_adapt(
        probe_ab, steps=4, lr=lr, freeze_lora_a=True, accumulate_batch=True, cosine_decay=False
    )
    flush_ab_4 = evaluate_pairs(agent, test_ab, "hybrid_ab")
    agent.fast_ttt_adapt(
        probe_ab, steps=8, lr=lr, freeze_lora_a=True, accumulate_batch=True, cosine_decay=True
    )
    flush_ab_12 = evaluate_pairs(agent, test_ab, "hybrid_ab")

    # (b) Lazarus LoRASkillBank Linear Boltzmann Compositional Blend
    agent.reset_active_lora(keep_a_basis=True)
    ret_ab = agent.recall_lora_skill(
        probe_ab,
        apply_if_adopted=True,
        shift_detected=True,
        only_b=True,
        base_steps=4,
    )
    bank_ab_step0 = evaluate_pairs(agent, test_ab, "hybrid_ab")
    ttt_ab_4 = agent.fast_ttt_adapt(
        probe_ab,
        steps=ret_ab.recommended_steps,
        lr=lr * ret_ab.recommended_lr_scale,
        freeze_lora_a=True,
        accumulate_batch=True,
        cosine_decay=False,
    )
    bank_ab_4 = evaluate_pairs(agent, test_ab, "hybrid_ab")
    ttt_ab_12 = agent.fast_ttt_adapt(
        probe_ab,
        steps=8,
        lr=lr * ret_ab.recommended_lr_scale,
        freeze_lora_a=True,
        accumulate_batch=True,
        cosine_decay=True,
    )
    bank_ab_12 = evaluate_pairs(agent, test_ab, "hybrid_ab")

    print(
        f"  Single Skills on A+B:  Alpha NLL={single_skill_diag.get('protocol_alpha', {}).get('mean_nll')} "
        f"(Slot {single_skill_diag.get('protocol_alpha', {}).get('slot_accuracy', 0)*100:.1f}%) | "
        f"Beta NLL={single_skill_diag.get('protocol_beta', {}).get('mean_nll')} "
        f"(Slot {single_skill_diag.get('protocol_beta', {}).get('slot_accuracy', 0)*100:.1f}%)"
    )
    print(
        f"  Flush-Only (0->4->12): NLL {flush_ab_0['mean_nll']} -> {flush_ab_4['mean_nll']} -> {flush_ab_12['mean_nll']} | "
        f"Exact {flush_ab_12['exact_match']*100:.1f}% | Slot {flush_ab_0['slot_accuracy']*100:.1f}% -> {flush_ab_4['slot_accuracy']*100:.1f}% -> {flush_ab_12['slot_accuracy']*100:.1f}%"
    )
    print(
        f"  SkillBank Blend:       mode={ret_ab.mode} weights={ret_ab.weights} ({ret_ab.probe_latency_ms}ms) | "
        f"NLL {bank_ab_step0['mean_nll']} -> {bank_ab_4['mean_nll']} -> {bank_ab_12['mean_nll']} | "
        f"Exact {bank_ab_step0['exact_match']*100:.1f}% -> {bank_ab_4['exact_match']*100:.1f}% -> {bank_ab_12['exact_match']*100:.1f}% | "
        f"Slot {bank_ab_step0['slot_accuracy']*100:.1f}% -> {bank_ab_4['slot_accuracy']*100:.1f}% -> {bank_ab_12['slot_accuracy']*100:.1f}%"
    )

    branch_4_2 = {
        "single_skill_diagnostic": single_skill_diag,
        "flush_only": {
            "step_0": flush_ab_0,
            "step_4": flush_ab_4,
            "step_12": flush_ab_12,
        },
        "skill_bank": {
            "retrieval": {
                "adopted": ret_ab.adopted,
                "mode": ret_ab.mode,
                "best_skill_id": ret_ab.best_skill_id,
                "zero_loss": ret_ab.zero_loss,
                "selected_loss": ret_ab.selected_loss,
                "best_skill_loss": ret_ab.best_skill_loss,
                "weights": ret_ab.weights,
                "probe_latency_ms": ret_ab.probe_latency_ms,
                "recommended_steps": ret_ab.recommended_steps,
                "recommended_lr_scale": ret_ab.recommended_lr_scale,
            },
            "step_0_blend": bank_ab_step0,
            "step_4_refined": bank_ab_4,
            "step_12_refined": bank_ab_12,
            "ttt_4": ttt_ab_4,
            "ttt_8_more": ttt_ab_12,
        },
    }

    # ------------------------------------------------------------------
    # Phase 4.3: Orthogonal Alien Protocol `D` (Zero Negative Transfer)
    # ------------------------------------------------------------------
    print("\n[Phase 4.3] Orthogonal Alien `alien_cobalt` (Zero-Delta Anchor Guard)...")
    probe_d = splits["alien_cobalt"]["probe"]
    test_d = splits["alien_cobalt"]["test"]

    forced_old_skill_eval: Dict[str, Any] = {}
    if agent.lora_skill_bank.skills:
        agent.load_active_lora_weights(agent.lora_skill_bank.skills[0].weights)
        forced_old_skill_eval = evaluate_pairs(agent, test_d, "alien_cobalt")

    agent.reset_active_lora(keep_a_basis=True)
    ret_d = agent.recall_lora_skill(
        probe_d,
        apply_if_adopted=True,
        shift_detected=True,
        only_b=True,
        reset_on_zero_anchor=True,
        base_steps=4,
    )
    alien_step0 = evaluate_pairs(agent, test_d, "alien_cobalt")
    ttt_alien = agent.fast_ttt_adapt(
        probe_d,
        steps=ret_d.recommended_steps,
        lr=lr * ret_d.recommended_lr_scale,
        freeze_lora_a=True,
        accumulate_batch=True,
        cosine_decay=True,
    )
    alien_after = evaluate_pairs(agent, test_d, "alien_cobalt")

    print(
        f"  Zero-Anchor Guard: adopted={ret_d.adopted} mode={ret_d.mode} "
        f"(zero_loss={ret_d.zero_loss} vs best_skill_loss={ret_d.best_skill_loss}, {ret_d.probe_latency_ms}ms)"
    )
    print(
        f"  Alien NLL: forced_old_skill={forced_old_skill_eval.get('mean_nll')} | "
        f"Zero-Anchor Step0={alien_step0['mean_nll']} -> After {ret_d.recommended_steps} ep TTT={alien_after['mean_nll']} "
        f"(Exact {alien_after['exact_match']*100:.1f}%)"
    )

    branch_4_3 = {
        "forced_old_skill_negative_transfer": forced_old_skill_eval,
        "retrieval": {
            "adopted": ret_d.adopted,
            "mode": ret_d.mode,
            "zero_loss": ret_d.zero_loss,
            "best_skill_loss": ret_d.best_skill_loss,
            "selected_loss": ret_d.selected_loss,
            "probe_latency_ms": ret_d.probe_latency_ms,
            "recommended_steps": ret_d.recommended_steps,
            "recommended_lr_scale": ret_d.recommended_lr_scale,
        },
        "step_0_zero_anchor": alien_step0,
        "after_ttt": alien_after,
        "ttt": ttt_alien,
    }

    # ------------------------------------------------------------------
    # Phase 4.4: Canary Integrity & Metal Unified RAM Telemetry
    # ------------------------------------------------------------------
    agent.reset_active_lora(keep_a_basis=True)
    canary_zero_anchor = measure_canary(agent)
    canary_with_skill_a = canary_zero_anchor
    if agent.lora_skill_bank.skills:
        agent.load_active_lora_weights(agent.lora_skill_bank.skills[0].weights)
        canary_with_skill_a = measure_canary(agent)
    agent.reset_active_lora(keep_a_basis=True)

    mem_end = agent.memory_guard.check(phase="exp011_v2_end")
    print(
        f"\n[Phase 4.4 — Safety & RAM] Canary baseline={canary_start} | "
        f"Zero-Anchor={canary_zero_anchor} (delta={round(canary_zero_anchor - canary_start, 4)}) | "
        f"Active Skill A={canary_with_skill_a} (delta={round(canary_with_skill_a - canary_start, 4)})"
    )
    print(
        f"                           RAM active={mem_end['active_gb']} Go | "
        f"peak={mem_end['peak_gb']} Go (ceiling <= 16.0 Go, within_budget={mem_end['within_budget']})"
    )

    report = {
        "experiment": "Exp #011 v2 — M5 Pro Apple MLX LoRASkillBank (Full-Batch LoRA-FA)",
        "hardware": "Apple MacBook Pro M5 Pro (24 Go RAM unifiée, plafond <= 16 Go)",
        "backend": "Apple MLX",
        "model_id": model_id,
        "config": {
            "target_layers": target_layers,
            "target_modules": list(target_modules),
            "n_adapters": len(agent.olora_layers),
            "rank": rank,
            "alpha": cfg.olora.alpha,
            "epochs_per_regime": epochs,
            "lr": lr,
            "accumulate_batch": True,
            "cosine_decay": True,
            "early_stop_loss": early_stop_loss,
            "freeze_lora_a": True,
            "only_b_archived": True,
            "boltzmann_beta": boltzmann_beta,
            "min_zero_anchor_gain": agent.lora_skill_bank.min_zero_anchor_gain,
            "max_ram_gb": cfg.memory_budget.max_ram_gb,
        },
        "load_time_s": load_s,
        "memory_after_load": mem_load,
        "memory_end": mem_end,
        "canary": {
            "baseline_nll": canary_start,
            "zero_anchor_nll": canary_zero_anchor,
            "active_skill_a_nll": canary_with_skill_a,
            "delta_zero_anchor": round(canary_zero_anchor - canary_start, 4),
            "delta_active_skill_a": round(canary_with_skill_a - canary_start, 4),
        },
        "sequential_phases": sequential_phases,
        "skill_bank_summary": bank_summary,
        "phase4_exact_return_alpha": branch_4_1,
        "phase4_hybrid_ab": branch_4_2,
        "phase4_alien_cobalt": branch_4_3,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRésultats sauvegardés dans {output_path}")

    del agent
    gc.collect()
    mx.clear_cache()
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exp #011 v2: Apple Silicon M5 Pro MLX LoRASkillBank (Full-Batch LoRA-FA) Benchmark"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mlx-community/Qwen2.5-7B-Instruct-4bit",
        help="MLX 4-bit model repo (default: mlx-community/Qwen2.5-7B-Instruct-4bit)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=18,
        help="Full-batch LoRA-FA optimizer steps per regime (default: 18)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-3,
        help="Full-batch LoRA-FA AdamW initial LR on B matrices (default: 2e-3)",
    )
    parser.add_argument(
        "--target-layers",
        type=int,
        default=8,
        help="Number of top transformer layers wrapped with LoRA-FA (default: 8)",
    )
    parser.add_argument(
        "--modules",
        type=str,
        choices=tuple(MODULE_PRESETS.keys()),
        default="qvod",
        help="Target linear projections preset: qv | qvo | qvod (default: qvod = attn + MLP down_proj)",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=16,
        help="LoRA rank (default: 16)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.8,
        help="Boltzmann inverse temperature for compositional skill blending (default: 1.8)",
    )
    parser.add_argument(
        "--early-stop",
        type=float,
        default=0.03,
        help="Early-stop full-batch training loss threshold per regime (default: 0.03)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional custom JSON output path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output:
        out_path = Path(args.output)
    elif args.model == "mlx-community/Qwen2.5-7B-Instruct-4bit" and args.modules == "qvod":
        out_path = Path("benchmarks/results_exp011_v2_m5_pro_lora_skill_bank.json")
    else:
        slug = args.model.split("/")[-1].lower().replace(".", "_").replace("-", "_")
        out_path = Path(f"benchmarks/results_exp011_v2_{slug}_{args.modules}.json")

    run_benchmark(
        model_id=args.model,
        epochs=args.epochs,
        lr=args.lr,
        target_layers=args.target_layers,
        target_modules=MODULE_PRESETS[args.modules],
        rank=args.rank,
        boltzmann_beta=args.beta,
        early_stop_loss=args.early_stop,
        output_path=out_path,
    )


if __name__ == "__main__":
    main()
