"""Experiment #015: Conflicting-Schema vs Disjoint-Schema Continual Learning on Real 7B (M5 Pro MLX).

Directly resolves the key scientific question raised by Exp #012 v3:
  In Exp #012 v3 (4 disjoint NLP classification tasks with distinct instructions & vocabularies),
  independently trained Stiefel LoRA-FA updates are naturally near-orthogonal (|cos| ~ 0.046),
  allowing gentle SeqLoRA (lr=3e-4, N=48) to retain high accuracy (BWT ~ 0) while still leaking
  format drift onto OOD BoolQ.

  What happens when tasks SHARE AN OVERLAPPING INPUT SCHEMA OR CONFLICTING OUTPUT CONVENTIONS
  (the core on-device personalization scenario: switching project conventions, protocols, or
  evolving label mappings)?

Head-to-head on `Qwen2.5-7B-Instruct-4bit` (M5 Pro MLX, <= 16 Go RAM) across 4 sequential tasks
combining BOTH Regime I (3 conflicting hidden protocols on an identical neutral prompt schema)
and Regime II (structured JSON sentiment extraction on external HF `yelp_polarity`) plus
4 unseen OOD Canary suites (`boolq`, `math_arithmetic`, `python_code`, `general_factual_qa`):
  1. `Zero-Shot Base`
  2. `SeqLoRA` (sequential Stiefel LoRA-FA without SkillBank)
  3. `LoRASkillBank` (unified Factorized Bayesian Dual-Gate + Pure-Recall Lock + Zero-Delta Anchor)

Saves results to `benchmarks/results_exp015_conflicting_cl_7b.json`.
"""

from __future__ import annotations

import gc
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlx.core as mx

from benchmarks.run_exp011_m5_pro_lora_skill_bank import (
    MODULE_PRESETS,
    build_regime_splits,
    evaluate_pairs,
)
from benchmarks.run_exp012_external_standard_cl_mlx import (
    compute_cl_metrics,
    load_external_task_splits,
)
from benchmarks.run_exp014bc_mlx_frontiers import OOD_SUITES
from lazarus_cl.config import LazarusCLConfig
from lazarus_cl.mlx_backend import MLXLazarusAgent

MODEL_ID = "mlx-community/Qwen2.5-7B-Instruct-4bit"
Pair = Tuple[str, str]


def build_json_yelp_splits(seed: int = 42) -> Dict[str, List[Pair]]:
    """Build external HF Yelp structured-JSON extraction task (tests Regime I + II unification)."""
    raw = load_external_task_splits(["yelp_polarity", "boolq"], n_train=24, n_probe=4, n_test=40, seed=seed)

    def convert(pairs: Sequence[Pair]) -> List[Pair]:
        out: List[Pair] = []
        for p, c in pairs:
            # Replace classification instruction with strict JSON schema extraction
            body = p.splitlines()[1] if len(p.splitlines()) > 1 else p
            prompt = (
                "Extract sentiment into compact JSON format.\n"
                f"{body}\n"
                "JSON:"
            )
            lbl = c.strip()
            comp = ' {"sent":"POS","ok":1}' if lbl == "Positive" else ' {"sent":"NEG","ok":0}'
            out.append((prompt, comp))
        return out

    return {
        "train": convert(raw["yelp_polarity"]["train"]),
        "probe": convert(raw["yelp_polarity"]["probe"]),
        "test": convert(raw["yelp_polarity"]["test"]),
        "boolq_probe": raw["boolq"]["probe"],
        "boolq_test": raw["boolq"]["test"][:40],
    }


def eval_generic_task(agent: MLXLazarusAgent, pairs: Sequence[Pair], task_name: str) -> Dict[str, Any]:
    if task_name in ("protocol_alpha", "protocol_beta", "protocol_gamma"):
        ev = evaluate_pairs(agent, pairs, task_name)
        return {
            "accuracy": ev["exact_match"],
            "slot_accuracy": ev["slot_accuracy"],
            "mean_nll": ev["mean_nll"],
            "n_eval": ev["n_eval"],
            "samples": ev["samples"][:4],
        }
    # JSON exact-match evaluation
    nlls: List[float] = []
    hits = 0
    samples: List[Dict[str, str]] = []
    for i, (prompt, exp_comp) in enumerate(pairs):
        nlls.append(agent.compute_completion_surprise(prompt, exp_comp))
        raw = agent._raw_generate(prompt, max_tokens=16, use_chat_template=False).strip()
        pred = raw.splitlines()[0].strip() if raw else ""
        exp = exp_comp.strip()
        ok = pred.startswith(exp)
        hits += int(ok)
        if i < 4:
            samples.append({"expected": exp, "predicted": pred, "correct": str(ok)})
    n = max(len(pairs), 1)
    return {
        "accuracy": round(hits / n, 4),
        "slot_accuracy": round(hits / n, 4),
        "mean_nll": round(sum(nlls) / n, 4),
        "n_eval": len(pairs),
        "samples": samples,
    }


def eval_ood_canaries(
    agent: MLXLazarusAgent,
    boolq_probe: Sequence[Pair],
    use_skill_bank_recall: bool = False,
) -> Dict[str, Any]:
    all_ood = {"boolq": list(boolq_probe), **OOD_SUITES}
    out: Dict[str, Any] = {}
    for name, probes in all_ood.items():
        ret_info: Dict[str, Any] = {}
        if use_skill_bank_recall:
            agent.reset_active_lora(keep_a_basis=True)
            ret = agent.recall_lora_skill(
                probes, apply_if_adopted=True, shift_detected=True, only_b=True, use_domain_prototype=True
            )
            ret_info = {
                "adopted": ret.adopted,
                "ood_rejected_by_domain": ret.ood_rejected_by_domain,
                "domain_z_score": ret.domain_z_score,
            }
        nll = sum(agent.compute_completion_surprise(p, c) for p, c in probes) / len(probes)
        out[name] = {"mean_nll": round(nll, 4), **ret_info}
    return out


def main() -> None:
    t0 = time.perf_counter()
    storage_dir = Path("models/exp015_conflicting_cl_7b")
    if storage_dir.exists():
        shutil.rmtree(storage_dir)

    print(f"\n=== [Exp #015 Conflicting-Schema CL] {MODEL_ID} (Regime I + Regime II Unified) ===")
    yelp_json = build_json_yelp_splits(seed=42)
    task_names = ("protocol_alpha", "protocol_beta", "protocol_gamma", "yelp_json")
    splits: Dict[str, Dict[str, List[Pair]]] = {
        "protocol_alpha": build_regime_splits("protocol_alpha", id_offset=0),
        "protocol_beta": build_regime_splits("protocol_beta", id_offset=0),
        "protocol_gamma": build_regime_splits("protocol_gamma", id_offset=0),
        "yelp_json": {
            "train": yelp_json["train"],
            "probe": yelp_json["probe"],
            "test": yelp_json["test"],
        },
    }
    # Use 18 epochs @ lr=1.5e-3 for 9-example symbolic rules, 8 epochs @ lr=4e-4 for 24-example JSON task
    task_schedule: Dict[str, Tuple[int, float]] = {
        "protocol_alpha": (18, 1.5e-3),
        "protocol_beta": (18, 1.5e-3),
        "protocol_gamma": (18, 1.5e-3),
        "yelp_json": (8, 4e-4),
    }

    mx.reset_peak_memory()
    cfg = LazarusCLConfig()
    cfg.memory_budget.max_ram_gb = 16.0
    cfg.seed = 42
    cfg.olora.rank = 16
    cfg.olora.alpha = 32.0

    agent = MLXLazarusAgent(
        model_id=MODEL_ID,
        config=cfg,
        storage_dir=storage_dir,
        target_layers=8,
        target_modules=MODULE_PRESETS["qvod"],
    )
    agent.init_orthonormal_lora_a(seed=42)
    agent.lora_skill_bank.max_loss_to_crystallize = 2.5
    agent.lora_skill_bank.min_obs_to_crystallize = 4
    agent.lora_skill_bank.min_zero_anchor_gain = 0.35
    agent.lora_skill_bank.boltzmann_beta = 1.8

    # 1. Zero-Shot Base
    print("\n[Baseline 1] Zero-Shot Base...")
    agent.reset_active_lora(keep_a_basis=True)
    zs_evals = {t: eval_generic_task(agent, splits[t]["test"], t) for t in task_names}
    zs_aa = round(sum(zs_evals[t]["accuracy"] for t in task_names) / len(task_names), 4)
    zs_ood = eval_ood_canaries(agent, yelp_json["boolq_probe"], use_skill_bank_recall=False)
    print(f"  Zero-Shot AA={zs_aa*100:.1f}% | OOD NLLs={ {k: v['mean_nll'] for k, v in zs_ood.items()} }")

    # 2. SeqLoRA (Sequential Stiefel LoRA-FA without SkillBank)
    print("\n[Baseline 2] SeqLoRA (Sequential LoRA-FA — measures REAL catastrophic forgetting under conflict)...")
    agent.reset_active_lora(keep_a_basis=True)
    seq_acc_mat: List[List[float]] = []
    seq_slot_mat: List[List[float]] = []
    for i, t in enumerate(task_names):
        ep, lr_t = task_schedule[t]
        ttt = agent.fast_ttt_adapt(
            splits[t]["train"], steps=ep, lr=lr_t, freeze_lora_a=True, accumulate_batch=True, cosine_decay=True, early_stop_loss=0.03
        )
        row_a, row_s = [], []
        for j in range(i + 1):
            ev = eval_generic_task(agent, splits[task_names[j]]["test"], task_names[j])
            row_a.append(ev["accuracy"])
            row_s.append(ev["slot_accuracy"])
        seq_acc_mat.append(row_a + [0.0] * (len(task_names) - len(row_a)))
        seq_slot_mat.append(row_s + [0.0] * (len(task_names) - len(row_s)))
        print(
            f"  After T{i+1} ({t:14s}) [{ttt['elapsed_s']}s]: "
            + " | ".join(f"{task_names[j]}={row_a[j]*100:.1f}% (slot {row_s[j]*100:.1f}%)" for j in range(i + 1))
        )
    seq_metrics = compute_cl_metrics(seq_acc_mat)
    seq_slot_metrics = compute_cl_metrics(seq_slot_mat)
    seq_ood = eval_ood_canaries(agent, yelp_json["boolq_probe"], use_skill_bank_recall=False)
    print(
        f"  SeqLoRA SUMMARY: Exact AA={seq_metrics['average_accuracy']*100:.1f}% (BWT={seq_metrics['bwt']*100:+.1f} pts) | "
        f"Slot AA={seq_slot_metrics['average_accuracy']*100:.1f}% (BWT={seq_slot_metrics['bwt']*100:+.1f} pts)"
    )
    print(f"  SeqLoRA OOD NLLs: { {k: v['mean_nll'] for k, v in seq_ood.items()} }")

    # 3. LoRASkillBank (Unified Bayesian Dual-Gate + Pure-Recall Lock + Zero-Delta Anchor)
    print("\n[Method 3] Lazarus LoRASkillBank (Unified Regime I + II Bayesian Dual-Gate)...")
    agent.lora_skill_bank.clear()
    diag_acc, diag_slot = [], []
    for i, t in enumerate(task_names):
        agent.reset_active_lora(keep_a_basis=True)
        ep, lr_t = task_schedule[t]
        ttt = agent.fast_ttt_adapt(
            splits[t]["train"], steps=ep, lr=lr_t, freeze_lora_a=True, accumulate_batch=True, cosine_decay=True, early_stop_loss=0.03
        )
        ev = eval_generic_task(agent, splits[t]["test"], t)
        diag_acc.append(ev["accuracy"])
        diag_slot.append(ev["slot_accuracy"])
        sid = agent.crystallize_lora_skill(
            name=t,
            trailing_loss=ev["mean_nll"],
            n_obs=len(splits[t]["train"]),
            only_b=True,
            prototype_prompts=splits[t]["train"],
        )
        print(f"  Trained & Archived T{i+1} ({t:14s}) [{ttt['elapsed_s']}s]: Exact={ev['accuracy']*100:5.1f}% | Slot={ev['slot_accuracy']*100:5.1f}% | NLL={ev['mean_nll']} | Skill #{sid}")

    # Blind final recall (ZERO task IDs!)
    sb_final_acc, sb_final_slot = [], []
    routing_hits = 0
    sb_blind_details: Dict[str, Any] = {}
    for expected_sid, t in enumerate(task_names):
        agent.reset_active_lora(keep_a_basis=True)
        ret = agent.recall_lora_skill(
            splits[t]["probe"], apply_if_adopted=True, shift_detected=True, only_b=True, use_domain_prototype=True
        )
        ev = eval_generic_task(agent, splits[t]["test"], t)
        ok = bool(ret.adopted and ret.best_skill_id == expected_sid)
        routing_hits += int(ok)
        sb_final_acc.append(ev["accuracy"])
        sb_final_slot.append(ev["slot_accuracy"])
        sb_blind_details[t] = {
            "routed_correctly": ok,
            "best_skill_id": ret.best_skill_id,
            "mode": ret.mode,
            "domain_z_score": ret.domain_z_score,
            "zero_loss": ret.zero_loss,
            "selected_loss": ret.selected_loss,
            "probe_latency_ms": ret.probe_latency_ms,
            "eval": ev,
        }
        print(
            f"  Blind Recall [{t:14s}]: routed={ok} (id={ret.best_skill_id}, mode={ret.mode}, z={ret.domain_z_score}, "
            f"{ret.probe_latency_ms:.0f}ms) | Exact={ev['accuracy']*100:5.1f}% | Slot={ev['slot_accuracy']*100:5.1f}% | NLL={ev['mean_nll']}"
        )

    sb_ood = eval_ood_canaries(agent, yelp_json["boolq_probe"], use_skill_bank_recall=True)
    sb_aa = round(sum(sb_final_acc) / len(sb_final_acc), 4)
    sb_slot_aa = round(sum(sb_final_slot) / len(sb_final_slot), 4)
    sb_bwt = round(sum(sb_final_acc[j] - diag_acc[j] for j in range(len(task_names) - 1)) / (len(task_names) - 1), 4)
    sb_slot_bwt = round(sum(sb_final_slot[j] - diag_slot[j] for j in range(len(task_names) - 1)) / (len(task_names) - 1), 4)
    mem_end = agent.memory_guard.check(phase="exp015_end")

    print("\n=== SUMMARY TABLE (Exp #015 Conflicting-Schema CL — Real 7B MLX) ===")
    print(f"  Zero-Shot Base : Exact AA={zs_aa*100:5.1f}%")
    print(f"  SeqLoRA        : Exact AA={seq_metrics['average_accuracy']*100:5.1f}% | BWT={seq_metrics['bwt']*100:+5.1f} pts | Slot AA={seq_slot_metrics['average_accuracy']*100:5.1f}% (BWT={seq_slot_metrics['bwt']*100:+5.1f})")
    print(f"  LoRASkillBank  : Exact AA={sb_aa*100:5.1f}% | BWT={sb_bwt*100:+5.1f} pts | Slot AA={sb_slot_aa*100:5.1f}% (BWT={sb_slot_bwt*100:+5.1f}) | Routing={routing_hits}/{len(task_names)} ({routing_hits/len(task_names)*100:.1f}%) | Peak RAM={mem_end['peak_gb']} Go")
    print(f"  SkillBank OOD  : { {k: (v['adopted'], v['mean_nll']) for k, v in sb_ood.items()} }")

    report = {
        "experiment": "Exp #015 — Conflicting-Schema Continual Learning (Regime I + II Unified) on Real 7B MLX",
        "model_id": MODEL_ID,
        "task_names": list(task_names),
        "zero_shot": {"average_accuracy": zs_aa, "per_task": zs_evals, "ood_canaries": zs_ood},
        "seq_lora": {
            "exact_metrics": seq_metrics,
            "slot_metrics": seq_slot_metrics,
            "exact_acc_matrix": seq_acc_mat,
            "slot_acc_matrix": seq_slot_mat,
            "ood_canaries": seq_ood,
        },
        "lora_skill_bank": {
            "exact_aa": sb_aa,
            "exact_bwt": sb_bwt,
            "slot_aa": sb_slot_aa,
            "slot_bwt": sb_slot_bwt,
            "routing_accuracy": round(routing_hits / len(task_names), 4),
            "bank_fp16_mb": agent.lora_skill_bank.total_memory_mb(),
            "blind_evals": sb_blind_details,
            "ood_canaries": sb_ood,
        },
        "memory_end": mem_end,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = Path("benchmarks/results_exp015_conflicting_cl_7b.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Exp #015 results in {report['total_elapsed_s']}s to {out_path}")

    del agent
    gc.collect()
    mx.clear_cache()


if __name__ == "__main__":
    main()
