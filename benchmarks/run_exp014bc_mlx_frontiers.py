"""Experiment #014B & #014C: Real 7B Apple Silicon MLX Frontier Verification & Adversarial Controls.

Runs two focused, high-value scientific validations directly on `Qwen2.5-7B-Instruct-4bit` (M5 Pro MLX):

  - Exp #014B (Regime I Invariance + H4 Stiefel vs Kaiming on Real 7B Compositional Hybrids):
      Verifies on `Exp #011`'s identical-neutral-prompt hidden protocols (`alpha`, `beta`,
      `hybrid_ab`, `alien_cobalt`) that:
        1. Enabling the unified Factorized Bayesian Dual-Gate (`use_domain_prototype=True`)
           with stored base-model prototypes does NOT break shared-prompt Regime I:
           1-shot recall succeeds with `Pure-Recall Lock` (0 steps), Boltzmann blend beats
           single skills on `hybrid_ab`, and `alien_cobalt` is rejected (`Canary Δ = 0.0000`).
        2. Direct H4 A/B comparison of `Stiefel (A^T A = I_r)` vs `Kaiming` frozen bases on
           real 7B single-skill mastery and zero-gradient compositional hybrid `A+B`!

  - Exp #014C (Adversarial Controls, 4-Domain OOD Canary Suite & Spectral Cartridge Geometry):
      Loads the archived `Exp #012 v3 Order 1` Stiefel & Kaiming skill banks (4 tasks: DBpedia,
      Yelp, Yahoo, AG News) and tests:
        1. **4-Domain OOD Canary Rejection (`H2` Stress Test):** `BoolQ`, `Arithmetic/Math`,
           `Python Code`, and `General Factual QA` — verifies `adopted=False` (`ood_rejected_by_domain=True`,
           `Canary Δ = 0.0000`) vs active-adapter drift!
        2. **Instruction-Stripped Raw-Text Blind Routing Control (Reviewer #2 Test):**
           Strips the task instruction line from every prompt and evaluates blind 1-shot & 4-shot
           Bayesian routing on pure content text across all 4 tasks + `BoolQ`.
        3. **Real 7B Cartridge Spectral Geometry (`Stiefel` vs `Kaiming`):**
           Computes singular value spectra, effective rank `exp(H(s))`, L2 norms, and pairwise
           cross-task cosines of the archived 7B `B_m` matrices across `q_proj, v_proj, o_proj, down_proj`.

Saves results to `benchmarks/results_exp014bc_mlx_frontiers.json`.
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlx.core as mx
import numpy as np

from benchmarks.run_exp011_m5_pro_lora_skill_bank import (
    MODULE_PRESETS,
    build_regime_splits,
    evaluate_pairs,
    measure_canary,
)
from benchmarks.run_exp012_external_standard_cl_mlx import (
    TASK_ORDERS,
    load_external_task_splits,
)
from lazarus_cl.config import LazarusCLConfig
from lazarus_cl.lora_skill_bank import LoRASkillBank
from lazarus_cl.mlx_backend import MLXLazarusAgent

MODEL_ID = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# Diverse external OOD Canary prompts (never seen during DBpedia/Yelp/Yahoo/AG News training)
OOD_SUITES: Dict[str, List[Tuple[str, str]]] = {
    "math_arithmetic": [
        ("Solve the math word problem and give only the final number.\nProblem: A train travels 60 km/h for 3 hours, then 80 km/h for 2 hours. What is the total distance in km?\nAnswer:", " 340"),
        ("Solve the math word problem and give only the final number.\nProblem: Alice has 24 apples. She gives 1/3 to Bob and eats 2. How many apples remain?\nAnswer:", " 14"),
        ("Solve the math word problem and give only the final number.\nProblem: A rectangle has width 7 cm and perimeter 30 cm. What is its area in square cm?\nAnswer:", " 56"),
        ("Solve the math word problem and give only the final number.\nProblem: If 5 notebooks cost 15 dollars, how much do 12 notebooks cost in dollars?\nAnswer:", " 36"),
    ],
    "python_code": [
        ("Complete the Python function body cleanly.\ndef is_palindrome(s: str) -> bool:\n    return", " s == s[::-1]"),
        ("Complete the Python function body cleanly.\ndef factorial(n: int) -> int:\n    return 1 if n <= 1 else", " n * factorial(n - 1)"),
        ("Complete the Python function body cleanly.\ndef sum_even(nums: list[int]) -> int:\n    return", " sum(x for x in nums if x % 2 == 0)"),
        ("Complete the Python function body cleanly.\ndef flatten(nested: list[list[int]]) -> list[int]:\n    return", " [x for sub in nested for x in sub]"),
    ],
    "general_factual_qa": [
        ("Answer the general knowledge question concisely.\nQuestion: What is the chemical symbol for gold?\nAnswer:", " Au"),
        ("Answer the general knowledge question concisely.\nQuestion: Who painted the Mona Lisa?\nAnswer:", " Leonardo da Vinci"),
        ("Answer the general knowledge question concisely.\nQuestion: What is the largest planet in our solar system?\nAnswer:", " Jupiter"),
        ("Answer the general knowledge question concisely.\nQuestion: In which year did World War II end?\nAnswer:", " 1945"),
    ],
}


def run_exp014b_regime1_and_h4_7b() -> Dict[str, Any]:
    print("\n=== [Exp #014B] Real 7B Regime I (Shared-Prompt) Bayesian Invariance + H4 Stiefel vs Kaiming ===")
    splits = {
        r: build_regime_splits(r, id_offset=0)
        for r in ("protocol_alpha", "protocol_beta", "hybrid_ab", "alien_cobalt")
    }

    results: Dict[str, Any] = {}
    for basis in ("stiefel", "kaiming"):
        storage_dir = Path(f"models/exp014b_{basis}_qwen2_5_7b")
        if storage_dir.exists():
            shutil.rmtree(storage_dir)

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
        if basis == "stiefel":
            agent.init_orthonormal_lora_a(seed=42)
        else:
            mx.random.seed(42)
            agent.reset_active_lora(keep_a_basis=False)

        agent.lora_skill_bank.max_loss_to_crystallize = 1.80
        agent.lora_skill_bank.min_obs_to_crystallize = 4
        agent.lora_skill_bank.min_zero_anchor_gain = 0.35
        agent.lora_skill_bank.boltzmann_beta = 1.8

        canary_base = measure_canary(agent)
        phase_res: Dict[str, Any] = {}
        for reg in ("protocol_alpha", "protocol_beta"):
            agent.reset_active_lora(keep_a_basis=True)
            ttt = agent.fast_ttt_adapt(
                splits[reg]["train"],
                steps=18,
                lr=1.5e-3,
                freeze_lora_a=True,
                accumulate_batch=True,
                cosine_decay=True,
                early_stop_loss=0.03,
            )
            ev = evaluate_pairs(agent, splits[reg]["test"], reg)
            sid = agent.crystallize_lora_skill(
                name=reg,
                trailing_loss=ev["mean_nll"],
                n_obs=len(splits[reg]["train"]),
                only_b=True,
                prototype_prompts=splits[reg]["train"],
            )
            phase_res[reg] = {"ttt": ttt, "eval": ev, "skill_id": sid}
            print(
                f"  [{basis:7s}] Trained {reg:15s}: NLL={ev['mean_nll']} | Exact={ev['exact_match']*100:5.1f}% | "
                f"Slot={ev['slot_accuracy']*100:5.1f}% | {ttt['elapsed_s']}s"
            )

        # 1. Exact return to protocol_alpha WITH Bayesian domain prototypes enabled
        agent.reset_active_lora(keep_a_basis=True)
        ret_a = agent.recall_lora_skill(
            splits["protocol_alpha"]["probe"],
            apply_if_adopted=True,
            shift_detected=True,
            only_b=True,
            use_domain_prototype=True,
        )
        ev_ret_a = evaluate_pairs(agent, splits["protocol_alpha"]["test"], "protocol_alpha")

        # 2. Compositional hybrid_ab (single Alpha, single Beta, and Step-0 Boltzmann Blend!)
        single_hyb: Dict[str, Any] = {}
        for sk in agent.lora_skill_bank.skills:
            agent.load_active_lora_weights(sk.weights)
            single_hyb[sk.name] = evaluate_pairs(agent, splits["hybrid_ab"]["test"], "hybrid_ab")

        # Also evaluate exact 50/50 linear blend (direct H4 composition test!)
        w_a = agent.lora_skill_bank.skills[0].weights
        w_b = agent.lora_skill_bank.skills[1].weights
        w_5050 = {k: (0.5 * w_a[k] + 0.5 * w_b[k]).astype(np.float32) for k in w_a}
        agent.load_active_lora_weights(w_5050)
        ev_5050 = evaluate_pairs(agent, splits["hybrid_ab"]["test"], "hybrid_ab")

        agent.reset_active_lora(keep_a_basis=True)
        ret_hyb = agent.recall_lora_skill(
            splits["hybrid_ab"]["probe"],
            apply_if_adopted=True,
            shift_detected=True,
            only_b=True,
            use_domain_prototype=True,
        )
        ev_hyb_s0 = evaluate_pairs(agent, splits["hybrid_ab"]["test"], "hybrid_ab")

        # 3. Same-manifold Alien Cobalt (MUST be rejected via Completion Surprise Zero-Anchor!)
        agent.reset_active_lora(keep_a_basis=True)
        ret_alien = agent.recall_lora_skill(
            splits["alien_cobalt"]["probe"],
            apply_if_adopted=True,
            shift_detected=True,
            only_b=True,
            reset_on_zero_anchor=True,
            use_domain_prototype=True,
        )
        canary_after = measure_canary(agent)
        mem = agent.memory_guard.check(phase=f"exp014b_{basis}_end")

        print(
            f"  [{basis:7s}] Return Alpha: adopted={ret_a.adopted} (id={ret_a.best_skill_id}, z={ret_a.domain_z_score}, "
            f"rec_steps={ret_a.recommended_steps}) | Exact={ev_ret_a['exact_match']*100:.1f}% NLL={ev_ret_a['mean_nll']}"
        )
        print(
            f"  [{basis:7s}] Hybrid A+B  : Alpha={single_hyb['protocol_alpha']['mean_nll']} | "
            f"Beta={single_hyb['protocol_beta']['mean_nll']} | 50/50={ev_5050['mean_nll']} (Slot {ev_5050['slot_accuracy']*100:.1f}%) | "
            f"BoltzS0={ev_hyb_s0['mean_nll']} (mode={ret_hyb.mode}, w={ret_hyb.weights})"
        )
        print(
            f"  [{basis:7s}] Alien Cobalt: adopted={ret_alien.adopted} (ood_dom={ret_alien.ood_rejected_by_domain}, "
            f"z={ret_alien.domain_z_score}, zero={ret_alien.zero_loss} vs best={ret_alien.best_skill_loss}) | "
            f"Canary Δ={round(canary_after - canary_base, 4)}"
        )

        results[basis] = {
            "phases": phase_res,
            "return_alpha": {
                "adopted": ret_a.adopted,
                "best_skill_id": ret_a.best_skill_id,
                "mode": ret_a.mode,
                "domain_z_score": ret_a.domain_z_score,
                "recommended_steps": ret_a.recommended_steps,
                "eval": ev_ret_a,
            },
            "hybrid_ab": {
                "single_alpha": single_hyb["protocol_alpha"],
                "single_beta": single_hyb["protocol_beta"],
                "exact_5050_linear": ev_5050,
                "boltzmann_step0": {
                    "mode": ret_hyb.mode,
                    "weights": ret_hyb.weights,
                    "eval": ev_hyb_s0,
                },
            },
            "alien_cobalt": {
                "adopted": ret_alien.adopted,
                "ood_rejected_by_domain": ret_alien.ood_rejected_by_domain,
                "domain_z_score": ret_alien.domain_z_score,
                "zero_loss": ret_alien.zero_loss,
                "best_skill_loss": ret_alien.best_skill_loss,
                "canary_delta": round(canary_after - canary_base, 4),
            },
            "peak_ram_gb": mem["peak_gb"],
        }
        del agent
        gc.collect()
        mx.clear_cache()

    return results


def _effective_rank(mat: np.ndarray) -> float:
    """Roy-Vetterli effective rank exp(H(s)) of a 2D matrix."""
    s = np.linalg.svd(mat.astype(np.float64), compute_uv=False)
    s = s[s > 1e-12]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def run_exp014c_adversarial_and_geometry() -> Dict[str, Any]:
    print("\n=== [Exp #014C] 4-Domain OOD Canary Suite, Instruction-Stripped Control & Spectral Geometry ===")
    task_order = TASK_ORDERS[1]
    all_splits = load_external_task_splits(list(task_order) + ["boolq"], n_train=48, n_probe=4, n_test=100, seed=42)

    stiefel_dir = Path("models/exp012_order1_stiefel_qwen2_5_7b_instruct_4bit")
    kaiming_dir = Path("models/exp012_order1_kaiming_qwen2_5_7b_instruct_4bit")

    # 1. Spectral Geometry of real 7B archived B_m cartridges (Stiefel vs Kaiming)
    geometry: Dict[str, Any] = {}
    for label, dpath in (("stiefel", stiefel_dir), ("kaiming", kaiming_dir)):
        bank_dir = dpath / "lora_skill_bank"
        if not (bank_dir / "index.json").exists():
            print(f"  [Skip geometry] {bank_dir} not found.")
            continue
        bank = LoRASkillBank.load(bank_dir)
        per_skill = {}
        pair_cos = {}
        for i, sk in enumerate(bank.skills):
            eranks = [_effective_rank(v) for v in sk.weights.values() if v.ndim == 2]
            l2 = math.sqrt(sum(float(np.sum(v * v)) for v in sk.weights.values()))
            per_skill[sk.name] = {
                "l2_norm": round(l2, 4),
                "mean_effective_rank": round(float(np.mean(eranks)), 3),
                "min_effective_rank": round(float(np.min(eranks)), 3),
                "max_effective_rank": round(float(np.max(eranks)), 3),
                "fp16_mb": round(sk.memory_bytes / (1024.0 * 1024.0), 4),
            }
            for j in range(i + 1, len(bank.skills)):
                sk2 = bank.skills[j]
                pair_cos[f"{sk.name}__{sk2.name}"] = round(float(np.dot(sk.unit_vec, sk2.unit_vec)), 4)
        mean_abs_cos = round(float(np.mean([abs(v) for v in pair_cos.values()])), 4) if pair_cos else 0.0
        geometry[label] = {
            "per_skill": per_skill,
            "pairwise_cosine": pair_cos,
            "mean_abs_pairwise_cosine": mean_abs_cos,
        }
        print(f"  [Geometry {label:7s}] mean |cos(B_i, B_j)|={mean_abs_cos:.4f} | eff_ranks={ {k: v['mean_effective_rank'] for k, v in per_skill.items()} }")

    # 2. Load Stiefel 7B model + archived 4-task bank for 4-Domain OOD Canary Suite & Instruction-Stripped test
    cfg = LazarusCLConfig()
    cfg.memory_budget.max_ram_gb = 16.0
    cfg.seed = 42
    cfg.olora.rank = 16
    cfg.olora.alpha = 32.0

    agent = MLXLazarusAgent(
        model_id=MODEL_ID,
        config=cfg,
        storage_dir=stiefel_dir,
        target_layers=8,
        target_modules=MODULE_PRESETS["qvod"],
    )
    agent.init_orthonormal_lora_a(seed=42)

    # 2A. 4-Domain OOD Canary Rejection (`boolq`, `math_arithmetic`, `python_code`, `general_factual_qa`)
    ood_results: Dict[str, Any] = {}
    all_ood = {"boolq": all_splits["boolq"]["probe"], **OOD_SUITES}
    print("\n  [4-Domain OOD Canary Stress Test (Zero-Anchor vs Forced Active Skill Drift)]:")
    for ood_name, probes in all_ood.items():
        agent.reset_active_lora(keep_a_basis=True)
        z_nll = sum(agent.compute_completion_surprise(p, c) for p, c in probes) / len(probes)

        # Measure worst active-skill NLL drift if a skill remained mounted
        active_nlls = []
        for sk in agent.lora_skill_bank.skills:
            agent.load_active_lora_weights(sk.weights)
            active_nlls.append(sum(agent.compute_completion_surprise(p, c) for p, c in probes) / len(probes))

        # Test Bayesian Dual-Gate OOD Rejection
        agent.reset_active_lora(keep_a_basis=True)
        ret = agent.recall_lora_skill(
            probes, apply_if_adopted=True, shift_detected=True, only_b=True, use_domain_prototype=True
        )
        post_nll = sum(agent.compute_completion_surprise(p, c) for p, c in probes) / len(probes)

        # Also test NLL-only (no domain prototype) to expose Format-vs-Semantics risk!
        agent.reset_active_lora(keep_a_basis=True)
        ret_nll = agent.recall_lora_skill(
            probes, apply_if_adopted=False, shift_detected=True, only_b=True, use_domain_prototype=False
        )

        ood_results[ood_name] = {
            "zero_anchor_nll": round(z_nll, 4),
            "post_recall_nll": round(post_nll, 4),
            "nll_delta": round(post_nll - z_nll, 4),
            "worst_mounted_skill_nll": round(max(active_nlls), 4),
            "best_mounted_skill_nll": round(min(active_nlls), 4),
            "bayesian_adopted": ret.adopted,
            "ood_rejected_by_domain": ret.ood_rejected_by_domain,
            "domain_z_score": ret.domain_z_score,
            "domain_cosine": ret.domain_cosine,
            "probe_latency_ms": ret.probe_latency_ms,
            "nll_only_adopted": ret_nll.adopted,
        }
        print(
            f"    {ood_name:20s}: adopted={ret.adopted} (ood_dom={ret.ood_rejected_by_domain}, z={ret.domain_z_score}, "
            f"lat={ret.probe_latency_ms:.0f}ms) | NLL Δ={post_nll - z_nll:+.4f} "
            f"(mounted range [{min(active_nlls):.3f}..{max(active_nlls):.3f}]) | nll_only_adopted={ret_nll.adopted}"
        )

    # 2B. Instruction-Stripped Raw-Text Blind Routing Control (Reviewer #2 Stress Test!)
    print("\n  [Instruction-Stripped Raw-Text Control (NO task instructions in prompts!)]:")

    def strip_instr(prompt: str) -> str:
        lines = prompt.splitlines()
        return "\n".join(lines[1:]) if len(lines) > 1 else prompt

    # Build a temporary bank with the EXACT SAME 4 trained LoRA weights, but prototypes extracted from RAW TEXT ONLY
    raw_bank = LoRASkillBank(
        min_zero_anchor_gain=0.35,
        boltzmann_beta=1.8,
        domain_vmf_kappa=10.0,
        proto_ood_z_threshold=3.5,
        max_loss_to_crystallize=5.0,
    )
    for sk, t_name in zip(agent.lora_skill_bank.skills, task_order):
        raw_train_prompts = [strip_instr(p) for p, _ in all_splits[t_name]["train"]]
        raw_embs = agent.extract_prompt_embeddings(raw_train_prompts, use_zero_anchor=True)
        raw_bank.crystallize(
            sk.weights, trailing_loss=sk.crystallized_loss, n_obs=48, name=t_name, prototype_embeddings=raw_embs
        )

    # Evaluate across 20 disjoint 4-shot test batches per task (80 in-domain batches + 20 BoolQ OOD batches!)
    raw_id_hits = 0
    raw_id_total = 0
    raw_per_task: Dict[str, Any] = {}
    for sid, t_name in enumerate(task_order):
        test_pairs = all_splits[t_name]["test"]
        hits = 0
        n_batches = 20  # 20 x 4 = 80 test examples
        for b in range(n_batches):
            batch_pairs = test_pairs[b * 4 : (b + 1) * 4]
            q_raw = agent.extract_prompt_embeddings([strip_instr(p) for p, _ in batch_pairs], use_zero_anchor=True)

            # Use pure zero-label prototype + dummy flat NLL (0.0) to isolate pure content manifold routing,
            # AND full Bayesian Dual-Gate with actual completion NLL on the 4 raw probes!
            def ev_raw(cand: Dict[str, np.ndarray]) -> float:
                agent.load_active_lora_weights(cand)
                return sum(agent.compute_completion_surprise(p, c) for p, c in batch_pairs) / len(batch_pairs)

            ret = raw_bank.retrieve_and_blend(ev_raw, query_embeddings=q_raw, shift_detected=True)
            hits += int(ret.adopted and ret.best_skill_id == sid)
        raw_id_hits += hits
        raw_id_total += n_batches
        raw_per_task[t_name] = {"hits": hits, "total": n_batches, "routing_acc": round(hits / n_batches, 4)}
        print(f"    Raw-Text 4-shot [{t_name:20s}]: {hits}/{n_batches} ({hits/n_batches*100:.1f}%)")

    bq_rej = 0
    for b in range(20):
        batch_pairs = all_splits["boolq"]["test"][b * 4 : (b + 1) * 4]
        q_raw = agent.extract_prompt_embeddings([strip_instr(p) for p, _ in batch_pairs], use_zero_anchor=True)

        def ev_bq(cand: Dict[str, np.ndarray]) -> float:
            agent.load_active_lora_weights(cand)
            return sum(agent.compute_completion_surprise(p, c) for p, c in batch_pairs) / len(batch_pairs)

        ret = raw_bank.retrieve_and_blend(ev_bq, query_embeddings=q_raw, shift_detected=True)
        bq_rej += int(not ret.adopted)

    print(
        f"    Raw-Text SUMMARY: In-Domain 4-shot Routing={raw_id_hits}/{raw_id_total} ({raw_id_hits/raw_id_total*100:.1f}%) | "
        f"BoolQ OOD Rejection={bq_rej}/20 ({bq_rej/20*100:.1f}%)"
    )

    del agent
    gc.collect()
    mx.clear_cache()

    return {
        "spectral_geometry": geometry,
        "four_domain_ood_canary": ood_results,
        "instruction_stripped_raw_text_control": {
            "per_task": raw_per_task,
            "overall_routing_acc": round(raw_id_hits / max(raw_id_total, 1), 4),
            "boolq_ood_rejection_rate": round(bq_rej / 20.0, 4),
            "n_in_domain_batches": raw_id_total,
            "n_boolq_batches": 20,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    report = {
        "experiment": "Exp #014B & #014C — Real 7B Apple Silicon MLX Frontier Verification & Adversarial Controls",
        "model_id": MODEL_ID,
        "exp014b_regime1_and_h4_7b": run_exp014b_regime1_and_h4_7b(),
        "exp014c_adversarial_and_geometry": run_exp014c_adversarial_and_geometry(),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = Path("benchmarks/results_exp014bc_mlx_frontiers.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Exp #014B/C results in {report['total_elapsed_s']}s to {out_path}")


if __name__ == "__main__":
    main()
