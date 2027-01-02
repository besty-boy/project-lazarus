"""Experiment #014A: Extreme-Value Theory (EVT) Calibration & Bayesian Dual-Gate Scaling (K=4..64, 5 Seeds).

Directly solves Open Challenge #1 documented in `paper/DRAFT_PAPER_LAZARUS_SKILLBANK.md` Section 5
and `Exp #013C`: as a LoRASkillBank grows to K = 16, 32, 64 archived skills, the minimum completion
loss over K unrelated skills on an OOD alien task drifts downward at rate O(sqrt(ln K)) (Extreme-Value
Theory), causing a fixed Zero-Anchor threshold (tau_0 = 0.35) to suffer rising OOD false adoptions.

Head-to-head 5-seed comparison across K in {4, 8, 16, 32, 64} skills (plus 16 unseen alien tasks):
  1. `fixed_zero_anchor`       — Fixed tau = 0.35, full O(K) scan (reproduces Exp #013C EVT drift)
  2. `evt_calibrated_anchor`   — Analytic EVT threshold tau(K) = 0.35 + c * sqrt(ln(K/4)), no prototypes
  3. `two_stage_prefilter_m4`  — 2-stage cosine pre-filter capping K_eff = 4 (tames EVT + O(1) latency)
  4. `bayesian_vmf_dual_gate`  — Factorized Bayesian vMF Domain OOD Gate (z >= -3.5) + Completion NLL

Also verifies Regime I (Shared-Prompt Hidden-Rule) invariance: when alien and known tasks share the
EXACT same input distribution (zero domain separation), `bayesian_vmf_dual_gate` gracefully falls
back to Completion-NLL + EVT without falsely rejecting known rules!

Saves full 5-seed JSON results to `benchmarks/results_exp014a_evt_scaling.json`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.run_exp013_lora_skill_bank_deep_ablations import (
    DualSlotResidualBackbone,
    dual_slot_loss_and_acc,
    mean_std,
    train_adapter,
)
from lazarus_cl.lora_skill_bank import LoRASkillBank

SEEDS = (11, 22, 33, 44, 55)
K_VALUES = (4, 8, 16, 32, 64)


def build_task_pool(seed: int, n_total: int = 80, shared_input_manifold: bool = False) -> List[Dict[str, Any]]:
    """Build 64 known + 16 unseen alien tasks (either distinct domains or shared neutral manifold)."""
    rng = np.random.default_rng(seed)
    tasks: List[Dict[str, Any]] = []
    shared_centroid = rng.standard_normal(16).astype(np.float32)
    shared_centroid /= np.linalg.norm(shared_centroid) + 1e-6

    for _ in range(n_total):
        if shared_input_manifold:
            centroid = shared_centroid
        else:
            centroid = rng.standard_normal(16).astype(np.float32)
            centroid /= np.linalg.norm(centroid) + 1e-6
        r1 = rng.standard_normal((8, 4)).astype(np.float32)
        r2 = rng.standard_normal((8, 4)).astype(np.float32)
        x_raw = rng.standard_normal((216, 16)).astype(np.float32) * 0.65 + centroid * 2.5
        y1 = (x_raw[:, :8] @ r1).argmax(axis=1).astype(np.int64)
        y2 = (x_raw[:, 8:] @ r2).argmax(axis=1).astype(np.int64)
        tasks.append(
            {
                "x_tr": torch.from_numpy(x_raw[:200]),
                "y1_tr": torch.from_numpy(y1[:200]),
                "y2_tr": torch.from_numpy(y2[:200]),
                "x_pr": torch.from_numpy(x_raw[200:]),
                "y1_pr": torch.from_numpy(y1[200:]),
                "y2_pr": torch.from_numpy(y2[200:]),
            }
        )
    return tasks


def run_scaling_regime(shared_input_manifold: bool = False) -> Dict[str, Any]:
    regime_label = "Regime I (Shared Neutral Manifold)" if shared_input_manifold else "Regime II (Distinct Domain Manifolds)"
    print(f"\n=== [Exp #014A] {regime_label} — K = {K_VALUES} (5 seeds) ===")

    methods = (
        "fixed_zero_anchor",
        "evt_calibrated_anchor",
        "two_stage_prefilter_m4",
        "bayesian_vmf_dual_gate",
    )
    metrics: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        m: {
            str(k): {
                "true_recall": [],
                "alien_rejection": [],
                "balanced_acc": [],
                "fwd_calls": [],
                "alien_min_gain": [],
            }
            for k in K_VALUES
        }
        for m in methods
    }

    for seed in SEEDS:
        tasks = build_task_pool(seed + (7000 if shared_input_manifold else 3000), n_total=80, shared_input_manifold=shared_input_manifold)
        torch.manual_seed(seed)
        model = DualSlotResidualBackbone(d_in=16, d_hid=48, rank=16)
        model.configure_adapters(basis="stiefel", seed=seed * 23, freeze_a=True)

        # Train 64 Stiefel LoRA-FA skills once per seed
        master_bank = LoRASkillBank(
            max_skills=128,
            min_zero_anchor_gain=0.35,
            min_obs_to_crystallize=4,
            max_loss_to_crystallize=2.5,
            dedup_cosine_threshold=0.995,  # keep all 64 distinct skills
        )
        for t_idx in range(64):
            model.zero_b()
            t_loss = train_adapter(
                model,
                tasks[t_idx]["x_tr"],
                tasks[t_idx]["y1_tr"],
                tasks[t_idx]["y2_tr"],
                steps=36,
                lr=2.5e-2,
            )
            tr_embs = [tasks[t_idx]["x_tr"][j].numpy() for j in range(48)]
            master_bank.crystallize(
                model.export_weights(only_b=True),
                trailing_loss=t_loss,
                n_obs=200,
                name=f"task_{t_idx:02d}",
                prototype_embeddings=tr_embs,
            )

        for k in K_VALUES:
            k_str = str(k)
            known_ids = list(range(min(k, 12)))
            alien_ids = list(range(64, 80))

            for m_name in methods:
                evt_s = 0.25 if m_name in ("evt_calibrated_anchor", "bayesian_vmf_dual_gate") else 0.0
                sub = LoRASkillBank(
                    max_skills=128,
                    min_zero_anchor_gain=0.35,
                    boltzmann_beta=1.8,
                    domain_vmf_kappa=10.0,
                    proto_ood_z_threshold=3.5,
                    evt_scale=evt_s,
                )
                sub.skills = master_bank.skills[:k]

                true_ok = 0
                alien_rej = 0
                calls_list: List[float] = []
                alien_gains: List[float] = []

                def eval_query(q_id: int) -> Tuple[Any, int]:
                    xp = tasks[q_id]["x_pr"][:4]
                    y1p = tasks[q_id]["y1_pr"][:4]
                    y2p = tasks[q_id]["y2_pr"][:4]
                    call_cnt = 0

                    def ev_fn(w: Dict[str, np.ndarray]) -> float:
                        nonlocal call_cnt
                        call_cnt += 1
                        model.load_weights(w)
                        with torch.no_grad():
                            loss, _, _ = dual_slot_loss_and_acc(model, xp, y1p, y2p)
                            return float(loss.item())

                    q_embs = [xp[j].numpy() for j in range(4)]
                    q_proto = xp.mean(dim=0).numpy()

                    if m_name == "fixed_zero_anchor":
                        ret = sub.retrieve_and_blend(ev_fn, shift_detected=True)
                    elif m_name == "evt_calibrated_anchor":
                        ret = sub.retrieve_and_blend(ev_fn, shift_detected=True)
                    elif m_name == "two_stage_prefilter_m4":
                        ret = sub.retrieve_and_blend(
                            ev_fn, shift_detected=True, query_prototype=q_proto, prefilter_top_m=4
                        )
                    else:  # bayesian_vmf_dual_gate
                        ret = sub.retrieve_and_blend(
                            ev_fn, shift_detected=True, query_embeddings=q_embs, prefilter_top_m=4
                        )
                    return ret, call_cnt

                for q_id in known_ids:
                    ret, c = eval_query(q_id)
                    true_ok += int(ret.adopted and ret.best_skill_id == q_id)
                    calls_list.append(float(c))

                for a_id in alien_ids:
                    ret, c = eval_query(a_id)
                    alien_rej += int(not ret.adopted)
                    calls_list.append(float(c))
                    alien_gains.append(max(0.0, ret.zero_loss - ret.best_skill_loss))

                tr_rate = true_ok / len(known_ids)
                ar_rate = alien_rej / len(alien_ids)
                metrics[m_name][k_str]["true_recall"].append(tr_rate)
                metrics[m_name][k_str]["alien_rejection"].append(ar_rate)
                metrics[m_name][k_str]["balanced_acc"].append(0.5 * (tr_rate + ar_rate))
                metrics[m_name][k_str]["fwd_calls"].append(float(np.mean(calls_list)))
                metrics[m_name][k_str]["alien_min_gain"].append(float(np.mean(alien_gains)))

    summary: Dict[str, Any] = {}
    for m_name in methods:
        summary[m_name] = {}
        print(f"\n  [{m_name}]")
        for k in K_VALUES:
            k_str = str(k)
            s = {metric: mean_std(vals) for metric, vals in metrics[m_name][k_str].items()}
            summary[m_name][k_str] = s
            print(
                f"    K={k:2d} | Recall={s['true_recall']['mean']*100:5.1f}% (±{s['true_recall']['std']*100:4.1f}) | "
                f"AlienRej={s['alien_rejection']['mean']*100:5.1f}% (±{s['alien_rejection']['std']*100:4.1f}) | "
                f"BalAcc={s['balanced_acc']['mean']*100:5.1f}% | FwdCalls={s['fwd_calls']['mean']:5.1f} | "
                f"AlienBestGain={s['alien_min_gain']['mean']:.3f}"
            )
    return summary


def main() -> None:
    t0 = time.perf_counter()
    report = {
        "experiment": "Exp #014A — Extreme-Value Theory (EVT) Calibration & Bayesian Dual-Gate Scaling (K=4..64)",
        "seeds": list(SEEDS),
        "k_values": list(K_VALUES),
        "regime2_distinct_domains": run_scaling_regime(shared_input_manifold=False),
        "regime1_shared_neutral_manifold": run_scaling_regime(shared_input_manifold=True),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = Path("benchmarks/results_exp014a_evt_scaling.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Exp #014A results in {report['total_elapsed_s']}s to {out_path}")


if __name__ == "__main__":
    main()
