"""Experiment #009 (Lazarus v3): Validation of 3 Novel Continual Reasoning Mechanisms.

Tests the 3 original inventions specified in
`notes/GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md` and implemented in
`src/lazarus_cl/lazarus_v3_engine.py`:

  9A. Mechanistic OOD Value Probe (`MechanisticValueProbe`) + Active Epistemic Experimentation:
      - Zero-shot OOD AUROC & ECE vs Lazarus v2 `V_phi(z)` (which plateaued at 0.631 in Exp #008C).
      - Active Epistemic Probing vs Passive Random vs Softmax Entropy across 12 unseen OOD rules
        (sample efficiency, AUC, rounds to mastery).
  9B. Surprise-Indexed `FastWeightSkillBank` (~34 KB/skill) with Boltzmann Compositional Blending:
      - 4-phase unannounced shifts across 4 OOD rule sets with 3 controlled Phase-4 branches:
          (1) Exact 1-Shot Return (`A -> B -> C -> A`)
          (2) Mutated Hybrid Positive Transfer (`A -> B -> C -> A'`)
          (3) Alien Orthogonal Anti-Negative-Transfer (`A -> B -> C -> D_alien`)
  9C. Solving the Exp #008B Depth-Conditioning Paradox (`SpectralStepGatedCore` +
      `ValueGuidedAdaptiveHalting`) on BOTH 1-Hop OOD Rules AND Deep 2-Hop Pointer-Routing OOD Rules.
  9D. Unified Lazarus v3 End-to-End 4-Phase Multi-Shift Arena (`InContext_RAG_Frozen` vs
      `Lazarus_v2_Full` vs `Lazarus_v3_Full`).

Saves raw JSON results to `benchmarks/results_exp009_lazarus_v3_inventions.json`.
"""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from lazarus_cl.continual_reasoning_engine import (
    InContextFrozenBaseline,
    ReasoningEngineConfig,
    RuleSpec,
    SmallContinualReasoningEngine,
)
from lazarus_cl.lazarus_v3_engine import (
    DeepTwoHopRuleArena,
    LazarusV3Config,
    LazarusV3Engine,
)

torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Metrics Helpers
# ---------------------------------------------------------------------------


def _auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 8) -> float:
    n = len(probs)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [
            i
            for i, p in enumerate(probs)
            if (p >= lo and (p < hi or (b == n_bins - 1 and p <= hi)))
        ]
        if not idxs:
            continue
        avg_p = sum(probs[i] for i in idxs) / len(idxs)
        avg_y = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_p - avg_y)
    return ece


# ---------------------------------------------------------------------------
# Meta-Training Helpers (Fair Matched Budgets for v2 vs v3)
# ---------------------------------------------------------------------------


def _meta_train_v2(
    arena: DeepTwoHopRuleArena,
    train_rules: Sequence[RuleSpec],
    recurrent_steps: int,
    outer_steps: int = 150,
    inner_steps: int = 4,
    inner_lr: float = 0.28,
    second_order: bool = True,
    seed: int = 42,
) -> Tuple[SmallContinualReasoningEngine, Dict[str, float], float]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    cfg = ReasoningEngineConfig(d_model=64, ffn_mult=2, recurrent_steps=recurrent_steps)
    model = SmallContinualReasoningEngine(cfg)
    slow_params = [p for n, p in model.named_parameters() if "fast_" not in n]
    opt = torch.optim.AdamW(slow_params, lr=4e-3, weight_decay=1e-4)

    t0 = time.perf_counter()
    last: Dict[str, float] = {}
    for _ in range(outer_steps):
        batch = [arena.make_dataset(r, n_support=20, n_query=24, rng=rng) for r in rng.sample(list(train_rules), 4)]
        last = model.bilevel_meta_train_step(
            batch,
            outer_optimizer=opt,
            inner_steps=inner_steps,
            inner_lr=inner_lr,
            second_order=second_order,
        )
    return model, last, round(time.perf_counter() - t0, 2)


def _meta_train_v3(
    arena: DeepTwoHopRuleArena,
    train_rules: Sequence[RuleSpec],
    max_steps: int = 4,
    outer_steps: int = 150,
    inner_steps: int = 4,
    inner_lr: float = 0.32,
    second_order: bool = True,
    seed: int = 42,
) -> Tuple[LazarusV3Engine, Dict[str, float], float]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    cfg = LazarusV3Config(
        d_model=64,
        ffn_mult=2,
        max_recurrent_steps=max_steps,
        recurrent_steps=max_steps,
        in_place_ttt_lr=0.26,
        fast_norm_cap=6.5,
        head_norm_cap=4.5,
        deep_supervision_weight=0.20,
    )
    model = LazarusV3Engine(cfg)
    slow_params = [
        p for n, p in model.named_parameters() if "fast_delta" not in n and "fast_bias" not in n
    ]
    opt = torch.optim.AdamW(slow_params, lr=4e-3, weight_decay=1e-4)

    t0 = time.perf_counter()
    last: Dict[str, float] = {}
    for _ in range(outer_steps):
        batch = [arena.make_dataset(r, n_support=20, n_query=24, rng=rng) for r in rng.sample(list(train_rules), 4)]
        last = model.bilevel_meta_train_step(
            batch,
            outer_optimizer=opt,
            inner_steps=inner_steps,
            inner_lr=inner_lr,
            second_order=second_order,
        )
    return model, last, round(time.perf_counter() - t0, 2)


# ---------------------------------------------------------------------------
# Sub-Experiment 9A: Mechanistic OOD Value Probe + Active Epistemic Probing
# ---------------------------------------------------------------------------


def run_exp9a(
    arena: DeepTwoHopRuleArena,
    ood_rules: Sequence[RuleSpec],
    v2_model: SmallContinualReasoningEngine,
    v3_model: LazarusV3Engine,
) -> Dict[str, object]:
    print("[Exp 9A] Evaluating Mechanistic OOD Value Probe & Active Epistemic Probing...", flush=True)

    # Part 1: Zero-Shot & Online-Calibrated OOD Calibration (v2 V_phi vs v3 MechanisticValueProbe)
    v2_zs_scores: List[float] = []
    v2_zs_labels: List[int] = []
    v2_cal_scores: List[float] = []
    v2_cal_labels: List[int] = []

    v3_zs_scores: List[float] = []
    v3_zs_labels: List[int] = []
    v3_cal_scores: List[float] = []
    v3_cal_labels: List[int] = []

    probe_rounds = {0, 2, 5, 11, 19}
    for idx, rule in enumerate(ood_rules):
        rng = random.Random(900 + idx)
        sx, sy, qx, qy = arena.make_dataset(rule, n_support=40, n_query=48, rng=rng)

        # 1a. v2 zero-shot probe & v2 online-calibrated probe
        for cal_flag, sc_list, lb_list in [
            (False, v2_zs_scores, v2_zs_labels),
            (True, v2_cal_scores, v2_cal_labels),
        ]:
            m2 = copy.deepcopy(v2_model)
            m2.reset_online_state()
            for r in range(20):
                if r in probe_rounds:
                    with torch.no_grad():
                        lg, _, vp = m2.forward_with_fast_override(qx)
                        cor = (lg.argmax(dim=-1) == qy).long()
                        sc_list.extend(float(v) for v in vp.tolist())
                        lb_list.extend(int(c) for c in cor.tolist())
                m2.online_interact_and_learn(
                    sx[r * 2 : (r + 1) * 2],
                    sy[r * 2 : (r + 1) * 2],
                    n_grad_steps=4,
                    use_surprise_gate=False,
                    calibrate_value_online=cal_flag,
                )

        # 1b. v3 MechanisticValueProbe zero-shot & online-calibrated
        for cal_flag, sc_list, lb_list in [
            (False, v3_zs_scores, v3_zs_labels),
            (True, v3_cal_scores, v3_cal_labels),
        ]:
            m3 = copy.deepcopy(v3_model)
            m3.reset_online_state(clear_skill_bank=True)
            for r in range(20):
                if r in probe_rounds:
                    with torch.no_grad():
                        lg, vp, _ = m3.forward_v3(qx, use_adaptive_halting=False)
                        cor = (lg.argmax(dim=-1) == qy).long()
                        sc_list.extend(float(v) for v in vp.tolist())
                        lb_list.extend(int(c) for c in cor.tolist())
                m3.online_interact_and_learn(
                    sx[r * 2 : (r + 1) * 2],
                    sy[r * 2 : (r + 1) * 2],
                    n_grad_steps=4,
                    use_surprise_gate=False,
                    use_skill_bank=False,
                    calibrate_probe_online=cal_flag,
                )

    calibration_results = {
        "n_ood_predictions": len(v3_zs_labels),
        "v2_Vphi_zeroshot": {
            "auroc": round(_auroc(v2_zs_scores, v2_zs_labels), 4),
            "ece": round(_ece(v2_zs_scores, v2_zs_labels), 4),
            "mean_pred": round(sum(v2_zs_scores) / len(v2_zs_scores), 4),
            "empirical_acc": round(sum(v2_zs_labels) / len(v2_zs_labels), 4),
        },
        "v2_Vphi_online_cal": {
            "auroc": round(_auroc(v2_cal_scores, v2_cal_labels), 4),
            "ece": round(_ece(v2_cal_scores, v2_cal_labels), 4),
            "mean_pred": round(sum(v2_cal_scores) / len(v2_cal_scores), 4),
            "empirical_acc": round(sum(v2_cal_labels) / len(v2_cal_labels), 4),
        },
        "v3_MechanisticProbe_zeroshot": {
            "auroc": round(_auroc(v3_zs_scores, v3_zs_labels), 4),
            "ece": round(_ece(v3_zs_scores, v3_zs_labels), 4),
            "mean_pred": round(sum(v3_zs_scores) / len(v3_zs_scores), 4),
            "empirical_acc": round(sum(v3_zs_labels) / len(v3_zs_labels), 4),
        },
        "v3_MechanisticProbe_online_cal": {
            "auroc": round(_auroc(v3_cal_scores, v3_cal_labels), 4),
            "ece": round(_ece(v3_cal_scores, v3_cal_labels), 4),
            "mean_pred": round(sum(v3_cal_scores) / len(v3_cal_scores), 4),
            "empirical_acc": round(sum(v3_cal_labels) / len(v3_cal_labels), 4),
        },
    }

    # Part 2: Active Epistemic Experimentation vs Passive Random vs Softmax Entropy
    n_rounds = 14
    pool_per_round = 24
    boards_per_round = 2
    strategies = ["random", "softmax_entropy", "epistemic_mechanistic"]
    active_results: Dict[str, Dict[str, object]] = {}

    for strat in strategies:
        all_curves: List[List[float]] = []
        rounds_to_60: List[int] = []
        rounds_to_70: List[int] = []
        sel_latencies_ms: List[float] = []

        for idx, rule in enumerate(ood_rules):
            rng = random.Random(1200 + idx)
            # Carve strictly disjoint held-out test boards + round candidate pools
            query_states = arena.sample_states(64, rng=rng)
            qx = torch.tensor(query_states, dtype=torch.long)
            qy = torch.tensor([rule.evaluate(s, arena.n_actions) for s in query_states], dtype=torch.long)
            pool_states = arena.sample_states(n_rounds * pool_per_round, rng=rng, exclude=set(query_states))

            m3 = copy.deepcopy(v3_model)
            m3.reset_online_state(clear_skill_bank=True)
            curve: List[float] = []
            hit_60 = n_rounds + 1
            hit_70 = n_rounds + 1

            for r in range(n_rounds):
                cand_states = pool_states[r * pool_per_round : (r + 1) * pool_per_round]
                cand_x = torch.tensor(cand_states, dtype=torch.long)
                cand_y = torch.tensor([rule.evaluate(s, arena.n_actions) for s in cand_states], dtype=torch.long)

                t_sel = time.perf_counter()
                chosen_idx = m3.select_most_informative_boards(cand_x, n_select=boards_per_round, strategy=strat)
                sel_latencies_ms.append((time.perf_counter() - t_sel) * 1000.0)

                bx = cand_x[chosen_idx]
                by = cand_y[chosen_idx]
                m3.online_interact_and_learn(
                    bx,
                    by,
                    n_grad_steps=4,
                    max_regime_window=28,
                    use_surprise_gate=False,
                    use_skill_bank=False,
                )
                with torch.no_grad():
                    lg, _, _ = m3.forward_v3(qx, use_adaptive_halting=False, compute_probe=False)
                    acc = float((lg.argmax(dim=-1) == qy).float().mean().item())
                curve.append(acc)
                if hit_60 > n_rounds and acc >= 0.60:
                    hit_60 = r + 1
                if hit_70 > n_rounds and acc >= 0.70:
                    hit_70 = r + 1

            all_curves.append(curve)
            rounds_to_60.append(hit_60)
            rounds_to_70.append(hit_70)

        mean_curve = [
            round(sum(c[r] for c in all_curves) / len(all_curves), 4) for r in range(n_rounds)
        ]
        active_results[strat] = {
            "acc_round_4": mean_curve[3],
            "acc_round_8": mean_curve[7],
            "acc_round_14_final": mean_curve[-1],
            "learning_auc": round(sum(mean_curve) / len(mean_curve), 4),
            "mean_rounds_to_60pct": round(sum(rounds_to_60) / len(rounds_to_60), 2),
            "rules_reaching_70pct": sum(1 for v in rounds_to_70 if v <= n_rounds),
            "mean_select_ms": round(sum(sel_latencies_ms) / len(sel_latencies_ms), 3),
            "mean_curve": mean_curve,
        }

    return {
        "ood_calibration": calibration_results,
        "active_epistemic_probing": active_results,
    }


# ---------------------------------------------------------------------------
# Sub-Experiment 9B: FastWeightSkillBank (1-Shot Return, Hybrid, Alien)
# ---------------------------------------------------------------------------


def run_exp9b(
    arena: DeepTwoHopRuleArena,
    ood_rules: Sequence[RuleSpec],
    v3_model: LazarusV3Engine,
) -> Dict[str, object]:
    print("[Exp 9B] Evaluating FastWeightSkillBank (Return A, Hybrid A', Alien D)...", flush=True)
    triplets = [ood_rules[0:3], ood_rules[3:6], ood_rules[6:9], ood_rules[9:12]]
    rounds_abc = 18
    rounds_p4 = 12
    bpr = 2

    records: Dict[str, Dict[str, List[List[float]]]] = {
        "return_A": {"flush_only": [], "skill_bank": []},
        "hybrid_A_prime": {"flush_only": [], "skill_bank": []},
        "alien_D": {"flush_only": [], "skill_bank": []},
    }
    bank_modes: Dict[str, List[str]] = {"return_A": [], "hybrid_A_prime": [], "alien_D": []}
    probe_latencies: List[float] = []
    skill_sizes_kb: List[float] = []
    bank_counts: List[int] = []

    for t_idx, (rA, rB, rC) in enumerate(triplets):
        rng = random.Random(2000 + t_idx)
        rA_mut = arena.mutate_rule_hybrid(rA, suffix=f"hyb{t_idx}")
        rD_alien = arena.make_alien_orthogonal_rule([rA, rB, rC], idx=t_idx)

        stream_abc = [
            arena.make_dataset(r, n_support=rounds_abc * bpr, n_query=48, rng=rng) for r in (rA, rB, rC)
        ]
        stream_p4 = {
            "return_A": arena.make_dataset(rA, n_support=rounds_p4 * bpr, n_query=48, rng=rng),
            "hybrid_A_prime": arena.make_dataset(rA_mut, n_support=rounds_p4 * bpr, n_query=48, rng=rng),
            "alien_D": arena.make_dataset(rD_alien, n_support=rounds_p4 * bpr, n_query=48, rng=rng),
        }

        # Run Phases A -> B -> C once with skill_bank=True and once with flush_only (skill_bank=False)
        for mode_name, sb_flag in [("flush_only", False), ("skill_bank", True)]:
            base_m = copy.deepcopy(v3_model)
            base_m.reset_online_state(clear_skill_bank=True)
            base_m.cfg.enable_skill_bank = sb_flag

            for sx, sy, _, _ in stream_abc:
                for r in range(rounds_abc):
                    base_m.online_interact_and_learn(
                        sx[r * bpr : (r + 1) * bpr],
                        sy[r * bpr : (r + 1) * bpr],
                        n_grad_steps=4,
                        max_regime_window=24,
                        use_surprise_gate=True,
                        use_skill_bank=sb_flag,
                    )
            if sb_flag:
                # Ensure Phase C is also available if shift happens on round 0 of Phase 4
                bank_counts.append(len(base_m.skill_bank))
                if len(base_m.skill_bank) > 0:
                    skill_sizes_kb.append(base_m.skill_bank.total_memory_kb() / len(base_m.skill_bank))

            # Branch Phase 4 into 3 controlled test scenarios
            for scen_name, (sx4, sy4, qx4, qy4) in stream_p4.items():
                m_branch = copy.deepcopy(base_m)
                curve4: List[float] = []
                scen_mode = "none"
                for r in range(rounds_p4):
                    info = m_branch.online_interact_and_learn(
                        sx4[r * bpr : (r + 1) * bpr],
                        sy4[r * bpr : (r + 1) * bpr],
                        n_grad_steps=4,
                        max_regime_window=24,
                        use_surprise_gate=True,
                        use_skill_bank=sb_flag,
                    )
                    if sb_flag and str(info["skill_retrieval_mode"]) != "none":
                        if scen_mode in {"none", "clean_slate_zero_anchor"}:
                            scen_mode = str(info["skill_retrieval_mode"])
                        if m_branch.last_skill_retrieval is not None:
                            probe_latencies.append(float(m_branch.last_skill_retrieval["probe_latency_ms"]))
                    with torch.no_grad():
                        lg, _, _ = m_branch.forward_v3(qx4, use_adaptive_halting=False, compute_probe=False)
                        acc = float((lg.argmax(dim=-1) == qy4).float().mean().item())
                    curve4.append(acc)

                records[scen_name][mode_name].append(curve4)
                if sb_flag:
                    bank_modes[scen_name].append(scen_mode)

    summary: Dict[str, object] = {
        "mean_skills_archived_after_ABC": round(sum(bank_counts) / max(len(bank_counts), 1), 2),
        "memory_per_skill_kb": round(sum(skill_sizes_kb) / max(len(skill_sizes_kb), 1), 2),
        "mean_probe_latency_ms": round(sum(probe_latencies) / max(len(probe_latencies), 1), 3),
        "scenarios": {},
    }
    scen_out: Dict[str, object] = {}
    for scen_name, mode_dict in records.items():
        scen_entry: Dict[str, object] = {"retrieval_modes": bank_modes[scen_name]}
        for mode_name, curves in mode_dict.items():
            mean_c = [round(sum(c[r] for c in curves) / len(curves), 4) for r in range(rounds_p4)]
            scen_entry[mode_name] = {
                "round_1_acc": mean_c[0],
                "round_2_acc": mean_c[1],
                "round_4_acc": mean_c[3],
                "round_8_acc": mean_c[7],
                "final_acc": mean_c[-1],
                "phase4_auc": round(sum(mean_c) / len(mean_c), 4),
                "mean_curve": mean_c,
            }
        # Explicit summary delta
        sb_d = scen_entry["skill_bank"]
        fl_d = scen_entry["flush_only"]
        assert isinstance(sb_d, dict) and isinstance(fl_d, dict)
        scen_entry["delta_round_1_pts"] = round((float(sb_d["round_1_acc"]) - float(fl_d["round_1_acc"])) * 100.0, 2)
        scen_entry["delta_auc_pts"] = round((float(sb_d["phase4_auc"]) - float(fl_d["phase4_auc"])) * 100.0, 2)
        if scen_name == "alien_D":
            esc = sum(1 for m in bank_modes[scen_name] if m in {"clean_slate_zero_anchor", "none"})
            scen_entry["zero_anchor_escape_rate"] = round(esc / max(len(bank_modes[scen_name]), 1), 4)
        scen_out[scen_name] = scen_entry
    summary["scenarios"] = scen_out
    return summary


# ---------------------------------------------------------------------------
# Sub-Experiment 9C: Solving Depth-Conditioning Paradox (1-Hop & Deep 2-Hop)
# ---------------------------------------------------------------------------


def _eval_depth_suite(
    arena: DeepTwoHopRuleArena,
    ood_rules: Sequence[RuleSpec],
    v2_k1: SmallContinualReasoningEngine,
    v2_k4_unbounded: SmallContinualReasoningEngine,
    v3_k4_spectral: LazarusV3Engine,
    n_rounds: int = 20,
    seed_offset: int = 3000,
) -> Dict[str, object]:
    models_spec = [
        ("v2_K1_fixed", "v2", v2_k1, False),
        ("v2_K4_unbounded_paradox", "v2", v2_k4_unbounded, False),
        ("v3_K4_spectral_step_gated", "v3", v3_k4_spectral, False),
        ("v3_K4_adaptive_halting", "v3", v3_k4_spectral, True),
    ]
    out: Dict[str, object] = {
        "learned_step_gammas": v3_k4_spectral.core.step_gammas(),
        "models": {},
    }
    models_out: Dict[str, object] = {}

    for label, kind, template, use_halt in models_spec:
        final_accs: List[float] = []
        aucs: List[float] = []
        steps_list: List[float] = []
        eval_ms_list: List[float] = []
        round_ms_list: List[float] = []

        for idx, rule in enumerate(ood_rules):
            rng = random.Random(seed_offset + idx)
            sx, sy, qx, qy = arena.make_dataset(rule, n_support=n_rounds * 2, n_query=48, rng=rng)
            m = copy.deepcopy(template)
            if kind == "v2":
                assert isinstance(m, SmallContinualReasoningEngine)
                m.reset_online_state()
            else:
                assert isinstance(m, LazarusV3Engine)
                m.reset_online_state(clear_skill_bank=True)
                m.cfg.enable_adaptive_halting = use_halt

            curve: List[float] = []
            for r in range(n_rounds):
                bx = sx[r * 2 : (r + 1) * 2]
                by = sy[r * 2 : (r + 1) * 2]
                t_r = time.perf_counter()
                if kind == "v2":
                    assert isinstance(m, SmallContinualReasoningEngine)
                    m.online_interact_and_learn(bx, by, n_grad_steps=4, max_regime_window=24, use_surprise_gate=False)
                else:
                    assert isinstance(m, LazarusV3Engine)
                    m.online_interact_and_learn(
                        bx, by, n_grad_steps=4, max_regime_window=24, use_surprise_gate=False, use_skill_bank=False
                    )
                round_ms_list.append((time.perf_counter() - t_r) * 1000.0)

                t_e = time.perf_counter()
                with torch.no_grad():
                    if kind == "v2":
                        assert isinstance(m, SmallContinualReasoningEngine)
                        lg, _, _ = m.forward_with_fast_override(qx)
                        avg_k = float(m.cfg.recurrent_steps)
                    else:
                        assert isinstance(m, LazarusV3Engine)
                        lg, _, ex = m.forward_v3(qx, use_adaptive_halting=use_halt, compute_probe=False)
                        avg_k = float(ex["avg_steps"])  # type: ignore[arg-type]
                    acc = float((lg.argmax(dim=-1) == qy).float().mean().item())
                eval_ms_list.append((time.perf_counter() - t_e) * 1000.0)
                steps_list.append(avg_k)
                curve.append(acc)

            final_accs.append(curve[-1])
            aucs.append(sum(curve) / len(curve))

        models_out[label] = {
            "total_params": template.count_parameters()["total_params"],
            "final_ood_acc": round(sum(final_accs) / len(final_accs), 4),
            "learning_auc": round(sum(aucs) / len(aucs), 4),
            "mean_thought_steps": round(sum(steps_list) / len(steps_list), 3),
            "eval_batch48_ms": round(sum(eval_ms_list) / len(eval_ms_list), 3),
            "online_round_ms": round(sum(round_ms_list) / len(round_ms_list), 2),
        }

    out["models"] = models_out
    return out


# ---------------------------------------------------------------------------
# Sub-Experiment 9D: Unified Lazarus v3 Full End-to-End 4-Phase Multi-Shift
# ---------------------------------------------------------------------------


def run_exp9d(
    arena: DeepTwoHopRuleArena,
    ood_rules: Sequence[RuleSpec],
    v2_k1: SmallContinualReasoningEngine,
    v3_model: LazarusV3Engine,
) -> Dict[str, object]:
    print("[Exp 9D] Evaluating Unified End-to-End 4-Phase Arena (A -> B -> A -> A')...", flush=True)
    # 4 episodes, each a 4-phase stream: Phase 1 (A), Phase 2 (B), Phase 3 (Return A), Phase 4 (Hybrid A')
    # Every round offers a pool of 20 unlabelled candidate boards (2 chosen per round).
    # InContext & Lazarus v2 take passive random boards; Lazarus v3 uses ALL 3 inventions together!
    episodes = [
        (ood_rules[0], ood_rules[1]),
        (ood_rules[3], ood_rules[4]),
        (ood_rules[6], ood_rules[7]),
        (ood_rules[9], ood_rules[10]),
    ]
    rounds_per_phase = 16
    pool_per_round = 20
    bpr = 2

    systems = ["in_context_rag_frozen", "lazarus_v2_full", "lazarus_v3_full"]
    results: Dict[str, object] = {}

    for sys_name in systems:
        ep_overall_auc: List[float] = []
        ep_overall_final: List[float] = []
        p1_aucs: List[float] = []
        p3_r1_accs: List[float] = []
        p3_aucs: List[float] = []
        p4_r4_accs: List[float] = []
        p4_aucs: List[float] = []
        steps_all: List[float] = []
        val_scores: List[float] = []
        val_labels: List[int] = []
        lat_ms: List[float] = []
        skills_saved: List[int] = []

        for e_idx, (rA, rB) in enumerate(episodes):
            rng = random.Random(5000 + e_idx)
            rA_hyb = arena.mutate_rule_hybrid(rA, suffix=f"e2e{e_idx}")
            phase_rules = [rA, rB, rA, rA_hyb]

            # Pre-generate strictly identical candidate pools & held-out query boards for every system
            phase_data = []
            for pr in phase_rules:
                q_states = arena.sample_states(48, rng=rng)
                qx = torch.tensor(q_states, dtype=torch.long)
                qy = torch.tensor([pr.evaluate(s, arena.n_actions) for s in q_states], dtype=torch.long)
                p_states = arena.sample_states(rounds_per_phase * pool_per_round, rng=rng, exclude=set(q_states))
                phase_data.append((pr, p_states, qx, qy))

            m2 = copy.deepcopy(v2_k1) if sys_name != "lazarus_v3_full" else None
            m3 = copy.deepcopy(v3_model) if sys_name == "lazarus_v3_full" else None
            ic = InContextFrozenBaseline(v2_k1) if sys_name == "in_context_rag_frozen" else None

            if m2 is not None:
                m2.reset_online_state()
            if m3 is not None:
                m3.reset_online_state(clear_skill_bank=True)
                m3.cfg.enable_adaptive_halting = True
                m3.cfg.enable_skill_bank = True

            phase_curves: List[List[float]] = []
            for p_idx, (pr, p_states, qx, qy) in enumerate(phase_data):
                curve: List[float] = []
                for r in range(rounds_per_phase):
                    cand_states = p_states[r * pool_per_round : (r + 1) * pool_per_round]
                    cand_x = torch.tensor(cand_states, dtype=torch.long)
                    cand_y = torch.tensor([pr.evaluate(s, arena.n_actions) for s in cand_states], dtype=torch.long)

                    t0 = time.perf_counter()
                    if sys_name == "lazarus_v3_full":
                        assert m3 is not None
                        chosen = m3.select_most_informative_boards(
                            cand_x, n_select=bpr, strategy="epistemic_mechanistic"
                        )
                        bx, by = cand_x[chosen], cand_y[chosen]
                        m3.online_interact_and_learn(
                            bx,
                            by,
                            n_grad_steps=4,
                            max_regime_window=24,
                            use_surprise_gate=True,
                            use_skill_bank=True,
                        )
                    elif sys_name == "lazarus_v2_full":
                        assert m2 is not None
                        bx, by = cand_x[:bpr], cand_y[:bpr]
                        m2.online_interact_and_learn(
                            bx,
                            by,
                            n_grad_steps=4,
                            max_regime_window=24,
                            use_surprise_gate=True,
                        )
                    else:
                        assert ic is not None
                        bx, by = cand_x[:bpr], cand_y[:bpr]
                        ic.observe(bx, by, max_window=24)
                    lat_ms.append((time.perf_counter() - t0) * 1000.0)

                    with torch.no_grad():
                        if sys_name == "in_context_rag_frozen":
                            assert ic is not None
                            preds = ic.predict(qx)
                            acc = float((preds == qy).float().mean().item())
                            steps_all.append(1.0)
                        elif sys_name == "lazarus_v2_full":
                            assert m2 is not None
                            lg, _, vp = m2.forward_with_fast_override(qx)
                            cor = (lg.argmax(dim=-1) == qy).long()
                            acc = float(cor.float().mean().item())
                            steps_all.append(float(m2.cfg.recurrent_steps))
                            if r in {1, 5, 11, 15}:
                                val_scores.extend(float(v) for v in vp.tolist())
                                val_labels.extend(int(c) for c in cor.tolist())
                        else:
                            assert m3 is not None
                            lg, vp, ex = m3.forward_v3(qx, use_adaptive_halting=True)
                            cor = (lg.argmax(dim=-1) == qy).long()
                            acc = float(cor.float().mean().item())
                            steps_all.append(float(ex["avg_steps"]))  # type: ignore[arg-type]
                            if r in {1, 5, 11, 15}:
                                val_scores.extend(float(v) for v in vp.tolist())
                                val_labels.extend(int(c) for c in cor.tolist())
                    curve.append(acc)
                phase_curves.append(curve)

            all_pts = [x for c in phase_curves for x in c]
            ep_overall_auc.append(sum(all_pts) / len(all_pts))
            ep_overall_final.append(sum(c[-1] for c in phase_curves) / len(phase_curves))
            p1_aucs.append(sum(phase_curves[0]) / len(phase_curves[0]))
            p3_r1_accs.append(phase_curves[2][0])
            p3_aucs.append(sum(phase_curves[2]) / len(phase_curves[2]))
            p4_r4_accs.append(phase_curves[3][3])
            p4_aucs.append(sum(phase_curves[3]) / len(phase_curves[3]))
            if m3 is not None:
                skills_saved.append(len(m3.skill_bank))

        results[sys_name] = {
            "overall_auc": round(sum(ep_overall_auc) / len(ep_overall_auc), 4),
            "overall_final_acc": round(sum(ep_overall_final) / len(ep_overall_final), 4),
            "phase1_discovery_auc": round(sum(p1_aucs) / len(p1_aucs), 4),
            "phase3_return_round1_acc": round(sum(p3_r1_accs) / len(p3_r1_accs), 4),
            "phase3_return_auc": round(sum(p3_aucs) / len(p3_aucs), 4),
            "phase4_hybrid_round4_acc": round(sum(p4_r4_accs) / len(p4_r4_accs), 4),
            "phase4_hybrid_auc": round(sum(p4_aucs) / len(p4_aucs), 4),
            "ood_value_auroc": round(_auroc(val_scores, val_labels), 4) if val_scores else None,
            "ood_value_ece": round(_ece(val_scores, val_labels), 4) if val_scores else None,
            "mean_thought_steps": round(sum(steps_all) / len(steps_all), 3),
            "mean_round_latency_ms": round(sum(lat_ms) / len(lat_ms), 2),
            "mean_skills_in_bank": round(sum(skills_saved) / len(skills_saved), 2) if skills_saved else 0.0,
        }

    return results


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> None:
    t_total = time.perf_counter()
    print("=" * 72, flush=True)
    print("Experiment #009 — Project Lazarus v3: 3 Novel Continual Mechanisms", flush=True)
    print("=" * 72, flush=True)

    arena_1hop = DeepTwoHopRuleArena(n_symbols=8, n_actions=4, seed=42)
    train_1hop = arena_1hop.generate_train_rules(n_rules=150)
    ood_1hop = arena_1hop.generate_ood_rules(train_1hop, n_rules=12)

    arena_2hop = DeepTwoHopRuleArena(n_symbols=8, n_actions=4, seed=142)
    train_2hop = arena_2hop.generate_deep_train_rules(n_rules=160)
    ood_2hop = arena_2hop.generate_deep_ood_rules(train_2hop, n_rules=12)

    # 1. Train 1-Hop models (matched 150 outer steps)
    print("[Train 1-Hop] Meta-training v2 K=1, v2 K=4 (unbounded), and v3 K=4 (spectral)...", flush=True)
    v2_1h_k1, m_v2k1, t_v2k1 = _meta_train_v2(arena_1hop, train_1hop, recurrent_steps=1, outer_steps=150, seed=42)
    print(f"  v2 K=1 done in {t_v2k1}s | post_ttt_acc={m_v2k1['post_ttt_acc']}", flush=True)

    v2_1h_k4, m_v2k4, t_v2k4 = _meta_train_v2(arena_1hop, train_1hop, recurrent_steps=4, outer_steps=150, seed=42)
    print(f"  v2 K=4 (unbounded) done in {t_v2k4}s | post_ttt_acc={m_v2k4['post_ttt_acc']}", flush=True)

    v3_1h_k4, m_v3k4, t_v3k4 = _meta_train_v3(arena_1hop, train_1hop, max_steps=4, outer_steps=150, seed=42)
    print(
        f"  v3 K=4 (spectral) done in {t_v3k4}s | post_ttt_acc={m_v3k4['post_ttt_acc']} | gammas={v3_1h_k4.core.step_gammas()}",
        flush=True,
    )

    # 2. Run Exp 9A, 9B, 9C (1-Hop), and 9D
    res_9a = run_exp9a(arena_1hop, ood_1hop, v2_1h_k1, v3_1h_k4)
    print("  [9A Summary]", json.dumps(res_9a["ood_calibration"], indent=2), flush=True)
    print(
        "  [9A Active]",
        {k: {m: v[m] for m in ("acc_round_4", "acc_round_8", "learning_auc", "mean_rounds_to_60pct")} for k, v in res_9a["active_epistemic_probing"].items()},  # type: ignore[union-attr]
        flush=True,
    )

    res_9b = run_exp9b(arena_1hop, ood_1hop, v3_1h_k4)
    print(
        "  [9B Summary]",
        {
            s: {k: d[k] for k in ("delta_round_1_pts", "delta_auc_pts", "retrieval_modes")}
            for s, d in res_9b["scenarios"].items()  # type: ignore[union-attr]
        },
        flush=True,
    )

    print("[Exp 9C-1Hop] Evaluating Depth-Conditioning Paradox on 1-Hop OOD rules...", flush=True)
    res_9c_1hop = _eval_depth_suite(
        arena_1hop, ood_1hop, v2_1h_k1, v2_1h_k4, v3_1h_k4, n_rounds=20, seed_offset=3000
    )
    print("  [9C-1Hop]", json.dumps(res_9c_1hop["models"], indent=2), flush=True)

    # 3. Train & Evaluate Deep 2-Hop Compositional Pointer-Routing OOD Suite!
    print("[Train 2-Hop] Meta-training v2 K=1, v2 K=4 (unbounded), and v3 K=4 (spectral) on Deep 2-Hop Arena...", flush=True)
    v2_2h_k1, m2_k1, t2_k1 = _meta_train_v2(arena_2hop, train_2hop, recurrent_steps=1, outer_steps=160, seed=142)
    print(f"  2-Hop v2 K=1 done in {t2_k1}s | post_ttt_acc={m2_k1['post_ttt_acc']}", flush=True)

    v2_2h_k4, m2_k4, t2_k4 = _meta_train_v2(arena_2hop, train_2hop, recurrent_steps=4, outer_steps=160, seed=142)
    print(f"  2-Hop v2 K=4 (unbounded) done in {t2_k4}s | post_ttt_acc={m2_k4['post_ttt_acc']}", flush=True)

    v3_2h_k4, m2_v3, t2_v3 = _meta_train_v3(arena_2hop, train_2hop, max_steps=4, outer_steps=160, seed=142)
    print(
        f"  2-Hop v3 K=4 (spectral) done in {t2_v3}s | post_ttt_acc={m2_v3['post_ttt_acc']} | gammas={v3_2h_k4.core.step_gammas()}",
        flush=True,
    )

    print("[Exp 9C-2Hop] Evaluating Depth-Conditioning Paradox on Deep 2-Hop OOD rules...", flush=True)
    res_9c_2hop = _eval_depth_suite(
        arena_2hop, ood_2hop, v2_2h_k1, v2_2h_k4, v3_2h_k4, n_rounds=24, seed_offset=4000
    )
    print("  [9C-2Hop]", json.dumps(res_9c_2hop["models"], indent=2), flush=True)

    # 4. Run Exp 9D Unified End-to-End 4-Phase Multi-Shift Benchmark
    res_9d = run_exp9d(arena_1hop, ood_1hop, v2_1h_k1, v3_1h_k4)
    print("  [9D Summary]", json.dumps(res_9d, indent=2), flush=True)

    total_sec = round(time.perf_counter() - t_total, 2)
    payload = {
        "experiment": "009_lazarus_v3_novel_continual_mechanisms",
        "device": "cpu (OMP_NUM_THREADS=1)",
        "total_runtime_sec": total_sec,
        "model_footprint": {
            "v2_k1_params": v2_1h_k1.count_parameters(),
            "v3_k4_params": v3_1h_k4.count_parameters(),
            "v3_fp32_mb": round(v3_1h_k4.count_parameters()["total_params"] * 4 / (1024 * 1024), 4),
            "skill_entry_kb": round(v3_1h_k4.count_parameters()["fast_skill_bytes"] / 1024.0, 2),
        },
        "meta_training_1hop": {
            "v2_k1": {"metrics": m_v2k1, "time_sec": t_v2k1},
            "v2_k4_unbounded": {"metrics": m_v2k4, "time_sec": t_v2k4},
            "v3_k4_spectral": {"metrics": m_v3k4, "time_sec": t_v3k4},
        },
        "meta_training_2hop": {
            "v2_k1": {"metrics": m2_k1, "time_sec": t2_k1},
            "v2_k4_unbounded": {"metrics": m2_k4, "time_sec": t2_k4},
            "v3_k4_spectral": {"metrics": m2_v3, "time_sec": t2_v3},
        },
        "exp9a_mechanistic_probe_and_active_probing": res_9a,
        "exp9b_fast_weight_skill_bank": res_9b,
        "exp9c_depth_conditioning_1hop": res_9c_1hop,
        "exp9c_depth_conditioning_2hop": res_9c_2hop,
        "exp9d_unified_end_to_end_arena": res_9d,
    }

    out_path = Path(__file__).parent / "results_exp009_lazarus_v3_inventions.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Experiment #009 results to {out_path} in {total_sec}s!", flush=True)


if __name__ == "__main__":
    main()
