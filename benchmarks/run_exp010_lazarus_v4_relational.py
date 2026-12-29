"""Experiment #010 (Lazarus v4): Relational Slot-Attention Core & v3.2 Calibration Fixes.

Tests the 3 concrete hypotheses left open at the end of Experiment #009:

  10A. Breaking the Deep 2-Hop OOD Relational Ceiling (~42.4% in Exp #009C):
       Compares flat-vector `v3_MLP_K4_Spectral` (~65.4K params) against
       Lazarus v4 `RelationalSlotReasoningEngine` (~47K params — 28% SMALLER!)
       at K=1 vs K=4 vs Adaptive Halting on 12 strictly held-out 2-hop
       pointer-routing OOD rules (`DeepTwoHopRuleArena`).
  10B. 1-Hop OOD Cross-Check:
       Verifies `v4_RelationalSlot_K4` (~47K params) matches or outperforms
       `v3_MLP_K4` (~65.4K params) on standard 1-hop unseen OOD rules.
  10C. Closing Exp #009 Open Calibration Nuances:
       - 10C.1: `min_zero_anchor_gain = 0.08` vs `0.35` on `FastWeightSkillBank`
         across `return_A`, `hybrid_A_prime`, and `alien_D`.
       - 10C.2: Unified 4-Phase Active Arena (`A -> B -> A -> A'`) comparing
         `calibrate_probe_online = False` vs `True` on `Lazarus v4 Full`.

Saves raw JSON results to `benchmarks/results_exp010_lazarus_v4_relational.json`.
"""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

from lazarus_cl.continual_reasoning_engine import RuleSpec
from lazarus_cl.lazarus_v3_engine import (
    DeepTwoHopRuleArena,
    LazarusV3Config,
    LazarusV3Engine,
)
from lazarus_cl.lazarus_v4_relational import (
    LazarusV4Config,
    RelationalSlotReasoningEngine,
)

torch.set_num_threads(1)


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


def _train_v3(
    arena: DeepTwoHopRuleArena,
    train_rules: Sequence[RuleSpec],
    outer_steps: int = 140,
    seed: int = 142,
) -> Tuple[LazarusV3Engine, Dict[str, float], float]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    cfg = LazarusV3Config(
        d_model=64,
        ffn_mult=2,
        max_recurrent_steps=4,
        recurrent_steps=4,
        in_place_ttt_lr=0.26,
        fast_norm_cap=6.5,
        head_norm_cap=4.5,
    )
    model = LazarusV3Engine(cfg)
    slow_params = [p for n, p in model.named_parameters() if "fast_delta" not in n and "fast_bias" not in n]
    opt = torch.optim.AdamW(slow_params, lr=4e-3, weight_decay=1e-4)
    t0 = time.perf_counter()
    last: Dict[str, float] = {}
    for _ in range(outer_steps):
        batch = [arena.make_dataset(r, n_support=20, n_query=24, rng=rng) for r in rng.sample(list(train_rules), 4)]
        last = model.bilevel_meta_train_step(batch, opt, inner_steps=4, inner_lr=0.32, second_order=False)
    return model, last, round(time.perf_counter() - t0, 2)


def _train_v4(
    arena: DeepTwoHopRuleArena,
    train_rules: Sequence[RuleSpec],
    max_steps: int = 4,
    outer_steps: int = 140,
    seed: int = 142,
) -> Tuple[RelationalSlotReasoningEngine, Dict[str, float], float]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    cfg = LazarusV4Config(
        d_model=48,
        n_heads=4,
        ffn_mult=2,
        max_recurrent_steps=max_steps,
        recurrent_steps=max_steps,
        in_place_ttt_lr=0.30,
        fast_norm_cap=6.5,
        head_norm_cap=4.5,
        skill_bank_min_gain=0.35,
    )
    model = RelationalSlotReasoningEngine(cfg)
    slow_params = [p for n, p in model.named_parameters() if "fast_delta" not in n and "fast_bias" not in n]
    opt = torch.optim.AdamW(slow_params, lr=4e-3, weight_decay=1e-4)
    t0 = time.perf_counter()
    last: Dict[str, float] = {}
    for _ in range(outer_steps):
        batch = [arena.make_dataset(r, n_support=20, n_query=24, rng=rng) for r in rng.sample(list(train_rules), 4)]
        last = model.bilevel_meta_train_step(batch, opt, inner_steps=4, inner_lr=0.34, second_order=False)
    return model, last, round(time.perf_counter() - t0, 2)


def _eval_ood_suite(
    arena: DeepTwoHopRuleArena,
    ood_rules: Sequence[RuleSpec],
    models_spec: Sequence[Tuple[str, object, bool]],
    n_rounds: int = 24,
    seed_offset: int = 4000,
) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for label, template, use_halt in models_spec:
        final_accs: List[float] = []
        aucs: List[float] = []
        steps_list: List[float] = []
        round_ms_list: List[float] = []

        for idx, rule in enumerate(ood_rules):
            rng = random.Random(seed_offset + idx)
            sx, sy, qx, qy = arena.make_dataset(rule, n_support=n_rounds * 2, n_query=48, rng=rng)
            m = copy.deepcopy(template)
            m.reset_online_state(clear_skill_bank=True)  # type: ignore[attr-defined]
            m.cfg.enable_adaptive_halting = use_halt  # type: ignore[attr-defined]

            curve: List[float] = []
            for r in range(n_rounds):
                bx = sx[r * 2 : (r + 1) * 2]
                by = sy[r * 2 : (r + 1) * 2]
                t_r = time.perf_counter()
                m.online_interact_and_learn(  # type: ignore[attr-defined]
                    bx,
                    by,
                    n_grad_steps=4,
                    max_regime_window=24,
                    use_surprise_gate=False,
                    use_skill_bank=False,
                    calibrate_probe_online=False,
                )
                round_ms_list.append((time.perf_counter() - t_r) * 1000.0)

                with torch.no_grad():
                    lg, _, ex = m.forward_v3(qx, use_adaptive_halting=use_halt, compute_probe=False)  # type: ignore[attr-defined]
                    acc = float((lg.argmax(dim=-1) == qy).float().mean().item())
                    steps_list.append(float(ex["avg_steps"]))
                curve.append(acc)
            final_accs.append(curve[-1])
            aucs.append(sum(curve) / len(curve))

        out[label] = {
            "total_params": template.count_parameters()["total_params"],  # type: ignore[attr-defined]
            "fp32_mb": round(template.count_parameters()["total_params"] * 4 / (1024 * 1024), 4),  # type: ignore[attr-defined]
            "final_ood_acc": round(sum(final_accs) / len(final_accs), 4),
            "learning_auc": round(sum(aucs) / len(aucs), 4),
            "mean_thought_steps": round(sum(steps_list) / len(steps_list), 3),
            "online_round_ms": round(sum(round_ms_list) / len(round_ms_list), 2),
        }
    return out


def _eval_zero_anchor_calibration(
    arena: DeepTwoHopRuleArena,
    ood_rules: Sequence[RuleSpec],
    model_template: LazarusV3Engine,
    thresholds: Sequence[float] = (0.08, 0.35),
) -> Dict[str, object]:
    """Exp 10C.1: Apples-to-apples ablation of min_zero_anchor_gain (0.08 vs 0.35) on Exp #009B v3."""
    triplets = [ood_rules[0:3], ood_rules[3:6], ood_rules[6:9], ood_rules[9:12]]
    rounds_abc = 16
    rounds_p4 = 10
    bpr = 2

    # Compute flush_only baseline ONCE per triplet/scenario
    flush_curves: Dict[str, List[List[float]]] = {"return_A": [], "hybrid_A_prime": [], "alien_D": []}
    triplet_data = []
    for t_idx, (rA, rB, rC) in enumerate(triplets):
        rng = random.Random(6000 + t_idx)
        rA_mut = arena.mutate_rule_hybrid(rA, suffix=f"v4hyb{t_idx}")
        rD_alien = arena.make_alien_orthogonal_rule([rA, rB, rC], idx=t_idx)
        stream_abc = [
            arena.make_dataset(r, n_support=rounds_abc * bpr, n_query=48, rng=rng) for r in (rA, rB, rC)
        ]
        stream_p4 = {
            "return_A": arena.make_dataset(rA, n_support=rounds_p4 * bpr, n_query=48, rng=rng),
            "hybrid_A_prime": arena.make_dataset(rA_mut, n_support=rounds_p4 * bpr, n_query=48, rng=rng),
            "alien_D": arena.make_dataset(rD_alien, n_support=rounds_p4 * bpr, n_query=48, rng=rng),
        }
        triplet_data.append((stream_abc, stream_p4))

        base_fl = copy.deepcopy(model_template)
        base_fl.reset_online_state(clear_skill_bank=True)
        base_fl.cfg.enable_skill_bank = False
        for sx, sy, _, _ in stream_abc:
            for r in range(rounds_abc):
                base_fl.online_interact_and_learn(
                    sx[r * bpr : (r + 1) * bpr],
                    sy[r * bpr : (r + 1) * bpr],
                    n_grad_steps=4,
                    max_regime_window=24,
                    use_surprise_gate=True,
                    use_skill_bank=False,
                    calibrate_probe_online=False,
                )
        for scen_name, (sx4, sy4, qx4, qy4) in stream_p4.items():
            mb = copy.deepcopy(base_fl)
            c4: List[float] = []
            for r in range(rounds_p4):
                mb.online_interact_and_learn(
                    sx4[r * bpr : (r + 1) * bpr],
                    sy4[r * bpr : (r + 1) * bpr],
                    n_grad_steps=4,
                    max_regime_window=24,
                    use_surprise_gate=True,
                    use_skill_bank=False,
                    calibrate_probe_online=False,
                )
                with torch.no_grad():
                    lg, _, _ = mb.forward_v3(qx4, use_adaptive_halting=False, compute_probe=False)
                    c4.append(float((lg.argmax(dim=-1) == qy4).float().mean().item()))
            flush_curves[scen_name].append(c4)

    out: Dict[str, object] = {}
    for th in thresholds:
        key = f"min_gain_{th:.2f}"
        sb_curves: Dict[str, List[List[float]]] = {"return_A": [], "hybrid_A_prime": [], "alien_D": []}
        modes: Dict[str, List[str]] = {"return_A": [], "hybrid_A_prime": [], "alien_D": []}

        for stream_abc, stream_p4 in triplet_data:
            base_sb = copy.deepcopy(model_template)
            base_sb.reset_online_state(clear_skill_bank=True)
            base_sb.cfg.enable_skill_bank = True
            base_sb.skill_bank.min_zero_anchor_gain = th
            for sx, sy, _, _ in stream_abc:
                for r in range(rounds_abc):
                    base_sb.online_interact_and_learn(
                        sx[r * bpr : (r + 1) * bpr],
                        sy[r * bpr : (r + 1) * bpr],
                        n_grad_steps=4,
                        max_regime_window=24,
                        use_surprise_gate=True,
                        use_skill_bank=True,
                        calibrate_probe_online=False,
                    )
            for scen_name, (sx4, sy4, qx4, qy4) in stream_p4.items():
                mb = copy.deepcopy(base_sb)
                c4: List[float] = []
                scen_mode = "none"
                for r in range(rounds_p4):
                    info = mb.online_interact_and_learn(
                        sx4[r * bpr : (r + 1) * bpr],
                        sy4[r * bpr : (r + 1) * bpr],
                        n_grad_steps=4,
                        max_regime_window=24,
                        use_surprise_gate=True,
                        use_skill_bank=True,
                        calibrate_probe_online=False,
                    )
                    if str(info["skill_retrieval_mode"]) != "none":
                        if scen_mode in {"none", "clean_slate_zero_anchor"}:
                            scen_mode = str(info["skill_retrieval_mode"])
                    with torch.no_grad():
                        lg, _, _ = mb.forward_v3(qx4, use_adaptive_halting=False, compute_probe=False)
                        c4.append(float((lg.argmax(dim=-1) == qy4).float().mean().item()))
                sb_curves[scen_name].append(c4)
                modes[scen_name].append(scen_mode)

        th_out: Dict[str, object] = {}
        for scen_name in ("return_A", "hybrid_A_prime", "alien_D"):
            fl = [sum(c[r] for c in flush_curves[scen_name]) / len(flush_curves[scen_name]) for r in range(rounds_p4)]
            sb = [sum(c[r] for c in sb_curves[scen_name]) / len(sb_curves[scen_name]) for r in range(rounds_p4)]
            entry: Dict[str, object] = {
                "retrieval_modes": modes[scen_name],
                "flush_r1": round(fl[0], 4),
                "skill_r1": round(sb[0], 4),
                "delta_r1_pts": round((sb[0] - fl[0]) * 100.0, 2),
                "flush_auc": round(sum(fl) / len(fl), 4),
                "skill_auc": round(sum(sb) / len(sb), 4),
                "delta_auc_pts": round((sum(sb) / len(sb) - sum(fl) / len(fl)) * 100.0, 2),
            }
            if scen_name == "alien_D":
                esc = sum(1 for x in modes[scen_name] if x in {"clean_slate_zero_anchor", "none"})
                entry["zero_anchor_escape_rate"] = round(esc / len(modes[scen_name]), 4)
            th_out[scen_name] = entry
        out[key] = th_out
    return out


def _eval_unified_active_calibration(
    arena: DeepTwoHopRuleArena,
    ood_rules: Sequence[RuleSpec],
    model_template: LazarusV3Engine,
) -> Dict[str, object]:
    """Exp 10C.2: Apples-to-apples ablation of Exp #009D with calibrate_probe_online False vs True."""
    episodes = [
        (ood_rules[0], ood_rules[1]),
        (ood_rules[3], ood_rules[4]),
        (ood_rules[6], ood_rules[7]),
        (ood_rules[9], ood_rules[10]),
    ]
    rounds_per_phase = 14
    pool_per_round = 20
    bpr = 2
    out: Dict[str, object] = {}

    for cal_flag in (False, True):
        key = "unified_active_online_cal_on" if cal_flag else "unified_active_online_cal_off"
        ep_aucs: List[float] = []
        p3_aucs: List[float] = []
        steps_all: List[float] = []
        v_scores: List[float] = []
        v_labels: List[int] = []

        for e_idx, (rA, rB) in enumerate(episodes):
            rng = random.Random(7000 + e_idx)
            rA_hyb = arena.mutate_rule_hybrid(rA, suffix=f"u4{e_idx}")
            phase_rules = [rA, rB, rA, rA_hyb]

            m = copy.deepcopy(model_template)
            m.reset_online_state(clear_skill_bank=True)
            m.cfg.enable_adaptive_halting = True
            m.cfg.enable_skill_bank = True
            m.skill_bank.min_zero_anchor_gain = 0.35

            phase_curves: List[List[float]] = []
            for pr in phase_rules:
                q_states = arena.sample_states(48, rng=rng)
                qx = torch.tensor(q_states, dtype=torch.long)
                qy = torch.tensor([pr.evaluate(s, arena.n_actions) for s in q_states], dtype=torch.long)
                p_states = arena.sample_states(rounds_per_phase * pool_per_round, rng=rng, exclude=set(q_states))
                curve: List[float] = []
                for r in range(rounds_per_phase):
                    cand_states = p_states[r * pool_per_round : (r + 1) * pool_per_round]
                    cand_x = torch.tensor(cand_states, dtype=torch.long)
                    cand_y = torch.tensor([pr.evaluate(s, arena.n_actions) for s in cand_states], dtype=torch.long)
                    chosen = m.select_most_informative_boards(cand_x, n_select=bpr, strategy="epistemic_mechanistic")
                    m.online_interact_and_learn(
                        cand_x[chosen],
                        cand_y[chosen],
                        n_grad_steps=4,
                        max_regime_window=24,
                        use_surprise_gate=True,
                        use_skill_bank=True,
                        calibrate_probe_online=cal_flag,
                    )
                    with torch.no_grad():
                        lg, vp, ex = m.forward_v3(qx, use_adaptive_halting=True, compute_probe=True)
                        cor = (lg.argmax(dim=-1) == qy).long()
                        curve.append(float(cor.float().mean().item()))
                        steps_all.append(float(ex["avg_steps"]))
                        if r in {1, 5, 9, 13}:
                            v_scores.extend(float(v) for v in vp.tolist())
                            v_labels.extend(int(c) for c in cor.tolist())
                phase_curves.append(curve)

            all_pts = [x for c in phase_curves for x in c]
            ep_aucs.append(sum(all_pts) / len(all_pts))
            p3_aucs.append(sum(phase_curves[2]) / len(phase_curves[2]))

        out[key] = {
            "overall_auc": round(sum(ep_aucs) / len(ep_aucs), 4),
            "phase3_return_auc": round(sum(p3_aucs) / len(p3_aucs), 4),
            "ood_value_auroc": round(_auroc(v_scores, v_labels), 4),
            "ood_value_ece": round(_ece(v_scores, v_labels), 4),
            "mean_thought_steps": round(sum(steps_all) / len(steps_all), 3),
        }
    return out


def main() -> None:
    t_total = time.perf_counter()
    print("=" * 72, flush=True)
    print("Experiment #010 — Project Lazarus v4: Relational Slot Attention Core", flush=True)
    print("=" * 72, flush=True)

    arena_2hop = DeepTwoHopRuleArena(n_symbols=8, n_actions=4, seed=142)
    train_2hop = arena_2hop.generate_deep_train_rules(n_rules=160)
    ood_2hop = arena_2hop.generate_deep_ood_rules(train_2hop, n_rules=12)

    arena_1hop = DeepTwoHopRuleArena(n_symbols=8, n_actions=4, seed=42)
    train_1hop = arena_1hop.generate_train_rules(n_rules=150)
    ood_1hop = arena_1hop.generate_ood_rules(train_1hop, n_rules=12)

    # 1. Deep 2-Hop Meta-Training: v3 MLP K=4 vs v4 Relational K=1 vs v4 Relational K=4
    print("[Exp 10A Train] Meta-training v3 MLP K=4, v4 Relational K=1, v4 Relational K=4 on Deep 2-Hop...", flush=True)
    v3_2h_k4, m_v3_2h, t_v3_2h = _train_v3(arena_2hop, train_2hop, outer_steps=110, seed=142)
    print(f"  v3 MLP K=4 ({v3_2h_k4.count_parameters()['total_params']} params) done in {t_v3_2h}s | post_ttt={m_v3_2h['post_ttt_acc']}", flush=True)

    v4_2h_k1, m_v4_2h_k1, t_v4_2h_k1 = _train_v4(arena_2hop, train_2hop, max_steps=1, outer_steps=110, seed=142)
    print(f"  v4 Relational K=1 ({v4_2h_k1.count_parameters()['total_params']} params) done in {t_v4_2h_k1}s | post_ttt={m_v4_2h_k1['post_ttt_acc']}", flush=True)

    v4_2h_k4, m_v4_2h_k4, t_v4_2h_k4 = _train_v4(arena_2hop, train_2hop, max_steps=4, outer_steps=110, seed=142)
    print(
        f"  v4 Relational K=4 ({v4_2h_k4.count_parameters()['total_params']} params) done in {t_v4_2h_k4}s | post_ttt={m_v4_2h_k4['post_ttt_acc']} | gammas={v4_2h_k4.core.step_gammas()}",
        flush=True,
    )

    print("[Exp 10A Eval] Evaluating on 12 strictly held-out Deep 2-Hop OOD rules...", flush=True)
    res_10a = _eval_ood_suite(
        arena_2hop,
        ood_2hop,
        [
            ("v3_MLP_K4_spectral", v3_2h_k4, False),
            ("v4_RelationalSlot_K1", v4_2h_k1, False),
            ("v4_RelationalSlot_K4_spectral", v4_2h_k4, False),
            ("v4_RelationalSlot_AdaptiveHalting", v4_2h_k4, True),
        ],
        n_rounds=18,
        seed_offset=4000,
    )
    print("  [10A Results]", json.dumps(res_10a, indent=2), flush=True)

    # 2. 1-Hop Cross-Check + Exp 10C Calibration Tests
    print("[Exp 10B Train] Meta-training v3 MLP K=4 & v4 Relational K=4 on 1-Hop...", flush=True)
    v3_1h_k4, m_v3_1h, t_v3_1h = _train_v3(arena_1hop, train_1hop, outer_steps=110, seed=42)
    print(f"  1-Hop v3 MLP K=4 done in {t_v3_1h}s | post_ttt={m_v3_1h['post_ttt_acc']}", flush=True)

    v4_1h_k4, m_v4_1h, t_v4_1h = _train_v4(arena_1hop, train_1hop, max_steps=4, outer_steps=110, seed=42)
    print(
        f"  1-Hop v4 Relational K=4 done in {t_v4_1h}s | post_ttt={m_v4_1h['post_ttt_acc']} | gammas={v4_1h_k4.core.step_gammas()}",
        flush=True,
    )

    res_10b = _eval_ood_suite(
        arena_1hop,
        ood_1hop,
        [
            ("v3_MLP_K4_spectral", v3_1h_k4, False),
            ("v4_RelationalSlot_K4_spectral", v4_1h_k4, False),
            ("v4_RelationalSlot_AdaptiveHalting", v4_1h_k4, True),
        ],
        n_rounds=16,
        seed_offset=3000,
    )
    print("  [10B Results]", json.dumps(res_10b, indent=2), flush=True)

    print("[Exp 10C.1] Evaluating Zero-Anchor threshold calibration (0.08 vs 0.35 on Exp #009B model)...", flush=True)
    res_10c1 = _eval_zero_anchor_calibration(arena_1hop, ood_1hop, v3_1h_k4, thresholds=(0.08, 0.35))
    print("  [10C.1 Results]", json.dumps(res_10c1, indent=2), flush=True)

    print("[Exp 10C.2] Evaluating Unified Active Arena online probe calibration (False vs True)...", flush=True)
    res_10c2 = _eval_unified_active_calibration(arena_1hop, ood_1hop, v3_1h_k4)
    print("  [10C.2 Results]", json.dumps(res_10c2, indent=2), flush=True)

    total_sec = round(time.perf_counter() - t_total, 2)
    payload = {
        "experiment": "010_lazarus_v4_relational_slot_attention",
        "device": "cpu (OMP_NUM_THREADS=1)",
        "total_runtime_sec": total_sec,
        "footprint": {
            "v3_mlp_params": v3_2h_k4.count_parameters(),
            "v4_relational_params": v4_2h_k4.count_parameters(),
            "v4_fp32_mb": round(v4_2h_k4.count_parameters()["total_params"] * 4 / (1024 * 1024), 4),
            "v4_skill_kb": round(v4_2h_k4.count_parameters()["fast_skill_bytes"] / 1024.0, 2),
        },
        "learned_step_gammas": {
            "v4_1hop": v4_1h_k4.core.step_gammas(),
            "v4_2hop": v4_2h_k4.core.step_gammas(),
        },
        "exp10a_deep_2hop_ood": res_10a,
        "exp10b_standard_1hop_ood": res_10b,
        "exp10c1_zero_anchor_calibration": res_10c1,
        "exp10c2_unified_active_online_probe_cal": res_10c2,
    }
    out_path = Path(__file__).parent / "results_exp010_lazarus_v4_relational.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Experiment #010 results to {out_path} in {total_sec}s!", flush=True)


if __name__ == "__main__":
    main()
