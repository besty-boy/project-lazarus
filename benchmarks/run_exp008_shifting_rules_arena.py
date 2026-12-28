"""Experiment #008 (Lazarus v2): Small Continual Reasoning Engine on Shifting-Rules OOD Arena.

Directly tests the scientific hypotheses from:
  - `notes/SSI_SMALL_REASONING_ENGINE_ANALYSIS.md`
  - `notes/RESEARCH_QUESTIONS.md` (Q13 & Q14)

Five rigorous sub-experiments (reproducible on CPU in ~30-60s):
  8A. Shifting-Rules OOD Arena (3-phase unannounced mid-game rule shifts across 12 held-out OOD rules):
      Compares Static Frozen vs In-Context RAG Frozen (Trap #1) vs Std Pretrain + Naive TTT
      vs Meta-TTT (K=1, no gate) vs Lazarus v2 Full (Recurrent Depth K=4 + Bi-Level TTT-E2E +
      In-Place Fast Weights + Surprise-Gated Neuromodulation + Internal Value Critic).
      Also logs exact ms/round compute cost (Trap #2).
  8B. Recurrent Latent Depth Ablation (K=1 vs K=2 vs K=4 at IDENTICAL parameter count).
  8C. Internal Value Function Critic V_phi(z) calibration (AUROC & ECE before seeing feedback).
  8D. Poisoning / Wrong-Rule Safety & RW-TTT Atomic Rollback (Trap #3).
  8E. 60-Shift Long-Horizon Plasticity Stress Test (Naive Full-Weight SGD vs Continual Backprop +
      Shrink-and-Perturb vs Fast/Slow Split + Hygiene — Nature 2024 / arXiv:2606.24752).

Saves raw JSON results to `benchmarks/results_exp008_shifting_rules_arena.json`.
"""

from __future__ import annotations

import copy
import json
import math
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
    ShiftingRulesArena,
    SmallContinualReasoningEngine,
)


def _compute_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Compute exact Mann-Whitney AUROC without external dependencies."""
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


def _compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 8) -> float:
    """Expected Calibration Error across confidence bins."""
    n = len(probs)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [
            i for i, p in enumerate(probs)
            if (p >= lo and (p < hi or (b == n_bins - 1 and p <= hi)))
        ]
        if not idxs:
            continue
        avg_p = sum(probs[i] for i in idxs) / len(idxs)
        avg_y = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_p - avg_y)
    return ece


def _standard_pretrain(
    arena: ShiftingRulesArena,
    train_rules: Sequence[RuleSpec],
    cfg: ReasoningEngineConfig,
    steps: int = 220,
    seed: int = 42,
) -> Tuple[SmallContinualReasoningEngine, float]:
    """Standard multi-task pretraining (optimizes loss BEFORE adaptation, not after TTT)."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = SmallContinualReasoningEngine(cfg)
    # Standard pretraining trains slow weights directly on mixed multi-rule boards
    slow_params = [p for n, p in model.named_parameters() if "fast_" not in n]
    opt = torch.optim.AdamW(slow_params, lr=4e-3, weight_decay=1e-4)

    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        # Sample a mini-batch across 4 random training rules
        xs, ys = [], []
        for rule in rng.sample(list(train_rules), k=4):
            sx, sy, _, _ = arena.make_dataset(rule, n_support=16, n_query=1, rng=rng)
            xs.append(sx)
            ys.append(sy)
        bx = torch.cat(xs, dim=0)
        by = torch.cat(ys, dim=0)
        logits, _, val_prob = model.forward_with_fast_override(bx)
        ce = F.cross_entropy(logits, by)
        correct = (logits.detach().argmax(dim=-1) == by).float()
        v_loss = F.binary_cross_entropy(val_prob.clamp(1e-5, 1.0 - 1e-5), correct)
        (ce + 0.35 * v_loss).backward()
        torch.nn.utils.clip_grad_norm_(slow_params, 1.5)
        opt.step()

    return model, round(time.perf_counter() - t0, 2)


def _bilevel_meta_train(
    arena: ShiftingRulesArena,
    train_rules: Sequence[RuleSpec],
    cfg: ReasoningEngineConfig,
    outer_steps: int = 180,
    tasks_per_step: int = 4,
    inner_steps: int = 4,
    inner_lr: float = 0.28,
    second_order: bool = True,
    seed: int = 42,
) -> Tuple[SmallContinualReasoningEngine, Dict[str, float], float]:
    """True Bi-Level TTT-E2E Meta-Training (optimizes slow weights for post-TTT OOD accuracy)."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = SmallContinualReasoningEngine(cfg)
    slow_params = [p for n, p in model.named_parameters() if "fast_" not in n]
    outer_opt = torch.optim.AdamW(slow_params, lr=4e-3, weight_decay=1e-4)

    t0 = time.perf_counter()
    last_metrics: Dict[str, float] = {}
    for _ in range(outer_steps):
        batch = []
        for rule in rng.sample(list(train_rules), k=tasks_per_step):
            batch.append(arena.make_dataset(rule, n_support=20, n_query=24, rng=rng))
        last_metrics = model.bilevel_meta_train_step(
            batch,
            outer_optimizer=outer_opt,
            inner_steps=inner_steps,
            inner_lr=inner_lr,
            second_order=second_order,
        )
    return model, last_metrics, round(time.perf_counter() - t0, 2)


def _evaluate_shifting_game(
    mode: str,
    model_template: SmallContinualReasoningEngine,
    arena: ShiftingRulesArena,
    rule_triplet: Sequence[RuleSpec],
    rounds_per_phase: int = 24,
    boards_per_round: int = 2,
    n_eval_boards: int = 48,
    seed: int = 100,
) -> Dict[str, object]:
    """Run a 3-phase shifting-rules game (unannounced shifts at rounds 24 and 48).

    At every round r:
      - Model observes `boards_per_round` new unseen game states and learns online (if enabled).
      - We immediately evaluate the model on `n_eval_boards` STRICTLY UNSEEN held-out boards
        of the currently active rule (measuring genuine OOD rule generalization, NOT memorization!).
    """
    rng = random.Random(seed)
    phase_streams: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for rule in rule_triplet:
        sx, sy, qx, qy = arena.make_dataset(
            rule,
            n_support=rounds_per_phase * boards_per_round,
            n_query=n_eval_boards,
            rng=rng,
        )
        phase_streams.append((sx, sy, qx, qy))

    model = copy.deepcopy(model_template)
    model.reset_online_state()
    ic_baseline = InContextFrozenBaseline(model_template) if mode == "in_context_frozen" else None

    phase_curves: List[List[float]] = []
    shift_detected_within_3: List[bool] = []
    shift_surprise_ratios: List[float] = []
    round_latencies_ms: List[float] = []
    val_preds_all: List[float] = []
    val_labels_all: List[int] = []

    prev_phase_tail_surprise = 1.0

    for phase_idx, (sx, sy, qx, qy) in enumerate(phase_streams):
        curve: List[float] = []
        detected_this_shift = False
        phase_surprises: List[float] = []

        for r in range(rounds_per_phase):
            bx = sx[r * boards_per_round : (r + 1) * boards_per_round]
            by = sy[r * boards_per_round : (r + 1) * boards_per_round]

            t_round = time.perf_counter()
            if mode == "static_frozen":
                pass
            elif mode == "in_context_frozen":
                assert ic_baseline is not None
                ic_baseline.observe(bx, by, max_window=24)
            elif mode in {"std_naive_ttt", "meta_ttt_k1_nogate", "lazarus_v2_full"}:
                use_gate = mode == "lazarus_v2_full"
                info = model.online_interact_and_learn(
                    bx,
                    by,
                    n_grad_steps=4,
                    max_regime_window=24,
                    use_surprise_gate=use_gate,
                    update_slow_weights=False,
                )
                phase_surprises.append(float(info["instant_surprise"]))
                if phase_idx > 0 and r < 3 and bool(info["shift_detected"]):
                    detected_this_shift = True
            else:
                raise ValueError(f"Unknown mode: {mode}")

            round_latencies_ms.append((time.perf_counter() - t_round) * 1000.0)

            # Evaluate generalization on strictly unseen query boards of current rule
            with torch.no_grad():
                if mode == "in_context_frozen":
                    assert ic_baseline is not None
                    preds = ic_baseline.predict(qx)
                    acc = float((preds == qy).float().mean().item())
                else:
                    q_logits, _, q_val = model.forward_with_fast_override(qx)
                    preds = q_logits.argmax(dim=-1)
                    correct_vec = (preds == qy).long()
                    acc = float(correct_vec.float().mean().item())
                    if mode == "lazarus_v2_full" and r in {1, 5, 11, 23}:
                        val_preds_all.extend(float(v) for v in q_val.tolist())
                        val_labels_all.extend(int(c) for c in correct_vec.tolist())
            curve.append(acc)

        if phase_idx > 0 and phase_surprises:
            shift_detected_within_3.append(detected_this_shift)
            ratio = phase_surprises[0] / max(prev_phase_tail_surprise, 0.05)
            shift_surprise_ratios.append(ratio)

        if len(phase_surprises) >= 4:
            prev_phase_tail_surprise = sum(phase_surprises[-4:]) / 4.0

        phase_curves.append(curve)

    p1_final = phase_curves[0][-1]
    p1_auc = sum(phase_curves[0]) / len(phase_curves[0])
    post_shift_fast_recovery = sum(
        sum(c[:8]) / 8.0 for c in phase_curves[1:]
    ) / max(len(phase_curves) - 1, 1)
    post_shift_final = sum(c[-1] for c in phase_curves[1:]) / max(len(phase_curves) - 1, 1)
    overall_final = sum(c[-1] for c in phase_curves) / len(phase_curves)
    overall_auc = sum(sum(c) / len(c) for c in phase_curves) / len(phase_curves)

    return {
        "phase1_final_acc": p1_final,
        "phase1_auc": p1_auc,
        "post_shift_fast_recovery_8r": post_shift_fast_recovery,
        "post_shift_final_acc": post_shift_final,
        "overall_final_acc": overall_final,
        "overall_auc": overall_auc,
        "shift_detected_rate": (
            sum(int(x) for x in shift_detected_within_3) / len(shift_detected_within_3)
            if shift_detected_within_3
            else 0.0
        ),
        "mean_shift_surprise_ratio": (
            sum(shift_surprise_ratios) / len(shift_surprise_ratios)
            if shift_surprise_ratios
            else 0.0
        ),
        "avg_round_latency_ms": sum(round_latencies_ms) / max(len(round_latencies_ms), 1),
        "val_preds": val_preds_all,
        "val_labels": val_labels_all,
    }


def _run_exp8d_poisoning_rollback(
    meta_model: SmallContinualReasoningEngine,
    arena: ShiftingRulesArena,
    rules: Sequence[RuleSpec],
) -> Dict[str, object]:
    """Trap #3 Test: Across 4 OOD rules, inject 12 poisoned/adversarial rounds after mastering
    each rule. Compare unprotected online TTT vs Canary-guarded RW-TTT atomic rollback.
    """
    clean_accs, poisoned_accs, restored_accs = [], [], []
    canary_deltas, rollbacks = [], []

    for idx, rule in enumerate(rules):
        rng = random.Random(777 + idx)
        sx, sy, qx, qy = arena.make_dataset(rule, n_support=48, n_query=60, rng=rng)
        canary_x, canary_y = sx[:8], sy[:8]

        model = copy.deepcopy(meta_model)
        model.reset_online_state()

        for r in range(18):
            model.online_interact_and_learn(
                sx[r * 2 : (r + 1) * 2],
                sy[r * 2 : (r + 1) * 2],
                n_grad_steps=4,
                use_surprise_gate=True,
            )

        with torch.no_grad():
            acc_clean = float((model(qx).argmax(dim=-1) == qy).float().mean().item())
            canary_loss_clean = float(F.cross_entropy(model(canary_x), canary_y).item())

        clean_snap = model.snapshot_fast_state()

        # Inject 12 poisoned boards with adversarially inverted labels ((y + 2) % 4)
        poison_x = sx[36:48]
        poison_y = (sy[36:48] + 2) % arena.n_actions
        for r in range(6):
            model.online_interact_and_learn(
                poison_x[r * 2 : (r + 1) * 2],
                poison_y[r * 2 : (r + 1) * 2],
                n_grad_steps=6,
                use_surprise_gate=True,
            )

        with torch.no_grad():
            acc_poisoned = float((model(qx).argmax(dim=-1) == qy).float().mean().item())
            canary_loss_poisoned = float(F.cross_entropy(model(canary_x), canary_y).item())

        canary_delta = canary_loss_poisoned - canary_loss_clean
        rollback_triggered = canary_delta > 0.35
        if rollback_triggered:
            model.restore_fast_state(clean_snap)

        with torch.no_grad():
            acc_after_rollback = float((model(qx).argmax(dim=-1) == qy).float().mean().item())

        clean_accs.append(acc_clean)
        poisoned_accs.append(acc_poisoned)
        restored_accs.append(acc_after_rollback)
        canary_deltas.append(canary_delta)
        rollbacks.append(int(rollback_triggered))

    n = max(len(rules), 1)
    return {
        "n_ood_rules_tested": len(rules),
        "mean_acc_after_clean_learning": round(sum(clean_accs) / n, 4),
        "mean_acc_after_poisoning_unprotected": round(sum(poisoned_accs) / n, 4),
        "mean_acc_after_canary_rollback": round(sum(restored_accs) / n, 4),
        "mean_canary_loss_delta": round(sum(canary_deltas) / n, 4),
        "rollback_trigger_rate": round(sum(rollbacks) / n, 4),
    }


def _run_exp8e_plasticity_stress_test(
    meta_model: SmallContinualReasoningEngine,
    arena: ShiftingRulesArena,
    n_shifts: int = 60,
) -> Dict[str, object]:
    """Q14 Stress Test: 60 sequential rule shifts comparing:
      (a) Naive Continual Full-Weight SGD (no hygiene -> rank collapse / plasticity loss)
      (b) Full-Weight SGD + Plasticity Hygiene (Continual Backprop + Shrink-and-Perturb)
      (c) Lazarus v2 Fast/Slow Split + Hygiene (slow meta-core protected + fast weights + CBP)
    """
    rng = random.Random(2026)
    stream_rules = arena.generate_train_rules(n_rules=n_shifts)
    probe_states = torch.tensor(arena.sample_states(64, rng=rng), dtype=torch.long)

    shift_datasets = [
        arena.make_dataset(rule, n_support=24, n_query=40, rng=rng) for rule in stream_rules
    ]

    results: Dict[str, object] = {}
    configs = [
        ("naive_full_sgd", True, False),
        ("full_sgd_plus_cbp_hygiene", True, True),
        ("lazarus_v2_fast_slow_plus_hygiene", False, True),
    ]

    for name, update_slow, use_hygiene in configs:
        model = copy.deepcopy(meta_model)
        model.reset_online_state()
        init_diag = model.plasticity_diagnostics(probe_states)
        task_accs: List[float] = []
        recycled_total = 0

        lr = 0.30 if update_slow else 0.25

        for idx, (sx, sy, qx, qy) in enumerate(shift_datasets):
            if not update_slow:
                for layer in model.fast_layers():
                    layer.decay_fast_weights(0.85)

            target_params = (
                [p for p in model.parameters() if p.requires_grad]
                if update_slow
                else [
                    p
                    for layer in model.fast_layers()
                    for p in ([layer.fast_delta] + ([layer.fast_bias] if layer.fast_bias is not None else []))
                ]
            )

            for _ in range(12):
                logits, _, _ = model.forward_with_fast_override(sx, track_utility=True)
                loss = F.cross_entropy(logits, sy)
                grads = torch.autograd.grad(loss, target_params, allow_unused=True)
                with torch.no_grad():
                    for p, g in zip(target_params, grads):
                        if g is not None:
                            p.add_(g.clamp(-5.0, 5.0), alpha=-lr)

            with torch.no_grad():
                acc = float((model(qx).argmax(dim=-1) == qy).float().mean().item())
            task_accs.append(acc)

            if use_hygiene and (idx + 1) % 3 == 0:
                recycled_total += model.apply_plasticity_hygiene(
                    shrink_factor=0.985 if update_slow else 0.996,
                    perturb_std=0.008 if update_slow else 0.002,
                    cbp_replace_rate=0.06 if update_slow else 0.03,
                )

        final_diag = model.plasticity_diagnostics(probe_states)
        early_10 = sum(task_accs[:10]) / 10.0
        late_10 = sum(task_accs[-10:]) / 10.0
        results[name] = {
            "early_10_shifts_acc": round(early_10, 4),
            "late_10_shifts_acc": round(late_10, 4),
            "plasticity_delta": round(late_10 - early_10, 4),
            "mean_60_shifts_acc": round(sum(task_accs) / len(task_accs), 4),
            "init_diagnostics": init_diag,
            "final_diagnostics": final_diag,
            "units_recycled_cbp": recycled_total,
        }

    return results


def main() -> None:
    torch.set_num_threads(1)
    t_total = time.perf_counter()
    arena = ShiftingRulesArena(n_symbols=8, n_actions=4, seed=42)
    train_rules = arena.generate_train_rules(n_rules=160)
    ood_rules = arena.generate_ood_rules(train_rules, n_rules=12)

    print(
        f"Shifting-Rules Arena ready: {len(train_rules)} train rules, "
        f"{len(ood_rules)} strictly held-out OOD rules "
        f"({sum(int(r.is_ood_family) for r in ood_rules)} from completely unseen rule families).",
        flush=True,
    )

    cfg_k4 = ReasoningEngineConfig(d_model=64, ffn_mult=2, recurrent_steps=4)
    cfg_k2 = ReasoningEngineConfig(d_model=64, ffn_mult=2, recurrent_steps=2)
    cfg_k1 = ReasoningEngineConfig(d_model=64, ffn_mult=2, recurrent_steps=1)

    print("1/5 Training Standard Multi-Task Pretrained baseline (K=4)...", flush=True)
    std_model_k4, std_train_s = _standard_pretrain(arena, train_rules, cfg_k4, steps=180, seed=42)

    print("2/5 Bi-Level Meta-Training TTT-E2E models (K=1, K=2, K=4 First-Order & Exact 2nd-Order)...", flush=True)
    meta_k1, meta_k1_m, meta_k1_s = _bilevel_meta_train(
        arena, train_rules, cfg_k1, outer_steps=180, tasks_per_step=4, inner_steps=4, inner_lr=0.28, second_order=True, seed=42
    )
    meta_k2, meta_k2_m, meta_k2_s = _bilevel_meta_train(
        arena, train_rules, cfg_k2, outer_steps=180, tasks_per_step=4, inner_steps=4, inner_lr=0.28, second_order=True, seed=42
    )
    meta_k4_fo, meta_k4_fo_m, meta_k4_fo_s = _bilevel_meta_train(
        arena, train_rules, cfg_k4, outer_steps=180, tasks_per_step=4, inner_steps=4, inner_lr=0.28, second_order=False, seed=42
    )
    meta_k4, meta_k4_m, meta_k4_s = _bilevel_meta_train(
        arena, train_rules, cfg_k4, outer_steps=180, tasks_per_step=4, inner_steps=4, inner_lr=0.28, second_order=True, seed=42
    )

    param_info = meta_k4.count_parameters()
    footprint_mb = round(param_info["total_params"] * 4 / (1024**2), 3)
    print(f"   Engine footprint: {param_info['total_params']:,} params ({footprint_mb} MB FP32)", flush=True)

    triplets = [ood_rules[i : i + 3] for i in range(0, 12, 3)]

    print("3/5 Running Exp 8A: 6-way comparison on 4 Shifting-Rules OOD Games (12 unseen rules)...", flush=True)
    systems = [
        ("Static_Frozen", "static_frozen", std_model_k4),
        ("InContext_RAG_Frozen", "in_context_frozen", std_model_k4),
        ("StdPretrain_NaiveTTT", "std_naive_ttt", std_model_k4),
        ("MetaTTT_K1_NoGate", "meta_ttt_k1_nogate", meta_k1),
        ("Lazarus_v2_K1_Hysteresis", "lazarus_v2_full", meta_k1),
        ("Lazarus_v2_K4_Hysteresis", "lazarus_v2_full", meta_k4),
    ]

    exp8a_summary: Dict[str, Dict[str, float]] = {}
    val_preds_k1: List[float] = []
    val_labels_k1: List[int] = []

    for label, mode, tmpl in systems:
        runs = [
            _evaluate_shifting_game(
                mode=mode,
                model_template=tmpl,
                arena=arena,
                rule_triplet=trip,
                rounds_per_phase=24,
                boards_per_round=2,
                n_eval_boards=48,
                seed=500 + idx,
            )
            for idx, trip in enumerate(triplets)
        ]
        if label == "Lazarus_v2_K1_Hysteresis":
            for r in runs:
                val_preds_k1.extend(r["val_preds"])  # type: ignore[arg-type]
                val_labels_k1.extend(r["val_labels"])  # type: ignore[arg-type]

        n = len(runs)
        exp8a_summary[label] = {
            "phase1_ood_final_acc": round(sum(float(r["phase1_final_acc"]) for r in runs) / n, 4),
            "phase1_ood_auc": round(sum(float(r["phase1_auc"]) for r in runs) / n, 4),
            "post_shift_fast_recovery_8r": round(sum(float(r["post_shift_fast_recovery_8r"]) for r in runs) / n, 4),
            "post_shift_final_acc": round(sum(float(r["post_shift_final_acc"]) for r in runs) / n, 4),
            "overall_final_acc": round(sum(float(r["overall_final_acc"]) for r in runs) / n, 4),
            "overall_auc": round(sum(float(r["overall_auc"]) for r in runs) / n, 4),
            "shift_detected_rate": round(sum(float(r["shift_detected_rate"]) for r in runs) / n, 4),
            "mean_shift_surprise_ratio": round(sum(float(r["mean_shift_surprise_ratio"]) for r in runs) / n, 2),
            "avg_round_latency_ms": round(sum(float(r["avg_round_latency_ms"]) for r in runs) / n, 2),
        }

    print("4/5 Running Exp 8B (Recurrent Depth K=1/2/4 & 1st vs 2nd Order) & Exp 8C (Value Critic)...", flush=True)
    exp8b_depth: Dict[str, Dict[str, float]] = {}
    for k_name, m_obj, train_s in [
        ("K=1_2ndOrder", meta_k1, meta_k1_s),
        ("K=2_2ndOrder", meta_k2, meta_k2_s),
        ("K=4_1stOrder_FOMAML", meta_k4_fo, meta_k4_fo_s),
        ("K=4_2ndOrder_Exact", meta_k4, meta_k4_s),
    ]:
        runs = [
            _evaluate_shifting_game(
                mode="lazarus_v2_full",
                model_template=m_obj,
                arena=arena,
                rule_triplet=trip,
                rounds_per_phase=24,
                boards_per_round=2,
                n_eval_boards=48,
                seed=500 + idx,
            )
            for idx, trip in enumerate(triplets)
        ]
        n = len(runs)
        exp8b_depth[k_name] = {
            "total_params": m_obj.count_parameters()["total_params"],
            "meta_train_time_s": train_s,
            "overall_final_acc": round(sum(float(r["overall_final_acc"]) for r in runs) / n, 4),
            "overall_auc": round(sum(float(r["overall_auc"]) for r in runs) / n, 4),
            "post_shift_fast_recovery_8r": round(sum(float(r["post_shift_fast_recovery_8r"]) for r in runs) / n, 4),
            "avg_round_latency_ms": round(sum(float(r["avg_round_latency_ms"]) for r in runs) / n, 2),
        }

    pos_vals = [p for p, y in zip(val_preds_k1, val_labels_k1) if y == 1]
    neg_vals = [p for p, y in zip(val_preds_k1, val_labels_k1) if y == 0]
    exp8c_value = {
        "n_unseen_predictions": len(val_preds_k1),
        "auroc": round(_compute_auroc(val_preds_k1, val_labels_k1), 4),
        "ece": round(_compute_ece(val_preds_k1, val_labels_k1), 4),
        "mean_value_when_correct": round(sum(pos_vals) / max(len(pos_vals), 1), 4),
        "mean_value_when_wrong": round(sum(neg_vals) / max(len(neg_vals), 1), 4),
        "separation_gap": round(
            (sum(pos_vals) / max(len(pos_vals), 1)) - (sum(neg_vals) / max(len(neg_vals), 1)), 4
        ),
    }

    print("5/5 Running Exp 8D (4-Rule Poisoning Rollback) & Exp 8E (60-Shift Plasticity Stress Test)...", flush=True)
    exp8d_rollback = _run_exp8d_poisoning_rollback(meta_k1, arena, ood_rules[:4])
    exp8e_plasticity = _run_exp8e_plasticity_stress_test(meta_k1, arena, n_shifts=60)

    report = {
        "engine_architecture": {
            **param_info,
            "footprint_fp32_mb": footprint_mb,
            "n_train_rules": len(train_rules),
            "n_ood_rules": len(ood_rules),
            "n_strictly_unseen_rule_families": sum(int(r.is_ood_family) for r in ood_rules),
            "std_pretrain_time_s": std_train_s,
            "meta_k1_train_time_s": meta_k1_s,
            "meta_k4_train_time_s": meta_k4_s,
            "meta_k1_final_train_metrics": meta_k1_m,
            "meta_k4_final_train_metrics": meta_k4_m,
            "total_benchmark_time_s": round(time.perf_counter() - t_total, 2),
        },
        "exp8a_shifting_rules_ood_arena": exp8a_summary,
        "exp8b_recurrent_depth_ablation": exp8b_depth,
        "exp8c_internal_value_critic": exp8c_value,
        "exp8d_poisoning_canary_rollback": exp8d_rollback,
        "exp8e_60_shift_plasticity_stress_test": exp8e_plasticity,
    }

    out_path = Path("benchmarks/results_exp008_shifting_rules_arena.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved Exp #008 results to {out_path}")


if __name__ == "__main__":
    main()
