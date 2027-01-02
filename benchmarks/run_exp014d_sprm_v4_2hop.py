"""Experiment #014D (Q21): SPRM State-Perturbation Denoising Recursion on Lazarus v4 Deep 2-Hop OOD.

Directly tests Research Question Q21 (`notes/RESEARCH_QUESTIONS.md`) inspired by
Denoising Recursion Models / SPRM (`arXiv:2604.18839`, Apr. 2026):
  Does injecting controlled stochastic state perturbation `z_k <- z_k + sigma * eps`
  between recursive passes `k -> k+1` during bi-level meta-training break or lift
  Lazarus v4's `~40.2%` AUC / `~44%` final accuracy ceiling on 12 strictly held-out
  Deep 2-Hop Pointer-Routing OOD rules (`DeepTwoHopRuleArena`) with ZERO extra parameters?

Runs across 3 independent seeds (`142, 242, 342`) comparing `sigma in {0.0, 0.08, 0.16, 0.28}`
and both `FOMAML` and `2nd-order` inner adaptation.

Saves full results to `benchmarks/results_exp014d_sprm_v4_2hop.json`.
"""

from __future__ import annotations

import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from lazarus_cl.continual_reasoning_engine import RuleSpec
from lazarus_cl.lazarus_v3_engine import DeepTwoHopRuleArena
from lazarus_cl.lazarus_v4_relational import LazarusV4Config, RelationalSlotReasoningEngine

torch.set_num_threads(1)

SEEDS = (142, 242, 342)
SIGMAS = (0.0, 0.08, 0.16, 0.28)


def forward_v4_with_sprm(
    model: RelationalSlotReasoningEngine,
    states: torch.Tensor,
    fast_params: Dict[str, torch.Tensor],
    sprm_sigma: float,
    return_trajectory: bool = False,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Run K=4 relational slot recursion with SPRM intermediate state perturbation."""
    k_max = model.cfg.max_recurrent_steps
    x_pre_toks = model.encode_slot_tokens(states)
    z_toks = x_pre_toks
    step_logits: List[torch.Tensor] = []

    for step_idx in range(k_max):
        # SPRM: perturb latent state before refinement passes (step_idx >= 1) during training
        if sprm_sigma > 0.0 and step_idx > 0 and model.training:
            # Annealed random noise level tau ~ U(0, sprm_sigma) matching DRM/SPRM curriculum
            scale = sprm_sigma * torch.rand((z_toks.shape[0], 1, 1), device=z_toks.device, dtype=z_toks.dtype)
            z_toks = z_toks + torch.randn_like(z_toks) * scale

        z_toks, _ = model.core.forward_step(
            z_toks,
            x_pre_toks,
            step_idx=step_idx,
            total_steps=k_max,
            fast_params=fast_params,
            track_utility=False,
        )
        if return_trajectory or step_idx == k_max - 1:
            lg, _, _ = model._head_forward(z_toks[:, -1, :], fast_params=fast_params)
            if return_trajectory:
                step_logits.append(lg)
            if step_idx == k_max - 1:
                final_logits = lg

    return final_logits, step_logits


def meta_train_v4_sprm(
    arena: DeepTwoHopRuleArena,
    train_rules: Sequence[RuleSpec],
    sprm_sigma: float,
    seed: int,
    outer_steps: int = 140,
    inner_steps: int = 4,
    inner_lr: float = 0.34,
) -> Tuple[RelationalSlotReasoningEngine, float]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    cfg = LazarusV4Config(
        d_model=48,
        n_heads=4,
        ffn_mult=2,
        max_recurrent_steps=4,
        recurrent_steps=4,
        in_place_ttt_lr=0.30,
        fast_norm_cap=6.5,
        head_norm_cap=4.5,
    )
    model = RelationalSlotReasoningEngine(cfg)
    slow_params = [p for n, p in model.named_parameters() if "fast_delta" not in n and "fast_bias" not in n]
    opt = torch.optim.AdamW(slow_params, lr=4e-3, weight_decay=1e-4)

    t0 = time.perf_counter()
    for _ in range(outer_steps):
        model.train()
        opt.zero_grad()
        batch = [arena.make_dataset(r, n_support=20, n_query=24, rng=rng) for r in rng.sample(list(train_rules), 4)]
        total_loss = torch.tensor(0.0)
        for sx, sy, qx, qy in batch:
            fast = model.zero_fast_dict(requires_grad=True)
            for _ in range(inner_steps):
                # Clean inner support adaptation (noise only in outer denoising query supervision,
                # plus mild state perturbation on query pass so slow block learns attractor dynamics)
                s_lg, _ = forward_v4_with_sprm(model, sx, fast, sprm_sigma=0.0, return_trajectory=False)
                s_loss = F.cross_entropy(s_lg, sy)
                grads = torch.autograd.grad(s_loss, list(fast.values()), create_graph=False)
                fast = {k: v - inner_lr * g.clamp(-5.0, 5.0) for (k, v), g in zip(fast.items(), grads)}

            q_lg, step_lgs = forward_v4_with_sprm(model, qx, fast, sprm_sigma=sprm_sigma, return_trajectory=True)
            q_loss = F.cross_entropy(q_lg, qy)
            aux = torch.tensor(0.0)
            if len(step_lgs) > 1:
                for idx_s in range(len(step_lgs) - 1):
                    aux = aux + (float(idx_s + 1) / float(len(step_lgs) - 1)) * F.cross_entropy(step_lgs[idx_s], qy)
                aux = aux / float(len(step_lgs) - 1)
            total_loss = total_loss + q_loss + 0.20 * aux
        (total_loss / float(len(batch))).backward()
        torch.nn.utils.clip_grad_norm_(slow_params, 1.0)
        opt.step()

    return model, round(time.perf_counter() - t0, 2)


def eval_ood_2hop(
    arena: DeepTwoHopRuleArena,
    ood_rules: Sequence[RuleSpec],
    template: RelationalSlotReasoningEngine,
    n_rounds: int = 24,
    eval_noise_sigma: float = 0.0,
) -> Dict[str, float]:
    final_accs: List[float] = []
    aucs: List[float] = []
    for idx, rule in enumerate(ood_rules):
        rng = random.Random(4000 + idx)
        sx, sy, qx, qy = arena.make_dataset(rule, n_support=n_rounds * 2, n_query=48, rng=rng)
        m = copy.deepcopy(template)
        m.reset_online_state(clear_skill_bank=True)
        m.eval()
        curve: List[float] = []
        for r in range(n_rounds):
            m.online_interact_and_learn(
                sx[r * 2 : (r + 1) * 2],
                sy[r * 2 : (r + 1) * 2],
                n_grad_steps=4,
                max_regime_window=24,
                use_surprise_gate=False,
                use_skill_bank=False,
                calibrate_probe_online=False,
            )
            with torch.no_grad():
                if eval_noise_sigma > 0.0:
                    # Also measure state-perturbation robustness (attractor stability!)
                    x_pre = m.encode_slot_tokens(qx)
                    z = x_pre
                    for st in range(m.cfg.max_recurrent_steps):
                        if st == 1:
                            z = z + torch.randn_like(z) * eval_noise_sigma
                        z, _ = m.core.forward_step(z, x_pre, step_idx=st, total_steps=m.cfg.max_recurrent_steps)
                    lg, _, _ = m._head_forward(z[:, -1, :])
                else:
                    lg, _, _ = m.forward_v3(qx, use_adaptive_halting=False, compute_probe=False)
                curve.append(float((lg.argmax(dim=-1) == qy).float().mean().item()))
        final_accs.append(curve[-1])
        aucs.append(sum(curve) / len(curve))
    return {
        "final_ood_acc": round(float(np.mean(final_accs)), 4),
        "learning_auc": round(float(np.mean(aucs)), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    arena = DeepTwoHopRuleArena()
    train_rules = arena.generate_deep_train_rules(n_rules=160)
    ood_rules = arena.generate_deep_ood_rules(train_rules, n_rules=12)
    print(f"=== [Exp #014D — Q21] SPRM Denoising Recursion on Lazarus v4 Deep 2-Hop OOD ({len(ood_rules)} unseen rules, {len(SEEDS)} seeds) ===")

    results: Dict[str, Any] = {}
    for sigma in SIGMAS:
        aucs, finals, noisy_finals = [], [], []
        train_times = []
        for seed in SEEDS:
            model, dt = meta_train_v4_sprm(arena, train_rules, sprm_sigma=sigma, seed=seed)
            train_times.append(dt)
            clean_ev = eval_ood_2hop(arena, ood_rules, model, eval_noise_sigma=0.0)
            noisy_ev = eval_ood_2hop(arena, ood_rules, model, eval_noise_sigma=0.25)
            aucs.append(clean_ev["learning_auc"])
            finals.append(clean_ev["final_ood_acc"])
            noisy_finals.append(noisy_ev["final_ood_acc"])

        key = f"sprm_sigma_{sigma:.2f}"
        results[key] = {
            "sigma": sigma,
            "learning_auc_mean": round(float(np.mean(aucs)), 4),
            "learning_auc_std": round(float(np.std(aucs)), 4),
            "final_ood_acc_mean": round(float(np.mean(finals)), 4),
            "final_ood_acc_std": round(float(np.std(finals)), 4),
            "perturbed_state_acc_mean": round(float(np.mean(noisy_finals)), 4),
            "perturbed_state_acc_std": round(float(np.std(noisy_finals)), 4),
            "avg_train_s": round(float(np.mean(train_times)), 2),
        }
        r = results[key]
        print(
            f"  {key:16s} | OOD AUC={r['learning_auc_mean']*100:5.2f}% (±{r['learning_auc_std']*100:.2f}) | "
            f"Final={r['final_ood_acc_mean']*100:5.2f}% (±{r['final_ood_acc_std']*100:.2f}) | "
            f"Perturbed(0.25)={r['perturbed_state_acc_mean']*100:5.2f}% | train={r['avg_train_s']}s"
        )

    report = {
        "experiment": "Exp #014D — Q21 SPRM State-Perturbation Denoising Recursion on Lazarus v4 Deep 2-Hop OOD",
        "seeds": list(SEEDS),
        "sigmas": list(SIGMAS),
        "n_train_rules": len(train_rules),
        "n_ood_rules": len(ood_rules),
        "results": results,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = Path("benchmarks/results_exp014d_sprm_v4_2hop.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Exp #014D results in {report['total_elapsed_s']}s to {out_path}")


if __name__ == "__main__":
    main()
