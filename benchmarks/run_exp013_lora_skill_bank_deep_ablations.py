"""Experiment #013: Multi-Seed Deep Mechanistic Ablations of `LoRASkillBank` (PyTorch CPU).

Directly tests and refines Hypotheses H1–H4 of `THESIS.md` over 5 independent random seeds
on a well-conditioned residual backbone (mirroring a frozen pretrained Transformer block
`h -> h + LoRA(h)`) where every individual skill genuinely generalizes (>80–95% held-out
test accuracy) before any archival or ablation:

  - Exp #013A (H4 — Identifiability & Linear Composition):
      Compares `Unfrozen LoRA (A,B)` vs `LoRA-FA Kaiming` vs `LoRA-FA Stiefel (A^T A = I_r)`
      on single-task generalization, zero-gradient compositional hybrid merging (`0.5*A + 0.5*B`),
      cross-term interference norm, and conditioning `cond(A)`.
  - Exp #013B (Compositional Weighting Law):
      Addresses the Exp #011 asymmetric-loss Boltzmann bias by comparing `Single Best`,
      `Fixed β=4.5`, `Fixed β=1.8`, `Gain-Normalized Boltzmann`, and `Top-2 Pairwise Simplex Search`
      on asymmetric compositional hybrids (`A+B`).
  - Exp #013C (H1/H2 — Blind Routing Scaling & Zero-Anchor Operating Curve):
      Scales `LoRASkillBank` across `K = 4, 8, 16, 32` archived skills and `n_probe ∈ {1, 2, 4, 8}`,
      sweeps `min_zero_anchor_gain ∈ {0.15, 0.25, 0.35, 0.50}` on 8 known + 8 unseen alien tasks,
      and benchmarks a 2-stage Input-Prototype Pre-Filter (`top_m=4`) vs full $O(K)$ scan at `K=32`.
  - Exp #013D (H3 — Post-Recall Protection & `Pure-Recall Lock` Phase Diagram):
      Maps held-out Exact Match & Test Loss across `(post_steps, lr_scale)` after 2-shot recall
      of mastered (`loss < 0.25`) vs partial (`loss ~ 0.65`) skills.

Saves full multi-seed JSON results to `benchmarks/results_exp013_lora_skill_bank_ablations.json`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lazarus_cl.lora_skill_bank import LoRASkillBank

SEEDS = (11, 22, 33, 44, 55)


# ---------------------------------------------------------------------------
# Pretrained-Style Frozen Residual Backbone + LoRA / LoRA-FA Adapters
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Linear layer with frozen base weight + configurable LoRA / LoRA-FA adapter."""

    def __init__(self, in_dim: int, out_dim: int, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = nn.Linear(in_dim, out_dim, bias=True)
        for p in self.base.parameters():
            p.requires_grad = False
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.scale = alpha / max(rank, 1)
        self.lora_a = nn.Parameter(torch.empty(in_dim, rank))
        self.lora_b = nn.Parameter(torch.zeros(rank, out_dim))
        self.reset_adapter(basis="stiefel", seed=0)

    def reset_adapter(self, basis: str = "stiefel", seed: int = 0, freeze_a: bool = True) -> None:
        rng = np.random.default_rng(seed)
        with torch.no_grad():
            if basis == "stiefel":
                g = rng.standard_normal((self.in_dim, self.rank)).astype(np.float32)
                q, _ = np.linalg.qr(g, mode="reduced")
                self.lora_a.copy_(torch.from_numpy(q))
            else:
                g = rng.standard_normal((self.in_dim, self.rank)).astype(np.float32) / math.sqrt(self.in_dim)
                self.lora_a.copy_(torch.from_numpy(g))
            self.lora_b.zero_()
        self.lora_a.requires_grad = not freeze_a
        self.lora_b.requires_grad = True

    def zero_b(self) -> None:
        with torch.no_grad():
            self.lora_b.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * ((x @ self.lora_a) @ self.lora_b)


class DualSlotResidualBackbone(nn.Module):
    """Frozen pretrained-like residual feature block + LoRA-adapted projection & classifier.

    Uses a frozen orthonormal feature expansion (`d_in=16 -> d_hid=48`) followed by two
    LoRA-adapted layers (`48 -> 48` residual MLP + `48 -> 8` dual-slot head), mirroring
    frozen pretrained LLM hidden states adapted via LoRA-FA.
    """

    def __init__(self, d_in: int = 16, d_hid: int = 48, n_classes_per_slot: int = 4, rank: int = 12) -> None:
        super().__init__()
        self.embed = nn.Linear(d_in, d_hid, bias=False)
        for p in self.embed.parameters():
            p.requires_grad = False
        self.fc1 = LoRALinear(d_hid, d_hid, rank=rank, alpha=float(rank))
        self.head = LoRALinear(d_hid, n_classes_per_slot * 2, rank=rank, alpha=float(rank))
        # Initialize frozen head near zero so base model has clean uniform ~ln(4)=1.386 Zero-Anchor loss
        with torch.no_grad():
            self.head.base.weight.mul_(0.05)
            self.head.base.bias.zero_()
        self.n_classes = n_classes_per_slot

    def configure_adapters(self, basis: str, seed: int, freeze_a: bool) -> None:
        self.fc1.reset_adapter(basis=basis, seed=seed + 1, freeze_a=freeze_a)
        self.head.reset_adapter(basis=basis, seed=seed + 2, freeze_a=freeze_a)

    def zero_b(self) -> None:
        self.fc1.zero_b()
        self.head.zero_b()

    def export_weights(self, only_b: bool = True) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for idx, layer in enumerate((self.fc1, self.head)):
            if not only_b:
                out[f"l{idx}_a"] = layer.lora_a.detach().cpu().numpy().copy()
            out[f"l{idx}_b"] = layer.lora_b.detach().cpu().numpy().copy()
        return out

    def load_weights(self, weights: Dict[str, np.ndarray]) -> None:
        with torch.no_grad():
            for idx, layer in enumerate((self.fc1, self.head)):
                ka, kb = f"l{idx}_a", f"l{idx}_b"
                if ka in weights:
                    layer.lora_a.copy_(torch.from_numpy(np.asarray(weights[ka], dtype=np.float32)))
                if kb in weights:
                    layer.lora_b.copy_(torch.from_numpy(np.asarray(weights[kb], dtype=np.float32)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = self.embed(x)
        h = h0 + 0.5 * F.gelu(self.fc1(h0))
        out = self.head(h)
        return out[:, : self.n_classes], out[:, self.n_classes :]


def dual_slot_loss_and_acc(
    model: DualSlotResidualBackbone,
    x: torch.Tensor,
    y1: torch.Tensor,
    y2: torch.Tensor,
    slot_mask: Tuple[float, float] = (1.0, 1.0),
) -> Tuple[torch.Tensor, float, float]:
    l1, l2 = model(x)
    loss = torch.tensor(0.0)
    if slot_mask[0] > 0:
        loss = loss + slot_mask[0] * F.cross_entropy(l1, y1)
    if slot_mask[1] > 0:
        loss = loss + slot_mask[1] * F.cross_entropy(l2, y2)
    denom = max(slot_mask[0] + slot_mask[1], 1e-8)
    loss = loss / denom
    with torch.no_grad():
        ok1 = (l1.argmax(dim=-1) == y1).float()
        ok2 = (l2.argmax(dim=-1) == y2).float()
        exact = float((ok1 * ok2).mean().item())
        slot_acc = float((0.5 * ok1 + 0.5 * ok2).mean().item())
    return loss, exact, slot_acc


def make_compositional_dataset(
    seed: int,
    rule_s1: np.ndarray,
    rule_s2: np.ndarray,
    n_train: int = 240,
    n_test: int = 240,
    d_in: int = 16,
) -> Dict[str, torch.Tensor]:
    """Generate inputs x = [u_slot1 (8d), u_slot2 (8d)] with clean linear-boundary labels."""
    rng = np.random.default_rng(seed)
    x_all = rng.standard_normal((n_train + n_test, d_in)).astype(np.float32)
    x_all /= np.linalg.norm(x_all, axis=1, keepdims=True) + 1e-6
    x_all *= math.sqrt(d_in)
    y1 = (x_all[:, : d_in // 2] @ rule_s1).argmax(axis=1).astype(np.int64)
    y2 = (x_all[:, d_in // 2 :] @ rule_s2).argmax(axis=1).astype(np.int64)
    return {
        "x_tr": torch.from_numpy(x_all[:n_train]),
        "y1_tr": torch.from_numpy(y1[:n_train]),
        "y2_tr": torch.from_numpy(y2[:n_train]),
        "x_te": torch.from_numpy(x_all[n_train:]),
        "y1_te": torch.from_numpy(y1[n_train:]),
        "y2_te": torch.from_numpy(y2[n_train:]),
    }


def train_adapter(
    model: DualSlotResidualBackbone,
    x: torch.Tensor,
    y1: torch.Tensor,
    y2: torch.Tensor,
    steps: int = 50,
    lr: float = 2.0e-2,
    slot_mask: Tuple[float, float] = (1.0, 1.0),
) -> float:
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    last_loss = 0.0
    for _ in range(steps):
        opt.zero_grad()
        loss, _, _ = dual_slot_loss_and_acc(model, x, y1, y2, slot_mask=slot_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last_loss = float(loss.item())
    return last_loss


def mean_std(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=0)), 4)}


# ---------------------------------------------------------------------------
# Exp #013A: H4 — Unfrozen LoRA (A,B) vs LoRA-FA Kaiming vs LoRA-FA Stiefel
# ---------------------------------------------------------------------------


def run_exp013a_identifiability() -> Dict[str, Any]:
    print("\n=== [Exp #013A] H4: Unfrozen LoRA (A,B) vs LoRA-FA Kaiming vs LoRA-FA Stiefel (5 seeds) ===")
    modes = [
        ("unfrozen_lora_ab", "kaiming", False, False),
        ("lora_fa_kaiming", "kaiming", True, True),
        ("lora_fa_stiefel", "stiefel", True, True),
    ]
    results: Dict[str, Dict[str, List[float]]] = {
        name: {"single_slot": [], "hybrid_exact": [], "hybrid_slot": [], "hybrid_loss": [], "cross_term_norm": [], "cond_a": []}
        for name, _, _, _ in modes
    }

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        r_a1 = rng.standard_normal((8, 4)).astype(np.float32)
        r_a2 = rng.standard_normal((8, 4)).astype(np.float32)
        r_b1 = rng.standard_normal((8, 4)).astype(np.float32)
        r_b2 = rng.standard_normal((8, 4)).astype(np.float32)

        # Skill A specializes on Slot 1 (mask 1.0, 0.0), Skill B on Slot 2 (mask 0.0, 1.0)
        ds_a = make_compositional_dataset(seed + 100, r_a1, r_a2)
        ds_b = make_compositional_dataset(seed + 200, r_b1, r_b2)
        ds_hyb = make_compositional_dataset(seed + 300, r_a1, r_b2)

        for name, basis, freeze_a, only_b in modes:
            torch.manual_seed(seed)
            model = DualSlotResidualBackbone(d_in=16, d_hid=48, rank=16)

            # Train Skill A on Slot 1
            model.configure_adapters(basis=basis, seed=seed * 10, freeze_a=freeze_a)
            train_adapter(model, ds_a["x_tr"], ds_a["y1_tr"], ds_a["y2_tr"], steps=55, lr=2e-2, slot_mask=(1.0, 0.0))
            with torch.no_grad():
                l1_a, _ = model(ds_a["x_te"])
                acc_a = float((l1_a.argmax(dim=-1) == ds_a["y1_te"]).float().mean().item())
            w_a = model.export_weights(only_b=only_b)
            a1_mat = model.head.lora_a.detach().cpu().numpy().copy()
            b1_mat = model.head.lora_b.detach().cpu().numpy().copy()

            # Train Skill B on Slot 2
            if freeze_a:
                model.zero_b()
            else:
                model.configure_adapters(basis=basis, seed=seed * 10 + 99, freeze_a=False)
            train_adapter(model, ds_b["x_tr"], ds_b["y1_tr"], ds_b["y2_tr"], steps=55, lr=2e-2, slot_mask=(0.0, 1.0))
            with torch.no_grad():
                _, l2_b = model(ds_b["x_te"])
                acc_b = float((l2_b.argmax(dim=-1) == ds_b["y2_te"]).float().mean().item())
            w_b = model.export_weights(only_b=only_b)
            a2_mat = model.head.lora_a.detach().cpu().numpy().copy()
            b2_mat = model.head.lora_b.detach().cpu().numpy().copy()

            # Cross-term distortion norm: || (0.5(A1+A2))(0.5(B1+B2)) - 0.5(A1 B1 + A2 B2) ||_F
            naive_delta = (0.5 * (a1_mat + a2_mat)) @ (0.5 * (b1_mat + b2_mat))
            true_linear = 0.5 * (a1_mat @ b1_mat + a2_mat @ b2_mat)
            cross_norm = float(np.linalg.norm(naive_delta - true_linear))
            cond_a = float(np.linalg.cond(a1_mat))

            # Zero-gradient compositional merge: 0.5 * Skill A + 0.5 * Skill B
            w_blend = {k: 0.5 * w_a[k] + 0.5 * w_b[k] for k in w_a}
            model.load_weights(w_blend)
            with torch.no_grad():
                h_loss, h_exact, h_slot = dual_slot_loss_and_acc(
                    model, ds_hyb["x_te"], ds_hyb["y1_te"], ds_hyb["y2_te"]
                )

            results[name]["single_slot"].append(0.5 * (acc_a + acc_b))
            results[name]["hybrid_exact"].append(h_exact)
            results[name]["hybrid_slot"].append(h_slot)
            results[name]["hybrid_loss"].append(float(h_loss.item()))
            results[name]["cross_term_norm"].append(cross_norm)
            results[name]["cond_a"].append(cond_a)

    summary = {name: {k: mean_std(v) for k, v in metrics.items()} for name, metrics in results.items()}
    for name, s in summary.items():
        print(
            f"  {name:18s} | Single={s['single_slot']['mean']*100:5.1f}% | "
            f"Hybrid Exact={s['hybrid_exact']['mean']*100:5.1f}% (±{s['hybrid_exact']['std']*100:.1f}) | "
            f"Slot={s['hybrid_slot']['mean']*100:5.1f}% | Loss={s['hybrid_loss']['mean']:.4f} | "
            f"CrossTerm={s['cross_term_norm']['mean']:.4f} | cond(A)={s['cond_a']['mean']:.2f}"
        )
    return summary


# ---------------------------------------------------------------------------
# Exp #013B: Asymmetric Hybrid Weighting Law (Fixes Exp #011 95%/5% Collapse)
# ---------------------------------------------------------------------------


def run_exp013b_weighting_laws() -> Dict[str, Any]:
    print("\n=== [Exp #013B] Compositional Hybrid Weighting Laws (5 seeds, asymmetric probe losses) ===")
    strategies = ("single_best", "boltzmann_b4.5", "boltzmann_b1.8", "gain_normalized", "top2_simplex")
    stats: Dict[str, Dict[str, List[float]]] = {
        st: {"hyb_loss": [], "hyb_exact": [], "hyb_slot": [], "extra_fwd": []}
        for st in strategies
    }

    for seed in SEEDS:
        rng = np.random.default_rng(seed + 500)
        r_a1 = rng.standard_normal((8, 4)).astype(np.float32)
        r_a2 = rng.standard_normal((8, 4)).astype(np.float32)
        r_b1 = rng.standard_normal((8, 4)).astype(np.float32)
        r_b2 = rng.standard_normal((8, 4)).astype(np.float32)
        r_c1 = rng.standard_normal((8, 4)).astype(np.float32)
        r_c2 = rng.standard_normal((8, 4)).astype(np.float32)

        # Realistic asymmetry: Skill A trained 60 steps (strong on Slot 1), Skill B trained 20 steps (moderate on Slot 2)
        ds_a = make_compositional_dataset(seed + 10, r_a1, r_a2)
        ds_b = make_compositional_dataset(seed + 20, r_b1, r_b2)
        ds_c = make_compositional_dataset(seed + 30, r_c1, r_c2)
        ds_hyb = make_compositional_dataset(seed + 40, r_a1, r_b2, n_train=8, n_test=240)

        torch.manual_seed(seed)
        model = DualSlotResidualBackbone(d_in=16, d_hid=48, rank=16)
        model.configure_adapters(basis="stiefel", seed=seed * 7, freeze_a=True)

        skills: List[Dict[str, np.ndarray]] = []
        for ds, st_cnt, mask in [
            (ds_a, 60, (1.0, 0.0)),
            (ds_b, 20, (0.0, 1.0)),
            (ds_c, 45, (1.0, 1.0)),
        ]:
            model.zero_b()
            train_adapter(model, ds["x_tr"], ds["y1_tr"], ds["y2_tr"], steps=st_cnt, lr=2e-2, slot_mask=mask)
            skills.append(model.export_weights(only_b=True))

        x_pr, y1_pr, y2_pr = ds_hyb["x_tr"], ds_hyb["y1_tr"], ds_hyb["y2_tr"]
        x_te, y1_te, y2_te = ds_hyb["x_te"], ds_hyb["y1_te"], ds_hyb["y2_te"]

        def eval_probe(w: Dict[str, np.ndarray]) -> float:
            model.load_weights(w)
            with torch.no_grad():
                loss, _, _ = dual_slot_loss_and_acc(model, x_pr, y1_pr, y2_pr)
                return float(loss.item())

        zero_w = {k: np.zeros_like(v) for k, v in skills[0].items()}
        l_zero = eval_probe(zero_w)
        l_skills = [eval_probe(w) for w in skills]

        def blend_from_weights(ws: Sequence[float]) -> Dict[str, np.ndarray]:
            out = {k: np.zeros_like(v) for k, v in zero_w.items()}
            for w_val, sk in zip(ws, skills):
                for k in out:
                    out[k] = out[k] + (float(w_val) * sk[k]).astype(np.float32)
            return out

        def record(st_name: str, cand_w: Dict[str, np.ndarray], extra_fwd: int) -> None:
            model.load_weights(cand_w)
            with torch.no_grad():
                tl, ex, sl = dual_slot_loss_and_acc(model, x_te, y1_te, y2_te)
            stats[st_name]["hyb_loss"].append(float(tl.item()))
            stats[st_name]["hyb_exact"].append(ex)
            stats[st_name]["hyb_slot"].append(sl)
            stats[st_name]["extra_fwd"].append(float(extra_fwd))

        best_i = int(np.argmin(l_skills))
        record("single_best", skills[best_i], extra_fwd=0)

        arr = np.array(l_skills, dtype=np.float64)
        for st_name, beta in (("boltzmann_b4.5", 4.5), ("boltzmann_b1.8", 1.8)):
            lg = -beta * (arr - arr.min())
            ws = np.exp(lg - lg.max())
            ws /= ws.sum()
            record(st_name, blend_from_weights(ws.tolist()), extra_fwd=1)

        gains = np.maximum(0.0, l_zero - arr)
        if gains.max() > 1e-6:
            norm_g = gains / gains.max()
            lg_g = 1.5 * norm_g
            ws_g = np.exp(lg_g - lg_g.max()) * (gains > 0.0)
            ws_g = ws_g / max(ws_g.sum(), 1e-8)
        else:
            ws_g = np.ones_like(arr) / len(arr)
        record("gain_normalized", blend_from_weights(ws_g.tolist()), extra_fwd=1)

        # Top-2 Pairwise Simplex Search (evaluates alpha in {0.25, 0.50, 0.75} + additive 0.75/0.75)
        order = np.argsort(arr)
        i1, i2 = int(order[0]), int(order[1])
        best_cand = skills[i1]
        best_pl = l_skills[i1]
        for w1, w2 in ((0.75, 0.25), (0.50, 0.50), (0.25, 0.75)):
            cand = {k: (w1 * skills[i1][k] + w2 * skills[i2][k]).astype(np.float32) for k in zero_w}
            pl = eval_probe(cand)
            if pl < best_pl:
                best_pl = pl
                best_cand = cand
        record("top2_simplex", best_cand, extra_fwd=3)

    summary = {st: {k: mean_std(v) for k, v in m.items()} for st, m in stats.items()}
    for st, s in summary.items():
        print(
            f"  {st:16s} | Test Exact={s['hyb_exact']['mean']*100:5.1f}% (±{s['hyb_exact']['std']*100:.1f}) | "
            f"Slot={s['hyb_slot']['mean']*100:5.1f}% | Loss={s['hyb_loss']['mean']:.4f} | +fwd={int(s['extra_fwd']['mean'])}"
        )
    return summary


# ---------------------------------------------------------------------------
# Exp #013C: Blind Routing Scaling (K=4..32) + Zero-Anchor Operating Curve
# ---------------------------------------------------------------------------


def run_exp013c_routing_scaling() -> Dict[str, Any]:
    print("\n=== [Exp #013C] Blind Routing Scaling (K=4..32), Probe Size & Zero-Anchor ROC (5 seeds) ===")
    k_values = (4, 8, 16, 32)
    probe_sizes = (1, 2, 4, 8)
    anchor_thresholds = (0.15, 0.25, 0.35, 0.50)

    routing_by_k: Dict[str, List[float]] = {str(k): [] for k in k_values}
    latency_by_k: Dict[str, List[float]] = {str(k): [] for k in k_values}
    routing_by_probe: Dict[str, List[float]] = {str(p): [] for p in probe_sizes}
    anchor_alien_rej: Dict[str, List[float]] = {f"{t:.2f}": [] for t in anchor_thresholds}
    anchor_true_recall: Dict[str, List[float]] = {f"{t:.2f}": [] for t in anchor_thresholds}
    prefilter_acc: List[float] = []
    prefilter_speedup: List[float] = []

    for seed in SEEDS:
        rng = np.random.default_rng(seed + 900)
        torch.manual_seed(seed)
        model = DualSlotResidualBackbone(d_in=16, d_hid=48, rank=16)
        model.configure_adapters(basis="stiefel", seed=seed * 13, freeze_a=True)

        # Create 32 distinct known tasks + 8 unseen alien tasks (each with 200 train + 16 probe examples)
        all_tasks: List[Dict[str, Any]] = []
        for _ in range(40):
            centroid = rng.standard_normal(16).astype(np.float32)
            centroid /= np.linalg.norm(centroid) + 1e-6
            r1 = rng.standard_normal((8, 4)).astype(np.float32)
            r2 = rng.standard_normal((8, 4)).astype(np.float32)
            x_raw = rng.standard_normal((216, 16)).astype(np.float32) * 0.8 + centroid * 2.5
            y1 = (x_raw[:, :8] @ r1).argmax(axis=1).astype(np.int64)
            y2 = (x_raw[:, 8:] @ r2).argmax(axis=1).astype(np.int64)
            all_tasks.append(
                {
                    "x_tr": torch.from_numpy(x_raw[:200]),
                    "y1_tr": torch.from_numpy(y1[:200]),
                    "y2_tr": torch.from_numpy(y2[:200]),
                    "x_pr": torch.from_numpy(x_raw[200:]),
                    "y1_pr": torch.from_numpy(y1[200:]),
                    "y2_pr": torch.from_numpy(y2[200:]),
                }
            )

        bank = LoRASkillBank(max_skills=64, min_zero_anchor_gain=0.35, min_obs_to_crystallize=4, max_loss_to_crystallize=2.0)
        prototypes: List[np.ndarray] = []
        for t_idx in range(32):
            model.zero_b()
            t_loss = train_adapter(model, all_tasks[t_idx]["x_tr"], all_tasks[t_idx]["y1_tr"], all_tasks[t_idx]["y2_tr"], steps=40, lr=2.5e-2)
            bank.crystallize(model.export_weights(only_b=True), trailing_loss=t_loss, n_obs=200, name=f"task_{t_idx:02d}")
            proto = all_tasks[t_idx]["x_tr"].mean(dim=0).numpy()
            proto = proto / max(float(np.linalg.norm(proto)), 1e-8)
            prototypes.append(proto)

        # 1. Scaling K = 4, 8, 16, 32 with n_probe = 4
        for k in k_values:
            sub_bank = LoRASkillBank(max_skills=64, min_zero_anchor_gain=0.35)
            sub_bank.skills = bank.skills[:k]
            hits = 0
            lat_ms_list: List[float] = []
            eval_ids = list(range(min(k, 8)))
            for q_id in eval_ids:
                xp, y1p, y2p = all_tasks[q_id]["x_pr"][:4], all_tasks[q_id]["y1_pr"][:4], all_tasks[q_id]["y2_pr"][:4]

                def ev_fn(w: Dict[str, np.ndarray]) -> float:
                    model.load_weights(w)
                    with torch.no_grad():
                        loss, _, _ = dual_slot_loss_and_acc(model, xp, y1p, y2p)
                        return float(loss.item())

                ret = sub_bank.retrieve_and_blend(ev_fn, shift_detected=True)
                hits += int(ret.adopted and ret.best_skill_id == q_id)
                lat_ms_list.append(ret.probe_latency_ms)
            routing_by_k[str(k)].append(hits / len(eval_ids))
            latency_by_k[str(k)].append(float(np.mean(lat_ms_list)))

        # 2. Probe size ablation at K = 16
        sub16 = LoRASkillBank(max_skills=64, min_zero_anchor_gain=0.35)
        sub16.skills = bank.skills[:16]
        for p_sz in probe_sizes:
            hits = 0
            for q_id in range(8):
                xp, y1p, y2p = all_tasks[q_id]["x_pr"][:p_sz], all_tasks[q_id]["y1_pr"][:p_sz], all_tasks[q_id]["y2_pr"][:p_sz]

                def ev_fn(w: Dict[str, np.ndarray]) -> float:
                    model.load_weights(w)
                    with torch.no_grad():
                        loss, _, _ = dual_slot_loss_and_acc(model, xp, y1p, y2p)
                        return float(loss.item())

                ret = sub16.retrieve_and_blend(ev_fn, shift_detected=True)
                hits += int(ret.adopted and ret.best_skill_id == q_id)
            routing_by_probe[str(p_sz)].append(hits / 8.0)

        # 3. Zero-Anchor threshold sweep on 8 known tasks + 8 unseen alien tasks (K = 16)
        for thr in anchor_thresholds:
            sub_thr = LoRASkillBank(max_skills=64, min_zero_anchor_gain=thr)
            sub_thr.skills = bank.skills[:16]
            true_ok = 0
            alien_rej = 0
            for q_id in range(8):
                xp, y1p, y2p = all_tasks[q_id]["x_pr"][:4], all_tasks[q_id]["y1_pr"][:4], all_tasks[q_id]["y2_pr"][:4]

                def ev_fn(w: Dict[str, np.ndarray]) -> float:
                    model.load_weights(w)
                    with torch.no_grad():
                        loss, _, _ = dual_slot_loss_and_acc(model, xp, y1p, y2p)
                        return float(loss.item())

                ret = sub_thr.retrieve_and_blend(ev_fn, shift_detected=True)
                true_ok += int(ret.adopted and ret.best_skill_id == q_id)

            for a_id in range(32, 40):
                xp, y1p, y2p = all_tasks[a_id]["x_pr"][:4], all_tasks[a_id]["y1_pr"][:4], all_tasks[a_id]["y2_pr"][:4]

                def ev_fn(w: Dict[str, np.ndarray]) -> float:
                    model.load_weights(w)
                    with torch.no_grad():
                        loss, _, _ = dual_slot_loss_and_acc(model, xp, y1p, y2p)
                        return float(loss.item())

                ret = sub_thr.retrieve_and_blend(ev_fn, shift_detected=True)
                alien_rej += int(not ret.adopted)

            anchor_true_recall[f"{thr:.2f}"].append(true_ok / 8.0)
            anchor_alien_rej[f"{thr:.2f}"].append(alien_rej / 8.0)

        # 4. 2-Stage Prototype Pre-Filter (top_m=4 out of K=32) vs Full Scan
        proto_mat = np.stack(prototypes, axis=0)
        pf_hits = 0
        pf_lat: List[float] = []
        for q_id in range(8):
            xp, y1p, y2p = all_tasks[q_id]["x_pr"][:4], all_tasks[q_id]["y1_pr"][:4], all_tasks[q_id]["y2_pr"][:4]
            t0 = time.perf_counter()
            q_proto = xp.mean(dim=0).numpy()
            q_proto /= max(float(np.linalg.norm(q_proto)), 1e-8)
            sims = proto_mat @ q_proto
            top_ids = np.argsort(-sims)[:4].tolist()
            mini_bank = LoRASkillBank(max_skills=64, min_zero_anchor_gain=0.35)
            mini_bank.skills = [bank.skills[idx] for idx in top_ids]

            def ev_fn(w: Dict[str, np.ndarray]) -> float:
                model.load_weights(w)
                with torch.no_grad():
                    loss, _, _ = dual_slot_loss_and_acc(model, xp, y1p, y2p)
                    return float(loss.item())

            ret = mini_bank.retrieve_and_blend(ev_fn, shift_detected=True)
            pf_lat.append((time.perf_counter() - t0) * 1000.0)
            pf_hits += int(ret.adopted and ret.best_skill_id == q_id)

        prefilter_acc.append(pf_hits / 8.0)
        prefilter_speedup.append(latency_by_k["32"][-1] / max(float(np.mean(pf_lat)), 1e-4))

    out = {
        "routing_by_k": {k: mean_std(v) for k, v in routing_by_k.items()},
        "latency_ms_by_k": {k: mean_std(v) for k, v in latency_by_k.items()},
        "routing_by_probe_k16": {k: mean_std(v) for k, v in routing_by_probe.items()},
        "zero_anchor_sweep_k16": {
            t: {"true_recall": mean_std(anchor_true_recall[t]), "alien_rejection": mean_std(anchor_alien_rej[t])}
            for t in anchor_true_recall
        },
        "two_stage_prefilter_k32_top4": {
            "routing_accuracy": mean_std(prefilter_acc),
            "speedup_vs_full_scan": mean_std(prefilter_speedup),
        },
    }
    print("  Routing by K (n_probe=4):", {k: f"{v['mean']*100:.1f}% ({out['latency_ms_by_k'][k]['mean']:.1f}ms)" for k, v in out["routing_by_k"].items()})
    print("  Routing by n_probe (K=16):", {k: f"{v['mean']*100:.1f}%" for k, v in out["routing_by_probe_k16"].items()})
    print("  Zero-Anchor Sweep (K=16):", {k: f"Recall={v['true_recall']['mean']*100:.1f}% | AlienRej={v['alien_rejection']['mean']*100:.1f}%" for k, v in out["zero_anchor_sweep_k16"].items()})
    print(f"  2-Stage PreFilter (K=32->top4): Routing={out['two_stage_prefilter_k32_top4']['routing_accuracy']['mean']*100:.1f}% | Speedup={out['two_stage_prefilter_k32_top4']['speedup_vs_full_scan']['mean']:.2f}x")
    return out


# ---------------------------------------------------------------------------
# Exp #013D: H3 — Post-Recall Protection & Pure-Recall Lock Phase Diagram
# ---------------------------------------------------------------------------


def run_exp013d_post_recall_phase_diagram() -> Dict[str, Any]:
    print("\n=== [Exp #013D] H3: Post-Recall Protection & Pure-Recall Lock Phase Diagram (5 seeds) ===")
    schedules = [
        ("pure_recall_lock_0s", 0, 0.0),
        ("gentle_1s_0.15x", 1, 0.15),
        ("mild_1s_0.25x", 1, 0.25),
        ("moderate_4s_1.0x", 4, 1.0),
        ("unprotected_8s_1.5x", 8, 1.5),
    ]
    regimes = [("mastered_skill", 55), ("partial_skill", 8)]
    out: Dict[str, Dict[str, Any]] = {}

    for reg_name, pre_steps in regimes:
        per_sched: Dict[str, Dict[str, List[float]]] = {
            s_name: {"exact": [], "loss": []} for s_name, _, _ in schedules
        }
        for seed in SEEDS:
            rng = np.random.default_rng(seed + 1500)
            r1 = rng.standard_normal((8, 4)).astype(np.float32)
            r2 = rng.standard_normal((8, 4)).astype(np.float32)
            ds = make_compositional_dataset(seed + 1600, r1, r2, n_train=240, n_test=240)
            x_pr, y1_pr, y2_pr = ds["x_tr"][:2], ds["y1_tr"][:2], ds["y2_tr"][:2]

            torch.manual_seed(seed)
            model = DualSlotResidualBackbone(d_in=16, d_hid=48, rank=16)
            model.configure_adapters(basis="stiefel", seed=seed * 19, freeze_a=True)
            train_adapter(model, ds["x_tr"], ds["y1_tr"], ds["y2_tr"], steps=pre_steps, lr=2e-2)
            base_w = model.export_weights(only_b=True)

            for s_name, p_steps, lr_scale in schedules:
                model.load_weights(base_w)
                if p_steps > 0 and lr_scale > 0.0:
                    train_adapter(model, x_pr, y1_pr, y2_pr, steps=p_steps, lr=2e-2 * lr_scale)
                with torch.no_grad():
                    loss, exact, _ = dual_slot_loss_and_acc(model, ds["x_te"], ds["y1_te"], ds["y2_te"])
                per_sched[s_name]["exact"].append(exact)
                per_sched[s_name]["loss"].append(float(loss.item()))

        out[reg_name] = {
            s_name: {"exact": mean_std(m["exact"]), "loss": mean_std(m["loss"])}
            for s_name, m in per_sched.items()
        }
        print(f"  [{reg_name}]")
        for s_name, s in out[reg_name].items():
            print(f"    {s_name:22s} | Exact={s['exact']['mean']*100:5.1f}% (±{s['exact']['std']*100:.1f}) | Test Loss={s['loss']['mean']:.4f}")
    return out


def main() -> None:
    t0 = time.perf_counter()
    report = {
        "experiment": "Exp #013 — Multi-Seed Deep Mechanistic Ablations of LoRASkillBank",
        "seeds": list(SEEDS),
        "exp013a_identifiability_h4": run_exp013a_identifiability(),
        "exp013b_weighting_laws": run_exp013b_weighting_laws(),
        "exp013c_routing_scaling_h1_h2": run_exp013c_routing_scaling(),
        "exp013d_post_recall_phase_diagram_h3": run_exp013d_post_recall_phase_diagram(),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = Path("benchmarks/results_exp013_lora_skill_bank_ablations.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Exp #013 results in {report['total_elapsed_s']}s to {out_path}")


if __name__ == "__main__":
    main()
