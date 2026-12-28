"""Small Continual Reasoning Engine (Lazarus v2 Prototype).

Implements and unifies the 5 core scientific mechanisms deduced in
`notes/SSI_SMALL_REASONING_ENGINE_ANALYSIS.md` for a compact neural reasoning
engine capable of real-time weight adaptation, mid-game rule-shift recovery,
OOD generalization, and long-horizon plasticity:

1. Recurrent-Depth Latent Core (Huginn arXiv:2502.05171 / TRM arXiv:2510.04871):
   A shared compact reasoning block iterated K times in continuous latent space
   with prelude injection, trading dynamic compute depth for parameter count.
2. In-Place Fast Weights + Bi-Level Meta-Learning (TTT-E2E arXiv:2512.23675 /
   In-Place TTT arXiv:2604.06169):
   Repurposes the reasoning block's MLP down-projection and decision head with
   versioned, rollback-safe fast-weight deltas (RW-TTT arXiv:2605.28053),
   meta-initialized via bi-level inner/outer optimization so that a few gradient
   steps at test time rapidly master unseen out-of-distribution game rules.
3. Surprise-Gated Neuromodulation (Titans arXiv:2501.00663 / Yu & Dayan):
   Tracks an online running baseline of prediction surprise; an abrupt surprise
   spike (unannounced mid-game rule shift) opens the fast-weight forget gate
   alpha_t, boosts the online learning rate eta_t, and starts a clean regime
   working window (archiving the previous fast-weight snapshot for rollback).
4. Internal Value Function Critic V_phi(z) (Sutskever Nov 2025 thesis):
   Predicts expected action correctness directly from the refined latent state
   before external feedback arrives, enabling real-time self-monitoring and
   uncertainty calibration.
5. Long-Horizon Plasticity Hygiene (Dohare & Sutton, Nature 2024 / arXiv:2606.24752):
   Tracks dormant units, effective representation rank, and parameter norms, and
   provides Continual Backpropagation (selective reset of least-useful hidden
   units) + Shrink-and-Perturb to prevent irreversible loss of plasticity over
   dozens of sequential rule shifts.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Procedural Compositional Shifting-Rules Game Environment (OOD Arena)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuleSpec:
    """Parametric specification of a hidden compositional board-game rule.

    Board state: x = (x0, x1, x2, x3) with discrete tile values in {0..7} (4,096 boards).
    Winning action: y in {0, 1, 2, 3} (4 tactical moves; random chance = 25%).

    Rule families:
    - Train families (seen during pretraining / meta-training):
        * `weighted_arena`: 4-way argmax over linear tile combinations (suit/resource dominance).
        * `threshold_tactic`: conditional rule switching action based on tile threshold comparisons.
        * `pair_duel`: pairwise tile comparison deciding between 4 tactical responses.
    - Strictly held-out OOD families (NEVER seen during pretraining or meta-training!):
        * `ood_quadrant_shift`: compositional nonlinear interaction (sums & differences + cyclic shift).
        * `ood_parity_ambush`: parity-gated inversion rule (reverses dominance on odd/even trigger tile).
    """

    rule_id: str
    family: str
    params: Tuple[int, ...]
    is_ood_family: bool = False

    def evaluate(self, state: Sequence[int], n_actions: int = 4) -> int:
        x0, x1, x2, x3 = int(state[0]), int(state[1]), int(state[2]), int(state[3])
        xs = (x0, x1, x2, x3)
        p = self.params

        if self.family == "weighted_arena":
            # 4 action scores built from signed tile weights & small bias
            # p has 12 ints: for each action a in 0..3 -> (slot_i, slot_j, sign_j)
            scores = []
            for a in range(n_actions):
                si = p[3 * a] % 4
                sj = p[3 * a + 1] % 4
                sgn = 1 if p[3 * a + 2] >= 0 else -1
                bias = (p[3 * a + 2] % 3) - 1
                scores.append(2 * xs[si] + sgn * xs[sj] + bias)
            return int(max(range(n_actions), key=lambda a: (scores[a], -a)))

        if self.family == "threshold_tactic":
            # Two orthogonal threshold decisions -> 4 tactical quadrants -> permuted actions
            i, j, t1, t2 = p[0] % 4, p[1] % 4, p[2], p[3]
            perm = p[4:8]
            b1 = 1 if xs[i] >= t1 else 0
            b2 = 1 if xs[j] >= t2 else 0
            return int(perm[b1 * 2 + b2] % n_actions)

        if self.family == "pair_duel":
            # Compare (x_a + x_b) vs (x_c + x_d) and x_a vs x_c -> 4 outcomes -> permuted moves
            a, b, c, d = p[0] % 4, p[1] % 4, p[2] % 4, p[3] % 4
            perm = p[4:8]
            bit1 = 1 if (xs[a] + xs[b]) >= (xs[c] + xs[d]) else 0
            bit2 = 1 if xs[a] >= xs[c] else 0
            return int(perm[bit1 * 2 + bit2] % n_actions)

        if self.family == "ood_quadrant_shift":
            # Strictly OOD: difference vs sum threshold with nonlinear tile interaction & permutation
            a, b, c, d, th1, th2 = p[0] % 4, p[1] % 4, p[2] % 4, p[3] % 4, p[4], p[5]
            perm = p[6:10]
            bit1 = 1 if abs(xs[a] - xs[b]) >= th1 else 0
            bit2 = 1 if (xs[c] + xs[d]) >= th2 else 0
            return int(perm[bit1 * 2 + bit2] % n_actions)

        if self.family == "ood_parity_ambush":
            # Strictly OOD: parity of trigger tile inverts comparison rule
            trig, a, b, c = p[0] % 4, p[1] % 4, p[2] % 4, p[3] % 4
            perm = p[4:8]
            par = xs[trig] % 2
            dom = 1 if xs[a] > xs[b] else 0
            # Ambush: when trigger is odd, dominance reverses!
            eff = (1 - dom) if par == 1 else dom
            sec = 1 if xs[c] >= 4 else 0
            return int(perm[eff * 2 + sec] % n_actions)

        raise ValueError(f"Unknown rule family: {self.family}")


class ShiftingRulesArena:
    """Procedural generator of unseen compositional games & mid-game rule shifts."""

    def __init__(self, n_symbols: int = 8, n_actions: int = 4, seed: int = 42) -> None:
        self.n_symbols = n_symbols
        self.n_actions = n_actions
        self.rng = random.Random(seed)

    def sample_states(
        self,
        n: int,
        rng: Optional[random.Random] = None,
        exclude: Optional[set[Tuple[int, int, int, int]]] = None,
    ) -> List[Tuple[int, int, int, int]]:
        r = rng or self.rng
        seen = set(exclude) if exclude else set()
        out: List[Tuple[int, int, int, int]] = []
        attempts = 0
        while len(out) < n and attempts < n * 30:
            attempts += 1
            s = (
                r.randrange(self.n_symbols),
                r.randrange(self.n_symbols),
                r.randrange(self.n_symbols),
                r.randrange(self.n_symbols),
            )
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out

    def _rule_is_balanced(self, rule: RuleSpec) -> bool:
        """Ensure a procedural rule uses at least 3 of 4 actions (non-degenerate game)."""
        probe_rng = random.Random(hash(rule.rule_id) & 0xFFFFFFFF)
        states = self.sample_states(64, rng=probe_rng)
        counts = [0] * self.n_actions
        for s in states:
            counts[rule.evaluate(s, self.n_actions)] += 1
        active = sum(1 for c in counts if c >= 4)
        max_frac = max(counts) / 64.0
        return active >= 3 and max_frac <= 0.55

    def make_dataset(
        self,
        rule: RuleSpec,
        n_support: int = 24,
        n_query: int = 40,
        rng: Optional[random.Random] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return strictly disjoint (support_x, support_y, query_x, query_y) tensors."""
        r = rng or self.rng
        support_states = self.sample_states(n_support, rng=r)
        query_states = self.sample_states(n_query, rng=r, exclude=set(support_states))
        sx = torch.tensor(support_states, dtype=torch.long)
        sy = torch.tensor([rule.evaluate(s, self.n_actions) for s in support_states], dtype=torch.long)
        qx = torch.tensor(query_states, dtype=torch.long)
        qy = torch.tensor([rule.evaluate(s, self.n_actions) for s in query_states], dtype=torch.long)
        return sx, sy, qx, qy

    def generate_train_rules(self, n_rules: int = 150) -> List[RuleSpec]:
        families = ["weighted_arena", "threshold_tactic", "pair_duel"]
        rules: List[RuleSpec] = []
        used: set[Tuple[str, Tuple[int, ...]]] = set()
        attempts = 0
        while len(rules) < n_rules and attempts < n_rules * 30:
            attempts += 1
            fam = families[len(rules) % len(families)]
            if fam == "weighted_arena":
                params = tuple(
                    self.rng.choice([0, 1, 2, 3]) if k % 3 != 2 else self.rng.choice([-2, -1, 1, 2])
                    for k in range(12)
                )
            elif fam == "threshold_tactic":
                i, j = self.rng.sample([0, 1, 2, 3], 2)
                t1 = self.rng.choice([3, 4, 5])
                t2 = self.rng.choice([3, 4, 5])
                perm = list(range(self.n_actions))
                self.rng.shuffle(perm)
                params = (i, j, t1, t2, *perm)
            else:  # pair_duel
                slots = [0, 1, 2, 3]
                self.rng.shuffle(slots)
                perm = list(range(self.n_actions))
                self.rng.shuffle(perm)
                params = (*slots, *perm)

            key = (fam, params)
            if key in used:
                continue
            cand = RuleSpec(
                rule_id=f"train_{fam}_{len(rules):03d}",
                family=fam,
                params=params,
                is_ood_family=False,
            )
            if self._rule_is_balanced(cand):
                used.add(key)
                rules.append(cand)
        return rules

    def generate_ood_rules(self, train_rules: Sequence[RuleSpec], n_rules: int = 12) -> List[RuleSpec]:
        """Generate strictly unseen OOD rules (both unseen rule families and unseen compositions)."""
        train_keys = {(r.family, r.params) for r in train_rules}
        ood_fams = ["ood_quadrant_shift", "ood_parity_ambush", "threshold_tactic", "pair_duel"]
        rules: List[RuleSpec] = []
        attempts = 0
        while len(rules) < n_rules and attempts < n_rules * 40:
            attempts += 1
            fam = ood_fams[len(rules) % len(ood_fams)]
            if fam == "ood_quadrant_shift":
                slots = [0, 1, 2, 3]
                self.rng.shuffle(slots)
                th1 = self.rng.choice([2, 3])
                th2 = self.rng.choice([6, 7, 8])
                perm = list(range(self.n_actions))
                self.rng.shuffle(perm)
                params = (*slots, th1, th2, *perm)
            elif fam == "ood_parity_ambush":
                slots = [0, 1, 2, 3]
                self.rng.shuffle(slots)
                perm = list(range(self.n_actions))
                self.rng.shuffle(perm)
                params = (*slots, *perm)
            elif fam == "threshold_tactic":
                i, j = self.rng.sample([0, 1, 2, 3], 2)
                # Use OOD threshold values (2 or 6) not used in training (3,4,5)
                t1 = self.rng.choice([2, 6])
                t2 = self.rng.choice([2, 5])
                perm = list(range(self.n_actions))
                self.rng.shuffle(perm)
                params = (i, j, t1, t2, *perm)
            else:
                slots = [0, 1, 2, 3]
                self.rng.shuffle(slots)
                perm = list(range(self.n_actions))
                self.rng.shuffle(perm)
                params = (*slots, *perm)

            key = (fam, params)
            if key in train_keys:
                continue
            cand = RuleSpec(
                rule_id=f"ood_{fam}_{len(rules):02d}",
                family=fam,
                params=params,
                is_ood_family=(fam.startswith("ood_")),
            )
            if self._rule_is_balanced(cand):
                train_keys.add(key)
                rules.append(cand)
        return rules


# ---------------------------------------------------------------------------
# Compact Small Continual Reasoning Engine Architecture
# ---------------------------------------------------------------------------


@dataclass
class ReasoningEngineConfig:
    n_slots: int = 4
    n_symbols: int = 8
    n_actions: int = 4
    d_model: int = 64
    ffn_mult: int = 2
    recurrent_steps: int = 4  # K latent reasoning loops (Huginn / TRM style)
    in_place_ttt_lr: float = 0.20
    fast_forget_base: float = 0.015
    surprise_shift_z: float = 1.45
    surprise_min_loss: float = 1.15
    surprise_forget_boost: float = 0.85  # flush stale fast weights on detected rule shift
    surprise_lr_boost: float = 1.75
    shrink_factor: float = 0.992
    perturb_std: float = 0.005
    cbp_replace_rate: float = 0.06  # Continual Backprop dormant unit replacement rate


class InPlaceTTTLinear(nn.Module):
    """Linear layer with In-Place Fast-Weight Deltas (arXiv:2604.06169)
    and versioned RW-TTT snapshots/rollback (arXiv:2605.28053).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.fast_delta = nn.Parameter(torch.zeros(out_features, in_features), requires_grad=True)
        self.fast_bias = nn.Parameter(torch.zeros(out_features), requires_grad=True) if bias else None
        self.version: int = 0

    def forward(
        self,
        x: torch.Tensor,
        fast_delta_override: Optional[torch.Tensor] = None,
        fast_bias_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        df = self.fast_delta if fast_delta_override is None else fast_delta_override
        w_eff = self.weight + df
        if self.bias is not None:
            bf = self.fast_bias if fast_bias_override is None else fast_bias_override
            b_eff = self.bias + bf
        else:
            b_eff = None
        return F.linear(x, w_eff, b_eff)

    @torch.no_grad()
    def decay_fast_weights(self, forget_rate: float) -> None:
        keep = max(0.0, min(1.0, 1.0 - forget_rate))
        self.fast_delta.mul_(keep)
        if self.fast_bias is not None:
            self.fast_bias.mul_(keep)
        self.version += 1

    @torch.no_grad()
    def reset_fast_weights(self) -> None:
        self.fast_delta.zero_()
        if self.fast_bias is not None:
            self.fast_bias.zero_()
        self.version += 1

    def snapshot_fast(self) -> Dict[str, torch.Tensor | int]:
        return {
            "fast_delta": self.fast_delta.detach().clone(),
            "fast_bias": self.fast_bias.detach().clone() if self.fast_bias is not None else torch.empty(0),
            "version": self.version,
        }

    @torch.no_grad()
    def restore_fast(self, snap: Dict[str, torch.Tensor | int]) -> None:
        self.fast_delta.copy_(snap["fast_delta"])  # type: ignore[arg-type]
        if self.fast_bias is not None and isinstance(snap["fast_bias"], torch.Tensor) and snap["fast_bias"].numel() > 0:
            self.fast_bias.copy_(snap["fast_bias"])
        self.version = int(snap["version"])


class RecurrentReasoningBlock(nn.Module):
    """Shared recurrent latent reasoning block (Huginn / TRM style) with In-Place TTT MLP."""

    def __init__(self, d_model: int, ffn_mult: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        hidden = d_model * ffn_mult
        self.norm1 = nn.LayerNorm(d_model)
        self.fc_up = nn.Linear(d_model * 2, hidden)
        self.fc_gate = nn.Linear(d_model * 2, hidden)
        self.fc_down = InPlaceTTTLinear(hidden, d_model, bias=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.register_buffer("unit_utility", torch.ones(hidden))

    def forward(
        self,
        z: torch.Tensor,
        x_prelude: torch.Tensor,
        fast_override: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        track_utility: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_in = torch.cat([self.norm1(z), x_prelude], dim=-1)
        act = F.silu(self.fc_up(h_in)) * torch.sigmoid(self.fc_gate(h_in))
        if track_utility:
            with torch.no_grad():
                mag = act.abs().mean(dim=0)
                self.unit_utility.mul_(0.95).add_(mag, alpha=0.05)
        if fast_override is not None:
            delta = self.fc_down(act, fast_delta_override=fast_override[0], fast_bias_override=fast_override[1])
        else:
            delta = self.fc_down(act)
        z_next = self.norm2(z + delta)
        return z_next, act


class SmallContinualReasoningEngine(nn.Module):
    """Compact neural reasoning engine unifying all 5 continual reasoning pillars."""

    def __init__(self, cfg: Optional[ReasoningEngineConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or ReasoningEngineConfig()
        d = self.cfg.d_model

        self.slot_embs = nn.ModuleList(
            [nn.Embedding(self.cfg.n_symbols, d // 2) for _ in range(self.cfg.n_slots)]
        )
        # Also provide normalized numeric + parity scalar channels for crisp compositional inductive bias
        extra_feats = self.cfg.n_slots * 2  # normalized value + parity per slot
        self.prelude_proj = nn.Sequential(
            nn.Linear((d // 2) * self.cfg.n_slots + extra_feats, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        self.core = RecurrentReasoningBlock(d, ffn_mult=self.cfg.ffn_mult)
        self.action_head = InPlaceTTTLinear(d, self.cfg.n_actions, bias=True)

        # Internal Value Function Critic V_phi(z, entropy, max_prob, margin) -> P(correct)
        self.value_critic = nn.Sequential(
            nn.Linear(d + 3, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # Online surprise monitor & regime working memory
        self.ema_surprise: float = 0.0
        self.ema_surprise_var: float = 0.25
        self.surprise_steps: int = 0
        self.high_surprise_streak: int = 0
        self.shift_events: int = 0
        self.regime_id: int = 0
        self.regime_buffer_x: List[torch.Tensor] = []
        self.regime_buffer_y: List[torch.Tensor] = []
        self.archived_snapshots: List[Dict[str, object]] = []
        self._last_hidden_act: Optional[torch.Tensor] = None

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        fast = sum(
            p.numel()
            for n, p in self.named_parameters()
            if "fast_delta" in n or "fast_bias" in n
        )
        return {
            "total_params": total,
            "slow_params": total - fast,
            "fast_params": fast,
        }

    def fast_layers(self) -> List[InPlaceTTTLinear]:
        return [self.core.fc_down, self.action_head]

    def encode_prelude(self, states: torch.Tensor) -> torch.Tensor:
        parts = [emb(states[:, i]) for i, emb in enumerate(self.slot_embs)]
        f_norm = (states.float() / max(self.cfg.n_symbols - 1, 1)) * 2.0 - 1.0
        f_par = (states % 2).float() * 2.0 - 1.0
        return self.prelude_proj(torch.cat(parts + [f_norm, f_par], dim=-1))

    def forward_with_fast_override(
        self,
        states: torch.Tensor,
        fast_params: Optional[Dict[str, torch.Tensor]] = None,
        recurrent_steps: Optional[int] = None,
        track_utility: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k_steps = self.cfg.recurrent_steps if recurrent_steps is None else recurrent_steps
        x_pre = self.encode_prelude(states)
        z = x_pre

        core_ov = None
        head_ov = None
        if fast_params is not None:
            core_ov = (fast_params["core_delta"], fast_params["core_bias"])
            head_ov = (fast_params["head_delta"], fast_params["head_bias"])

        last_act = None
        for _ in range(k_steps):
            z, last_act = self.core(z, x_pre, fast_override=core_ov, track_utility=track_utility)
        self._last_hidden_act = last_act.detach() if last_act is not None else None

        if head_ov is not None:
            logits = self.action_head(z, fast_delta_override=head_ov[0], fast_bias_override=head_ov[1])
        else:
            logits = self.action_head(z)

        probs = F.softmax(logits.detach(), dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1, keepdim=True) / math.log(
            self.cfg.n_actions
        )
        top2 = probs.topk(2, dim=-1).values
        max_prob = top2[:, 0:1]
        margin = top2[:, 0:1] - top2[:, 1:2]
        v_in = torch.cat([z.detach(), entropy, max_prob, margin], dim=-1)
        val_prob = torch.sigmoid(self.value_critic(v_in)).squeeze(-1)
        return logits, z, val_prob

    def forward(
        self,
        states: torch.Tensor,
        recurrent_steps: Optional[int] = None,
    ) -> torch.Tensor:
        logits, _, _ = self.forward_with_fast_override(states, recurrent_steps=recurrent_steps)
        return logits

    def _init_functional_fast_params(self, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "core_delta": torch.zeros_like(self.core.fc_down.fast_delta, device=device, requires_grad=True),
            "core_bias": torch.zeros_like(self.core.fc_down.fast_bias, device=device, requires_grad=True),
            "head_delta": torch.zeros_like(self.action_head.fast_delta, device=device, requires_grad=True),
            "head_bias": torch.zeros_like(self.action_head.fast_bias, device=device, requires_grad=True),
        }

    def bilevel_meta_train_step(
        self,
        task_batch: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        outer_optimizer: torch.optim.Optimizer,
        inner_steps: int = 5,
        inner_lr: float = 0.25,
        second_order: bool = True,
    ) -> Dict[str, float]:
        """Bi-Level TTT-E2E Meta-Training Step (differentiating outer loss through inner TTT)."""
        self.train()
        outer_optimizer.zero_grad()

        device = self.action_head.weight.device
        total_query_loss = torch.tensor(0.0, device=device)
        total_value_loss = torch.tensor(0.0, device=device)
        pre_accs: List[float] = []
        post_accs: List[float] = []

        for sx, sy, qx, qy in task_batch:
            fast = self._init_functional_fast_params(device)

            pre_logits, _, pre_val = self.forward_with_fast_override(qx, fast_params=fast)
            pre_correct = (pre_logits.detach().argmax(dim=-1) == qy).float()
            pre_accs.append(float(pre_correct.mean().item()))
            pre_val_loss = F.binary_cross_entropy(pre_val.clamp(1e-5, 1.0 - 1e-5), pre_correct)

            for _ in range(inner_steps):
                s_logits, _, _ = self.forward_with_fast_override(sx, fast_params=fast)
                s_loss = F.cross_entropy(s_logits, sy)
                grads = torch.autograd.grad(
                    s_loss,
                    list(fast.values()),
                    create_graph=second_order,
                )
                fast = {
                    k: v - inner_lr * g.clamp(-5.0, 5.0)
                    for (k, v), g in zip(fast.items(), grads)
                }

            q_logits, _, q_val_prob = self.forward_with_fast_override(qx, fast_params=fast)
            q_loss = F.cross_entropy(q_logits, qy)
            q_correct = (q_logits.detach().argmax(dim=-1) == qy).float()
            post_val_loss = F.binary_cross_entropy(q_val_prob.clamp(1e-5, 1.0 - 1e-5), q_correct)

            total_query_loss = total_query_loss + q_loss
            total_value_loss = total_value_loss + 0.5 * (pre_val_loss + post_val_loss)
            post_accs.append(float(q_correct.mean().item()))

        n = float(max(len(task_batch), 1))
        loss = (total_query_loss / n) + 1.0 * (total_value_loss / n)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.5)
        outer_optimizer.step()

        return {
            "outer_query_loss": round(float((total_query_loss / n).item()), 4),
            "value_bce_loss": round(float((total_value_loss / n).item()), 4),
            "pre_ttt_acc": round(sum(pre_accs) / n, 4),
            "post_ttt_acc": round(sum(post_accs) / n, 4),
        }

    # -----------------------------------------------------------------------
    # Online Real-Time Learning, Surprise Neuromodulation & Versioned Rollback
    # -----------------------------------------------------------------------

    def reset_online_state(self) -> None:
        for layer in self.fast_layers():
            layer.reset_fast_weights()
        self.ema_surprise = 0.0
        self.ema_surprise_var = 0.25
        self.surprise_steps = 0
        self.high_surprise_streak = 0
        self.shift_events = 0
        self.regime_id = 0
        self.regime_buffer_x.clear()
        self.regime_buffer_y.clear()
        self.archived_snapshots.clear()

    def snapshot_fast_state(self) -> Dict[str, object]:
        return {
            "layers": [layer.snapshot_fast() for layer in self.fast_layers()],
            "ema_surprise": self.ema_surprise,
            "ema_surprise_var": self.ema_surprise_var,
            "surprise_steps": self.surprise_steps,
            "high_surprise_streak": self.high_surprise_streak,
            "shift_events": self.shift_events,
            "regime_id": self.regime_id,
            "regime_buffer_x": [t.clone() for t in self.regime_buffer_x],
            "regime_buffer_y": [t.clone() for t in self.regime_buffer_y],
        }

    @torch.no_grad()
    def restore_fast_state(self, snap: Dict[str, object]) -> None:
        layer_snaps: List[Dict[str, torch.Tensor | int]] = snap["layers"]  # type: ignore[assignment]
        for layer, ls in zip(self.fast_layers(), layer_snaps):
            layer.restore_fast(ls)
        self.ema_surprise = float(snap["ema_surprise"])  # type: ignore[arg-type]
        self.ema_surprise_var = float(snap["ema_surprise_var"])  # type: ignore[arg-type]
        self.surprise_steps = int(snap["surprise_steps"])  # type: ignore[arg-type]
        self.high_surprise_streak = int(snap.get("high_surprise_streak", 0))  # type: ignore[arg-type]
        self.shift_events = int(snap["shift_events"])  # type: ignore[arg-type]
        self.regime_id = int(snap["regime_id"])  # type: ignore[arg-type]
        self.regime_buffer_x = [t.clone() for t in snap["regime_buffer_x"]]  # type: ignore[union-attr]
        self.regime_buffer_y = [t.clone() for t in snap["regime_buffer_y"]]  # type: ignore[union-attr]

    def online_interact_and_learn(
        self,
        obs_x: torch.Tensor,
        true_y: torch.Tensor,
        n_grad_steps: int = 4,
        max_regime_window: int = 32,
        use_surprise_gate: bool = True,
        update_slow_weights: bool = False,
        calibrate_value_online: bool = True,
        lr_override: Optional[float] = None,
    ) -> Dict[str, float | bool | int]:
        """Single online game round: predict -> observe feedback -> hysteresis surprise-gate -> TTT."""
        self.eval()
        logits_before, _, val_pred = self.forward_with_fast_override(obs_x)
        with torch.no_grad():
            inst_surprise = float(F.cross_entropy(logits_before, true_y).item())
            correct_vec = (logits_before.argmax(dim=-1) == true_y).float()
            was_correct = float(correct_vec.mean().item())
            val_score = float(val_pred.mean().item())

        # Lightweight online calibration of decoupled Internal Value Critic V_phi (0 interference!)
        if calibrate_value_online:
            val_loss = F.binary_cross_entropy(val_pred.clamp(1e-5, 1.0 - 1e-5), correct_vec)
            v_params = list(self.value_critic.parameters())
            v_grads = torch.autograd.grad(val_loss, v_params, allow_unused=True)
            with torch.no_grad():
                for p, g in zip(v_params, v_grads):
                    if g is not None:
                        p.add_(g.clamp(-2.0, 2.0), alpha=-0.04)

        # Hysteresis Surprise-Gated Neuromodulation:
        # Triggers immediately on extreme surprise spikes (z > 2.4 & loss > 1.7),
        # OR after 2 consecutive elevated-surprise rounds (prevents single-round false positives!).
        shift_detected = False
        z_surp = 0.0
        if self.surprise_steps >= 5:
            std = math.sqrt(max(self.ema_surprise_var, 0.04))
            z_surp = (inst_surprise - self.ema_surprise) / std
            elevated = (z_surp > self.cfg.surprise_shift_z) and (inst_surprise > self.cfg.surprise_min_loss)
            extreme = (z_surp > 2.4) and (inst_surprise > 1.75)
            if elevated:
                self.high_surprise_streak += 1
            else:
                self.high_surprise_streak = 0

            if use_surprise_gate and (extreme or self.high_surprise_streak >= 2):
                shift_detected = True
                self.shift_events += 1
                self.high_surprise_streak = 0
                self.archived_snapshots.append(self.snapshot_fast_state())
                for layer in self.fast_layers():
                    layer.decay_fast_weights(self.cfg.surprise_forget_boost)
                self.regime_id += 1
                # Keep the previous elevated round if this was a 2-strike detection!
                prev_x = self.regime_buffer_x[-1:] if (not extreme and self.regime_buffer_x) else []
                prev_y = self.regime_buffer_y[-1:] if (not extreme and self.regime_buffer_y) else []
                self.regime_buffer_x = prev_x
                self.regime_buffer_y = prev_y
                self.ema_surprise = inst_surprise
                self.ema_surprise_var = 0.35

        if not shift_detected:
            if self.surprise_steps == 0:
                self.ema_surprise = inst_surprise
                self.ema_surprise_var = 0.25
            else:
                diff = inst_surprise - self.ema_surprise
                self.ema_surprise = 0.78 * self.ema_surprise + 0.22 * inst_surprise
                self.ema_surprise_var = 0.78 * self.ema_surprise_var + 0.22 * (diff * diff)
        self.surprise_steps += 1

        self.regime_buffer_x.append(obs_x.detach().clone())
        self.regime_buffer_y.append(true_y.detach().clone())
        if len(self.regime_buffer_x) > max_regime_window:
            self.regime_buffer_x = self.regime_buffer_x[-max_regime_window:]
            self.regime_buffer_y = self.regime_buffer_y[-max_regime_window:]

        train_x = torch.cat(self.regime_buffer_x, dim=0)
        train_y = torch.cat(self.regime_buffer_y, dim=0)

        base_lr = self.cfg.in_place_ttt_lr if lr_override is None else lr_override
        eff_lr = base_lr * (self.cfg.surprise_lr_boost if shift_detected else 1.0)
        steps = n_grad_steps * 2 if shift_detected else n_grad_steps

        if update_slow_weights:
            target_params = [p for p in self.parameters() if p.requires_grad]
        else:
            target_params = []
            for layer in self.fast_layers():
                target_params.append(layer.fast_delta)
                if layer.fast_bias is not None:
                    target_params.append(layer.fast_bias)

        if not update_slow_weights and not shift_detected and self.cfg.fast_forget_base > 0:
            for layer in self.fast_layers():
                layer.decay_fast_weights(self.cfg.fast_forget_base)

        loss_after = inst_surprise
        for _ in range(steps):
            logits, _, _ = self.forward_with_fast_override(train_x, track_utility=True)
            loss = F.cross_entropy(logits, train_y)
            grads = torch.autograd.grad(loss, target_params, allow_unused=True)
            with torch.no_grad():
                for p, g in zip(target_params, grads):
                    if g is not None:
                        p.add_(g.clamp(-5.0, 5.0), alpha=-eff_lr)
            loss_after = float(loss.item())

        for layer in self.fast_layers():
            layer.version += 1

        return {
            "instant_surprise": round(inst_surprise, 4),
            "surprise_z": round(z_surp, 3),
            "shift_detected": shift_detected,
            "regime_id": self.regime_id,
            "was_correct": bool(was_correct >= 0.5),
            "value_pred": round(val_score, 4),
            "loss_after_ttt": round(loss_after, 4),
            "effective_lr": round(eff_lr, 4),
        }

    # -----------------------------------------------------------------------
    # Long-Horizon Plasticity Diagnostics & Hygiene (Nature 2024 / 2606.24752)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def plasticity_diagnostics(self, probe_states: torch.Tensor) -> Dict[str, float]:
        self.eval()
        _ = self.forward(probe_states)
        act = self._last_hidden_act
        if act is None:
            dormant_ratio = 0.0
            eff_rank_proxy = 0.0
        else:
            mean_act = act.abs().mean(dim=0)
            threshold = 0.08 * max(float(mean_act.mean().item()), 1e-6)
            dormant_ratio = float((mean_act < threshold).float().mean().item())
            centered = act - act.mean(dim=0, keepdim=True)
            s = torch.linalg.svdvals(centered)
            p = (s / s.sum().clamp_min(1e-8)).clamp_min(1e-8)
            eff_rank_proxy = float(torch.exp(-(p * torch.log(p)).sum()).item())

        slow_norm = float(
            math.sqrt(
                sum(
                    float(p.detach().pow(2).sum().item())
                    for n, p in self.named_parameters()
                    if "fast_" not in n
                )
            )
        )
        return {
            "dormant_unit_ratio": round(dormant_ratio, 4),
            "effective_rank": round(eff_rank_proxy, 2),
            "slow_weight_norm": round(slow_norm, 3),
        }

    @torch.no_grad()
    def apply_plasticity_hygiene(
        self,
        shrink_factor: Optional[float] = None,
        perturb_std: Optional[float] = None,
        cbp_replace_rate: Optional[float] = None,
    ) -> int:
        """Apply Shrink-and-Perturb + Continual Backpropagation (Dohare & Sutton, Nature 2024)."""
        sf = self.cfg.shrink_factor if shrink_factor is None else shrink_factor
        ps = self.cfg.perturb_std if perturb_std is None else perturb_std
        rate = self.cfg.cbp_replace_rate if cbp_replace_rate is None else cbp_replace_rate

        for module in [self.core.fc_up, self.core.fc_gate, self.core.fc_down, self.action_head]:
            module.weight.mul_(sf).add_(torch.randn_like(module.weight) * ps)

        util = self.core.unit_utility
        n_hidden = util.numel()
        n_replace = max(1, int(round(n_hidden * rate)))
        _, least_used_idx = torch.topk(util, k=n_replace, largest=False)

        fan_in = self.core.fc_up.in_features
        bound = 1.0 / math.sqrt(fan_in)
        self.core.fc_up.weight[least_used_idx].uniform_(-bound, bound)
        self.core.fc_gate.weight[least_used_idx].uniform_(-bound, bound)
        if self.core.fc_up.bias is not None:
            self.core.fc_up.bias[least_used_idx].zero_()
        if self.core.fc_gate.bias is not None:
            self.core.fc_gate.bias[least_used_idx].zero_()
        self.core.fc_down.weight[:, least_used_idx].zero_()
        self.core.fc_down.fast_delta[:, least_used_idx].zero_()
        self.core.unit_utility[least_used_idx] = util.median().item()
        return int(n_replace)


# ---------------------------------------------------------------------------
# Frozen In-Context / Retrieval Baseline (Trap #1 Control!)
# ---------------------------------------------------------------------------


class InContextFrozenBaseline(nn.Module):
    """Frozen-weight baseline storing recent (state, action) episodes in a context buffer
    with latent-similarity retrieval — WITHOUT ever updating any neural weights!
    """

    def __init__(self, pretrained_backbone: SmallContinualReasoningEngine) -> None:
        super().__init__()
        self.backbone = copy.deepcopy(pretrained_backbone)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.reset_online_state()
        self.context_x: List[torch.Tensor] = []
        self.context_y: List[torch.Tensor] = []

    def reset_context(self) -> None:
        self.context_x.clear()
        self.context_y.clear()

    def observe(self, x: torch.Tensor, y: torch.Tensor, max_window: int = 32) -> None:
        self.context_x.append(x.detach().clone())
        self.context_y.append(y.detach().clone())
        if len(self.context_x) > max_window:
            self.context_x = self.context_x[-max_window:]
            self.context_y = self.context_y[-max_window:]

    @torch.no_grad()
    def predict(self, query_x: torch.Tensor, temperature: float = 0.20) -> torch.Tensor:
        self.backbone.eval()
        base_logits, q_z, _ = self.backbone.forward_with_fast_override(query_x)
        base_probs = F.softmax(base_logits, dim=-1)
        if not self.context_x:
            return base_logits.argmax(dim=-1)

        ctx_x = torch.cat(self.context_x, dim=0)
        ctx_y = torch.cat(self.context_y, dim=0)
        _, ctx_z, _ = self.backbone.forward_with_fast_override(ctx_x)

        qn = F.normalize(q_z, dim=-1)
        kn = F.normalize(ctx_z, dim=-1)
        sim = (qn @ kn.T) / max(temperature, 1e-4)
        attn = F.softmax(sim, dim=-1)

        one_hot = F.one_hot(ctx_y, num_classes=self.backbone.cfg.n_actions).float()
        ret_probs = attn @ one_hot
        combined = 0.25 * base_probs + 0.75 * ret_probs
        return combined.argmax(dim=-1)
