"""Lazarus v3 — Novel Continual Reasoning Mechanisms.

Implements the 3 original mechanisms designed in
`notes/GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md` to solve the exact
unsolved blind spots of 2024-2026 global SOTA and Project Lazarus Exp #008:

Invention #1 — Mechanistic OOD Value Probe (`MechanisticValueProbe`) +
               Active Epistemic Experimentation (`select_most_informative_boards`):
    Replaces raw-latent MLP value critics (which overfit ID geometry, plateauing
    at AUROC 0.631 in Exp #008C) with 11 strictly domain-invariant mechanistic
    signatures (predictive geometry, multi-perturbation latent jitter consistency,
    support-manifold epistemic distance, parametric-vs-episodic coherence,
    fast-vs-slow logit energy ratio, and recurrent trajectory velocity).
    Drives Active Epistemic Probing to select the most informative candidate
    boards to test next when discovering an unseen OOD game rule.

Invention #2 — Surprise-Indexed Fast-Weight Skill Bank (`FastWeightSkillBank`):
    Automatically crystallizes mastered in-place fast-weight deltas (~34 KB/skill)
    with cosine-similarity deduplication, and upon unannounced regime shifts
    performs zero-label forward-probe evaluation over all archived skills PLUS
    a clean-slate zero-delta anchor (Delta_W_0 = 0), initializing fast weights
    via monotonic loss-gated Boltzmann Compositional Blending.
    Enables: (a) 1-shot regime recall (A -> B -> C -> A), (b) positive hybrid
    transfer on mutated rules (A'), and (c) zero negative transfer on alien rules.

Invention #3 — Spectral-Bounded Step-Gated Latent Recursion (`SpectralStepGatedCore`)
               + Value-Guided Adaptive Halting (`ValueGuidedAdaptiveHalting`)
               + `DeepTwoHopRuleArena`:
    Solves the Exp #008B Depth-Conditioning Paradox (where unbounded shared fast
    weights amplified perturbations like (I + Delta_W)^K) via:
      - 1/sqrt(K) residual damping,
      - differentiable Frobenius/spectral norm cap rho on Delta_W_fast,
      - learned per-step fast-weight gates gamma_k in (0, 1) and step embeddings,
      - deep supervision across intermediate thought steps for anytime validity,
      - Value-Guided Adaptive Halting exiting early on easy/converged boards
        while allocating full K=4 depth on hard/2-hop compositional rules.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .continual_reasoning_engine import (
    InPlaceTTTLinear,
    ReasoningEngineConfig,
    RuleSpec,
    ShiftingRulesArena,
)


# ---------------------------------------------------------------------------
# Deep 2-Hop Compositional OOD Arena + Hybrid Rule Mutation Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeepRuleSpec(RuleSpec):
    """Extends `RuleSpec` with genuinely 2-hop compositional pointer-routing rules.

    Standard 1-hop families (`weighted_arena`, `threshold_tactic`, `pair_duel`,
    `ood_quadrant_shift`, `ood_parity_ambush`) delegate directly to `RuleSpec`.

    New 2-hop compositional families (requiring intermediate latent routing before
    applying the tactical decision):
    - Train 2-hop families:
        * `two_hop_pointer_thresh`: Hop 1 computes hidden index `ptr = (xs[a] + offset) % 4`
          and fetches `v = xs[ptr]`. Hop 2 compares `v` against `xs[b]` and `xs[c]` vs `th`.
        * `two_hop_swap_duel`: Hop 1 conditionally swaps `(xs[a], xs[b])` if `xs[c] >= t1`.
          Hop 2 compares transformed slots against `xs[d]` and threshold `t2`.
    - Strictly held-out OOD 2-hop families (NEVER seen during meta-training):
        * `ood_two_hop_indirect_parity`: Hop 1 computes `ptr = (xs[a] + xs[b]) % 4`,
          fetches `v = xs[ptr]`. Hop 2 combines `(v >= xs[c])` with parity `((v + xs[d]) % 2)`.
        * `ood_two_hop_cascade_routing`: 2-step pointer chain!
          `ptr1 = (xs[a] + shift1) % 4`, `ptr2 = (xs[ptr1] + xs[b]) % 4`,
          then compares `xs[ptr2] >= th` and `xs[ptr1] >= xs[c]`.
    """

    def evaluate(self, state: Sequence[int], n_actions: int = 4) -> int:
        if not (self.family.startswith("two_hop_") or self.family.startswith("ood_two_hop_")):
            return super().evaluate(state, n_actions=n_actions)

        xs = [int(state[0]), int(state[1]), int(state[2]), int(state[3])]
        p = self.params

        if self.family == "two_hop_pointer_thresh":
            a, b, c, offset, th = p[0] % 4, p[1] % 4, p[2] % 4, p[3], p[4]
            perm = p[5:9]
            ptr = (xs[a] + offset) % 4
            v = xs[ptr]
            bit1 = 1 if v >= xs[b] else 0
            bit2 = 1 if xs[c] >= th else 0
            return int(perm[bit1 * 2 + bit2] % n_actions)

        if self.family == "two_hop_swap_duel":
            a, b, c, d, t1, t2 = p[0] % 4, p[1] % 4, p[2] % 4, p[3] % 4, p[4], p[5]
            perm = p[6:10]
            tx = list(xs)
            if tx[c] >= t1:
                tx[a], tx[b] = tx[b], tx[a]
            bit1 = 1 if tx[a] >= tx[d] else 0
            bit2 = 1 if (tx[b] + tx[c]) >= t2 else 0
            return int(perm[bit1 * 2 + bit2] % n_actions)

        if self.family == "ood_two_hop_indirect_parity":
            a, b, c, d = p[0] % 4, p[1] % 4, p[2] % 4, p[3] % 4
            perm = p[4:8]
            ptr = (xs[a] + xs[b]) % 4
            v = xs[ptr]
            bit1 = 1 if v >= xs[c] else 0
            bit2 = (v + xs[d]) % 2
            return int(perm[bit1 * 2 + bit2] % n_actions)

        if self.family == "ood_two_hop_cascade_routing":
            a, b, c, shift1, th = p[0] % 4, p[1] % 4, p[2] % 4, p[3], p[4]
            perm = p[5:9]
            ptr1 = (xs[a] + shift1) % 4
            ptr2 = (xs[ptr1] + xs[b]) % 4
            bit1 = 1 if xs[ptr2] >= th else 0
            bit2 = 1 if xs[ptr1] >= xs[c] else 0
            return int(perm[bit1 * 2 + bit2] % n_actions)

        raise ValueError(f"Unknown deep rule family: {self.family}")


class DeepTwoHopRuleArena(ShiftingRulesArena):
    """Generates both standard 1-hop rules, deep 2-hop rules, and controlled rule mutations."""

    def generate_deep_train_rules(self, n_rules: int = 160) -> List[DeepRuleSpec]:
        families = ["two_hop_pointer_thresh", "two_hop_swap_duel"]
        rules: List[DeepRuleSpec] = []
        used: set[Tuple[str, Tuple[int, ...]]] = set()
        attempts = 0
        while len(rules) < n_rules and attempts < n_rules * 40:
            attempts += 1
            fam = families[len(rules) % len(families)]
            slots = [0, 1, 2, 3]
            self.rng.shuffle(slots)
            perm = list(range(self.n_actions))
            self.rng.shuffle(perm)
            if fam == "two_hop_pointer_thresh":
                offset = self.rng.choice([0, 1, 2, 3])
                th = self.rng.choice([3, 4, 5])
                params = (slots[0], slots[1], slots[2], offset, th, *perm)
            else:
                t1 = self.rng.choice([3, 4, 5])
                t2 = self.rng.choice([6, 7, 8])
                params = (*slots, t1, t2, *perm)

            key = (fam, params)
            if key in used:
                continue
            cand = DeepRuleSpec(
                rule_id=f"deep_train_{fam}_{len(rules):03d}",
                family=fam,
                params=params,
                is_ood_family=False,
            )
            if self._rule_is_balanced(cand):
                used.add(key)
                rules.append(cand)
        return rules

    def generate_deep_ood_rules(
        self,
        train_rules: Sequence[RuleSpec],
        n_rules: int = 12,
    ) -> List[DeepRuleSpec]:
        train_keys = {(r.family, r.params) for r in train_rules}
        ood_fams = ["ood_two_hop_indirect_parity", "ood_two_hop_cascade_routing"]
        rules: List[DeepRuleSpec] = []
        attempts = 0
        while len(rules) < n_rules and attempts < n_rules * 50:
            attempts += 1
            fam = ood_fams[len(rules) % len(ood_fams)]
            slots = [0, 1, 2, 3]
            self.rng.shuffle(slots)
            perm = list(range(self.n_actions))
            self.rng.shuffle(perm)
            if fam == "ood_two_hop_indirect_parity":
                params = (*slots, *perm)
            else:
                shift1 = self.rng.choice([0, 1, 2, 3])
                th = self.rng.choice([3, 4, 5])
                params = (slots[0], slots[1], slots[2], shift1, th, *perm)

            key = (fam, params)
            if key in train_keys:
                continue
            cand = DeepRuleSpec(
                rule_id=f"deep_ood_{fam}_{len(rules):02d}",
                family=fam,
                params=params,
                is_ood_family=True,
            )
            if self._rule_is_balanced(cand):
                train_keys.add(key)
                rules.append(cand)
        return rules

    def mutate_rule_hybrid(self, base_rule: RuleSpec, suffix: str = "mut") -> RuleSpec:
        """Create a partially mutated hybrid rule A' sharing 50-75% structure with A.

        Used to test positive compositional transfer in `FastWeightSkillBank` without
        exact identity match (e.g., shifting a threshold or swapping 2 of 4 actions).
        """
        p = list(base_rule.params)
        fam = base_rule.family
        if fam == "ood_quadrant_shift":
            # Shift threshold 1 or 2 by +-1 (changes ~25-35% of board decisions, keeps quadrant geometry)
            p[4] = 3 if p[4] <= 2 else 2
            p[5] = 7 if p[5] != 7 else 6
        elif fam == "threshold_tactic":
            # Shift first threshold by +-1 and keep same action mapping
            p[2] = p[2] + 1 if p[2] <= 3 else p[2] - 1
        elif fam in {"ood_parity_ambush", "pair_duel"}:
            # Swap 2 of the 4 permuted actions (50% identical policy, 50% swapped)
            p[4], p[5] = p[5], p[4]
        elif fam == "ood_two_hop_indirect_parity":
            p[4], p[5] = p[5], p[4]
        elif fam == "ood_two_hop_cascade_routing":
            p[4] = 4 if p[4] != 4 else 3
        else:
            # Swap last two action outputs if possible
            if len(p) >= 2:
                p[-1], p[-2] = p[-2], p[-1]

        cls = DeepRuleSpec if isinstance(base_rule, DeepRuleSpec) else RuleSpec
        return cls(
            rule_id=f"{base_rule.rule_id}_{suffix}",
            family=base_rule.family,
            params=tuple(p),
            is_ood_family=base_rule.is_ood_family,
        )

    def make_alien_orthogonal_rule(self, avoid_rules: Sequence[RuleSpec], idx: int = 0) -> RuleSpec:
        """Generate a strictly orthogonal alien rule with low agreement (<35%) with avoid_rules."""
        probe_states = self.sample_states(96, rng=random.Random(777 + idx))
        best_cand: Optional[RuleSpec] = None
        best_max_agree = 1.0

        for attempt in range(80):
            fam = "ood_parity_ambush" if (idx + attempt) % 2 == 0 else "ood_quadrant_shift"
            slots = [0, 1, 2, 3]
            self.rng.shuffle(slots)
            perm = list(range(self.n_actions))
            self.rng.shuffle(perm)
            if fam == "ood_quadrant_shift":
                params = (*slots, self.rng.choice([2, 3]), self.rng.choice([6, 7, 8]), *perm)
            else:
                params = (*slots, *perm)
            cand = RuleSpec(
                rule_id=f"alien_rule_{idx:02d}_{attempt}",
                family=fam,
                params=params,
                is_ood_family=True,
            )
            if not self._rule_is_balanced(cand):
                continue
            cand_y = [cand.evaluate(s, self.n_actions) for s in probe_states]
            max_agree = 0.0
            for ar in avoid_rules:
                ar_y = [ar.evaluate(s, self.n_actions) for s in probe_states]
                agree = sum(1 for a, b in zip(cand_y, ar_y) if a == b) / len(probe_states)
                if agree > max_agree:
                    max_agree = agree
            if max_agree < best_max_agree:
                best_max_agree = max_agree
                best_cand = cand
            if max_agree <= 0.30:
                break

        assert best_cand is not None
        return best_cand


# ---------------------------------------------------------------------------
# Invention #1: Mechanistic OOD Value Probe (11 Domain-Invariant Signatures)
# ---------------------------------------------------------------------------


MECHANISTIC_FEATURE_DIM = 11


class MechanisticValueProbe(nn.Module):
    """Domain-invariant OOD reliability estimator using purely mechanistic signals.

    Takes ZERO raw latent `z` coordinates (eliminating ID-geometry overfitting)
    and instead scores 11 domain-invariant geometric/mechanistic features:
      0. norm_entropy:       H(p) / ln(A)
      1. top2_margin:        p_(1) - p_(2)
      2. max_prob:           p_(1)
      3. jitter_agreement:   fraction of latent-jittered passes matching argmax(p)
      4. jitter_kl:          mean KL(p || p_jitter) clamped to [0, 2] / 2
      5. fast_energy_ratio:  ||logits_fast||_2 / (||logits_slow||_2 + ||logits_fast||_2 + eps)
      6. fast_norm_scaled:   tanh(||Delta_W_fast||_F / 4.0)
      7. traj_tv:            0.5 * ||p^(K) - p^(K-1)||_1 (thought trajectory velocity)
      8. traj_agree:         1.0 if argmax(p^(K)) == argmax(p^(K-1)) else 0.0
      9. regime_maturity:    log1p(n_regime_obs) / 4.0
     10. episodic_coherence: similarity-weighted episodic agreement with predicted action
                             (0.25 uniform prior when buffer is empty).
    """

    def __init__(self, hidden_dim: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(MECHANISTIC_FEATURE_DIM, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Initialize bias slightly negative-neutral (~0.45 prob) to avoid cold-start overconfidence
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, mech_features: torch.Tensor) -> torch.Tensor:
        """Return calibrated P(correct) in (0, 1) from [B, 11] mechanistic features."""
        return torch.sigmoid(self.net(mech_features)).squeeze(-1)


# ---------------------------------------------------------------------------
# Invention #2: Surprise-Indexed Fast-Weight Skill Bank (~34 KB / skill)
# ---------------------------------------------------------------------------


@dataclass
class ArchivedFastSkill:
    """Compact crystallized fast-weight skill (~34 KB FP32)."""

    skill_id: int
    fast_params: Dict[str, torch.Tensor]
    flat_unit_vec: torch.Tensor
    source_regime_id: int
    crystallized_loss: float
    n_obs: int
    memory_bytes: int
    recall_count: int = 0


class FastWeightSkillBank:
    """Surprise-indexed library of compact fast-weight deltas with Boltzmann blending.

    Key properties:
    - Zero task/rule labels required at test time.
    - Deduplicates redundant skills via cosine similarity in fast-weight space.
    - Always includes the clean-slate Zero-Delta Anchor (Delta_W_0 = 0) during
      retrieval to guarantee zero negative transfer on totally alien OOD rules.
    - Computes Boltzmann Compositional Blend Delta_W_init = sum_m pi_m Delta_W_m
      and only activates when it strictly improves probe loss over the zero anchor.
    """

    def __init__(
        self,
        max_skills: int = 32,
        boltzmann_beta: float = 4.5,
        dedup_cosine_threshold: float = 0.92,
        min_zero_anchor_gain: float = 0.08,
        min_obs_to_crystallize: int = 8,
        max_loss_to_crystallize: float = 1.05,
    ) -> None:
        self.max_skills = max_skills
        self.boltzmann_beta = boltzmann_beta
        self.dedup_cosine_threshold = dedup_cosine_threshold
        self.min_zero_anchor_gain = min_zero_anchor_gain
        self.min_obs_to_crystallize = min_obs_to_crystallize
        self.max_loss_to_crystallize = max_loss_to_crystallize
        self.skills: List[ArchivedFastSkill] = []
        self._next_id: int = 0

    def __len__(self) -> int:
        return len(self.skills)

    @staticmethod
    def _flatten_fast(fast_params: Dict[str, torch.Tensor]) -> torch.Tensor:
        parts = [fast_params[k].detach().reshape(-1).float() for k in sorted(fast_params.keys())]
        vec = torch.cat(parts, dim=0)
        return vec / vec.norm().clamp_min(1e-8)

    @staticmethod
    def _fast_memory_bytes(fast_params: Dict[str, torch.Tensor]) -> int:
        return sum(t.numel() * t.element_size() for t in fast_params.values())

    def total_memory_kb(self) -> float:
        return round(sum(s.memory_bytes for s in self.skills) / 1024.0, 2)

    def clear(self) -> None:
        self.skills.clear()
        self._next_id = 0

    @torch.no_grad()
    def crystallize(
        self,
        fast_params: Dict[str, torch.Tensor],
        source_regime_id: int,
        trailing_loss: float,
        n_obs: int,
    ) -> Optional[ArchivedFastSkill]:
        """Archive a mastered fast-weight delta into the compact skill bank."""
        if n_obs < self.min_obs_to_crystallize or trailing_loss > self.max_loss_to_crystallize:
            return None

        cloned = {k: v.detach().clone() for k, v in fast_params.items()}
        norm_val = math.sqrt(sum(float(v.pow(2).sum().item()) for v in cloned.values()))
        if norm_val < 1e-4:
            return None

        flat_u = self._flatten_fast(cloned)

        # Deduplicate / EMA-merge if nearly identical skill already exists
        for sk in self.skills:
            cos_sim = float(torch.dot(flat_u, sk.flat_unit_vec).item())
            if cos_sim >= self.dedup_cosine_threshold:
                for k in sk.fast_params:
                    sk.fast_params[k].mul_(0.5).add_(cloned[k], alpha=0.5)
                sk.flat_unit_vec = self._flatten_fast(sk.fast_params)
                sk.crystallized_loss = min(sk.crystallized_loss, trailing_loss)
                sk.n_obs = max(sk.n_obs, n_obs)
                return sk

        skill = ArchivedFastSkill(
            skill_id=self._next_id,
            fast_params=cloned,
            flat_unit_vec=flat_u,
            source_regime_id=source_regime_id,
            crystallized_loss=trailing_loss,
            n_obs=n_obs,
            memory_bytes=self._fast_memory_bytes(cloned),
        )
        self._next_id += 1
        self.skills.append(skill)

        # Capacity guard: evict least-recalled / highest-loss oldest skill
        if len(self.skills) > self.max_skills:
            evict_idx = min(
                range(len(self.skills)),
                key=lambda i: (self.skills[i].recall_count, -self.skills[i].crystallized_loss, i),
            )
            self.skills.pop(evict_idx)

        return skill

    @torch.no_grad()
    def retrieve_and_blend(
        self,
        engine: "LazarusV3Engine",
        probe_x: torch.Tensor,
        probe_y: torch.Tensor,
    ) -> Dict[str, object]:
        """Evaluate all archived skills + Zero-Delta Anchor on probe boards and return blend.

        Returns a dict containing:
          - `adopted`: bool (True if a banked skill/blend beat the zero anchor)
          - `mode`: `"clean_slate_zero_anchor"` | `"one_shot_recall"` | `"boltzmann_blend"`
          - `blended_fast`: Dict[str, Tensor] (the resulting fast-weight initialization)
          - `zero_loss`: float
          - `blend_loss`: float
          - `best_skill_loss`: float
          - `best_skill_id`: int (-1 if none)
          - `weights`: List[float] (pi_0 for zero anchor, pi_1..M for skills)
          - `probe_latency_ms`: float
        """
        t0 = time.perf_counter()
        zero_fast = engine.zero_fast_dict()
        logits_zero, _, _ = engine.forward_v3(
            probe_x, fast_params=zero_fast, use_adaptive_halting=False, compute_probe=False
        )
        zero_loss = float(F.cross_entropy(logits_zero, probe_y).item())

        if not self.skills:
            return {
                "adopted": False,
                "mode": "clean_slate_zero_anchor",
                "blended_fast": zero_fast,
                "zero_loss": round(zero_loss, 4),
                "blend_loss": round(zero_loss, 4),
                "best_skill_loss": round(zero_loss, 4),
                "best_skill_id": -1,
                "weights": [1.0],
                "probe_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        losses: List[float] = [zero_loss]
        for sk in self.skills:
            lg, _, _ = engine.forward_v3(
                probe_x, fast_params=sk.fast_params, use_adaptive_halting=False, compute_probe=False
            )
            losses.append(float(F.cross_entropy(lg, probe_y).item()))

        skill_losses = losses[1:]
        best_rel_idx = min(range(len(skill_losses)), key=lambda i: skill_losses[i])
        best_skill_loss = skill_losses[best_rel_idx]
        best_skill = self.skills[best_rel_idx]

        # Anti-negative-transfer gate: if NO skill clearly outperforms clean-slate Delta_W_0
        if best_skill_loss >= zero_loss - self.min_zero_anchor_gain:
            return {
                "adopted": False,
                "mode": "clean_slate_zero_anchor",
                "blended_fast": zero_fast,
                "zero_loss": round(zero_loss, 4),
                "blend_loss": round(zero_loss, 4),
                "best_skill_loss": round(best_skill_loss, 4),
                "best_skill_id": best_skill.skill_id,
                "weights": [1.0] + [0.0] * len(self.skills),
                "probe_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        # Boltzmann compositional weights pi_m = softmax(-beta * loss_m)
        loss_tensor = torch.tensor(losses, dtype=torch.float32)
        shifted = -self.boltzmann_beta * (loss_tensor - loss_tensor.min())
        weights_t = F.softmax(shifted, dim=0)
        weights = [float(w) for w in weights_t.tolist()]

        blended: Dict[str, torch.Tensor] = {k: torch.zeros_like(v) for k, v in zero_fast.items()}
        for idx, sk in enumerate(self.skills):
            w = weights[idx + 1]
            if w > 1e-5:
                for k in blended:
                    blended[k].add_(sk.fast_params[k], alpha=w)

        lg_blend, _, _ = engine.forward_v3(
            probe_x, fast_params=blended, use_adaptive_halting=False, compute_probe=False
        )
        blend_loss = float(F.cross_entropy(lg_blend, probe_y).item())

        # Monotonic safeguard: if sharp single best skill beats blend on probe, snap to it;
        # otherwise keep the richer compositional Boltzmann blend!
        if best_skill_loss + 0.02 < blend_loss:
            chosen = {k: v.clone() for k, v in best_skill.fast_params.items()}
            chosen_loss = best_skill_loss
            mode = "one_shot_recall"
            best_skill.recall_count += 1
        else:
            chosen = blended
            chosen_loss = blend_loss
            top_w = max(weights[1:])
            mode = "one_shot_recall" if top_w >= 0.85 else "boltzmann_blend"
            best_skill.recall_count += 1

        return {
            "adopted": True,
            "mode": mode,
            "blended_fast": chosen,
            "zero_loss": round(zero_loss, 4),
            "blend_loss": round(chosen_loss, 4),
            "best_skill_loss": round(best_skill_loss, 4),
            "best_skill_id": best_skill.skill_id,
            "weights": [round(w, 4) for w in weights],
            "probe_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }


# ---------------------------------------------------------------------------
# Invention #3: Spectral-Bounded Step-Gated Recurrent Core
# ---------------------------------------------------------------------------


def _spectral_frobenius_cap(delta: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Smooth differentiable Frobenius norm cap preventing (I + Delta_W)^K explosion."""
    if max_norm <= 0.0:
        return delta
    norm = torch.sqrt(delta.pow(2).sum() + 1e-12)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return delta * scale


class SpectralStepGatedCore(nn.Module):
    """Shared recurrent latent block with 1/sqrt(K) damping, spectral cap, and step gates.

    Solves the Depth-Conditioning Paradox identified in Exp #008B:
    - Applies 1/sqrt(K_max) residual scaling so recurrent trajectories stay contracted.
    - Applies differentiable Frobenius cap rho to fast-weight deltas at every step.
    - Learns per-step fast-weight gates gamma_k in (0, 1) + step embeddings so early
      iterations compute invariant intermediate routing (e.g., 2-hop pointers) while
      deeper iterations apply rule-specific fast weights cleanly.
    """

    def __init__(
        self,
        d_model: int,
        ffn_mult: int = 2,
        max_steps: int = 4,
        fast_norm_cap: float = 3.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_steps = max_steps
        self.fast_norm_cap = fast_norm_cap
        hidden = d_model * ffn_mult

        self.norm1 = nn.LayerNorm(d_model)
        self.step_emb = nn.Embedding(max_steps, d_model)
        nn.init.normal_(self.step_emb.weight, mean=0.0, std=0.05)

        self.fc_up = nn.Linear(d_model * 2, hidden)
        self.fc_gate = nn.Linear(d_model * 2, hidden)
        self.fc_down = InPlaceTTTLinear(hidden, d_model, bias=True)
        self.norm2 = nn.LayerNorm(d_model)

        # Learned per-step fast-weight gates gamma_k = sigmoid(logit_k)
        # Named `step_gate_logits` (without `fast_` prefix) so outer meta-optimizer trains them!
        init_gammas = torch.linspace(-0.2, 1.4, steps=max_steps) if max_steps > 1 else torch.tensor([1.4])
        self.step_gate_logits = nn.Parameter(init_gammas)
        # Learned per-step residual scale gates (centered near 1.0)
        self.step_res_scale = nn.Parameter(torch.ones(max_steps))
        self.register_buffer("unit_utility", torch.ones(hidden))

    def step_gammas(self) -> List[float]:
        return [round(float(v), 4) for v in torch.sigmoid(self.step_gate_logits).detach().tolist()]

    def forward_step(
        self,
        z: torch.Tensor,
        x_prelude: torch.Tensor,
        step_idx: int,
        total_steps: int,
        fast_override: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        track_utility: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s_idx = min(step_idx, self.max_steps - 1)
        step_vec = self.step_emb.weight[s_idx].unsqueeze(0)
        z_in = self.norm1(z + step_vec)
        h_in = torch.cat([z_in, x_prelude], dim=-1)
        act = F.silu(self.fc_up(h_in)) * torch.sigmoid(self.fc_gate(h_in))

        if track_utility:
            with torch.no_grad():
                mag = act.abs().mean(dim=0)
                self.unit_utility.mul_(0.95).add_(mag, alpha=0.05)

        gamma_k = torch.sigmoid(self.step_gate_logits[s_idx])
        if fast_override is not None:
            fd_capped = _spectral_frobenius_cap(fast_override[0], self.fast_norm_cap) * gamma_k
            fb_capped = _spectral_frobenius_cap(fast_override[1], self.fast_norm_cap * 0.5) * gamma_k
        else:
            fd_capped = _spectral_frobenius_cap(self.fc_down.fast_delta, self.fast_norm_cap) * gamma_k
            fb_capped = (
                _spectral_frobenius_cap(self.fc_down.fast_bias, self.fast_norm_cap * 0.5) * gamma_k
                if self.fc_down.fast_bias is not None
                else None
            )

        delta = self.fc_down(act, fast_delta_override=fd_capped, fast_bias_override=fb_capped)
        damping = 1.0 / math.sqrt(float(max(total_steps, 1)))
        res_gain = torch.clamp(self.step_res_scale[s_idx], 0.25, 2.5)
        z_next = self.norm2(z + (damping * res_gain) * delta)
        return z_next, act


# ---------------------------------------------------------------------------
# Unified Lazarus v3 Engine
# ---------------------------------------------------------------------------


@dataclass
class LazarusV3Config(ReasoningEngineConfig):
    max_recurrent_steps: int = 4
    in_place_ttt_lr: float = 0.26
    fast_norm_cap: float = 6.5
    head_norm_cap: float = 4.5
    deep_supervision_weight: float = 0.20
    # Invention #1: Mechanistic probe & jitter settings
    jitter_samples: int = 6
    jitter_noise_scale: float = 0.22
    # Invention #3: Value-Guided Adaptive Halting settings (O(1) fast trajectory gate)
    enable_adaptive_halting: bool = True
    halt_min_steps: int = 2
    halt_value_threshold: float = 0.72
    halt_margin_threshold: float = 0.42
    halt_entropy_threshold: float = 0.48
    halt_tv_threshold: float = 0.08
    # Invention #2: Fast-Weight Skill Bank settings
    enable_skill_bank: bool = True
    skill_bank_beta: float = 4.5
    skill_bank_min_gain: float = 0.08


class LazarusV3Engine(nn.Module):
    """Unified Project Lazarus v3 Continual Reasoning Engine.

    Integrates:
      - Invention #1: `MechanisticValueProbe` + Active Epistemic Experimentation
      - Invention #2: `FastWeightSkillBank` with Boltzmann Compositional Blending
      - Invention #3: `SpectralStepGatedCore` + `ValueGuidedAdaptiveHalting`
      - Plus Lazarus v2 foundations: Bi-Level TTT-E2E, Hysteresis Surprise Gate,
        Versioned RW-TTT Rollback, and Continual Backprop Plasticity Hygiene.
    """

    def __init__(self, cfg: Optional[LazarusV3Config] = None) -> None:
        super().__init__()
        self.cfg = cfg or LazarusV3Config()
        d = self.cfg.d_model

        self.slot_embs = nn.ModuleList(
            [nn.Embedding(self.cfg.n_symbols, d // 2) for _ in range(self.cfg.n_slots)]
        )
        extra_feats = self.cfg.n_slots * 2  # normalized numeric + parity per slot
        self.prelude_proj = nn.Sequential(
            nn.Linear((d // 2) * self.cfg.n_slots + extra_feats, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # Invention #3: Spectral-Bounded Step-Gated Recurrent Core
        self.core = SpectralStepGatedCore(
            d_model=d,
            ffn_mult=self.cfg.ffn_mult,
            max_steps=self.cfg.max_recurrent_steps,
            fast_norm_cap=self.cfg.fast_norm_cap,
        )
        self.action_head = InPlaceTTTLinear(d, self.cfg.n_actions, bias=True)

        # Invention #1: Domain-Invariant Mechanistic OOD Value Probe
        self.mech_probe = MechanisticValueProbe(hidden_dim=24)

        # Invention #2: Surprise-Indexed Fast-Weight Skill Bank
        self.skill_bank = FastWeightSkillBank(
            boltzmann_beta=self.cfg.skill_bank_beta,
            min_zero_anchor_gain=self.cfg.skill_bank_min_gain,
        )

        # Online neuromodulation & episodic regime buffer
        self.ema_surprise: float = 0.0
        self.ema_surprise_var: float = 0.25
        self.surprise_steps: int = 0
        self.high_surprise_streak: int = 0
        self.shift_events: int = 0
        self.regime_id: int = 0
        self.regime_rounds: int = 0
        self.regime_buffer_x: List[torch.Tensor] = []
        self.regime_buffer_y: List[torch.Tensor] = []
        self.regime_surprises: List[float] = []
        self._last_hidden_act: Optional[torch.Tensor] = None
        self.last_skill_retrieval: Optional[Dict[str, object]] = None
        self.archived_snapshots: List[Dict[str, object]] = []

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        fast = sum(
            p.numel()
            for n, p in self.named_parameters()
            if "fast_delta" in n or "fast_bias" in n
        )
        probe = sum(p.numel() for p in self.mech_probe.parameters())
        return {
            "total_params": total,
            "slow_params": total - fast,
            "fast_params": fast,
            "mech_probe_params": probe,
            "fast_skill_bytes": fast * 4,
        }

    def fast_layers(self) -> List[InPlaceTTTLinear]:
        return [self.core.fc_down, self.action_head]

    def current_fast_dict(self) -> Dict[str, torch.Tensor]:
        assert self.core.fc_down.fast_bias is not None and self.action_head.fast_bias is not None
        return {
            "core_delta": self.core.fc_down.fast_delta.detach().clone(),
            "core_bias": self.core.fc_down.fast_bias.detach().clone(),
            "head_delta": self.action_head.fast_delta.detach().clone(),
            "head_bias": self.action_head.fast_bias.detach().clone(),
        }

    def zero_fast_dict(self, requires_grad: bool = False) -> Dict[str, torch.Tensor]:
        dev = self.action_head.weight.device
        assert self.core.fc_down.fast_bias is not None and self.action_head.fast_bias is not None
        return {
            "core_delta": torch.zeros_like(self.core.fc_down.fast_delta, device=dev, requires_grad=requires_grad),
            "core_bias": torch.zeros_like(self.core.fc_down.fast_bias, device=dev, requires_grad=requires_grad),
            "head_delta": torch.zeros_like(self.action_head.fast_delta, device=dev, requires_grad=requires_grad),
            "head_bias": torch.zeros_like(self.action_head.fast_bias, device=dev, requires_grad=requires_grad),
        }

    @torch.no_grad()
    def load_fast_dict(self, fast_dict: Dict[str, torch.Tensor]) -> None:
        self.core.fc_down.fast_delta.copy_(fast_dict["core_delta"])
        if self.core.fc_down.fast_bias is not None:
            self.core.fc_down.fast_bias.copy_(fast_dict["core_bias"])
        self.action_head.fast_delta.copy_(fast_dict["head_delta"])
        if self.action_head.fast_bias is not None:
            self.action_head.fast_bias.copy_(fast_dict["head_bias"])
        for layer in self.fast_layers():
            layer.version += 1

    def encode_prelude(self, states: torch.Tensor) -> torch.Tensor:
        parts = [emb(states[:, i]) for i, emb in enumerate(self.slot_embs)]
        f_norm = (states.float() / max(self.cfg.n_symbols - 1, 1)) * 2.0 - 1.0
        f_par = (states % 2).float() * 2.0 - 1.0
        return self.prelude_proj(torch.cat(parts + [f_norm, f_par], dim=-1))

    def _head_forward(
        self,
        z: torch.Tensor,
        fast_params: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute total logits decomposed into (logits, logits_slow, logits_fast)."""
        logits_slow = F.linear(z, self.action_head.weight, self.action_head.bias)
        if fast_params is not None:
            hd = _spectral_frobenius_cap(fast_params["head_delta"], self.cfg.head_norm_cap)
            hb = _spectral_frobenius_cap(fast_params["head_bias"], self.cfg.head_norm_cap * 0.5)
        else:
            hd = _spectral_frobenius_cap(self.action_head.fast_delta, self.cfg.head_norm_cap)
            hb = (
                _spectral_frobenius_cap(self.action_head.fast_bias, self.cfg.head_norm_cap * 0.5)
                if self.action_head.fast_bias is not None
                else None
            )
        logits_fast = F.linear(z, hd, hb)
        return logits_slow + logits_fast, logits_slow, logits_fast

    @torch.no_grad()
    def extract_mechanistic_features(
        self,
        z: torch.Tensor,
        x_pre: torch.Tensor,
        logits: torch.Tensor,
        logits_slow: torch.Tensor,
        logits_fast: torch.Tensor,
        prev_probs: Optional[torch.Tensor] = None,
        fast_params: Optional[Dict[str, torch.Tensor]] = None,
        support_x: Optional[torch.Tensor] = None,
        support_y: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the 11 strictly domain-invariant mechanistic reliability features."""
        bsz, d = z.shape
        n_act = self.cfg.n_actions
        probs = F.softmax(logits, dim=-1)
        pred_act = probs.argmax(dim=-1)

        # 0-2: Predictive probability geometry
        norm_entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1, keepdim=True) / math.log(n_act)
        top2 = probs.topk(2, dim=-1).values
        max_prob = top2[:, 0:1]
        margin = top2[:, 0:1] - top2[:, 1:2]

        # 3-4: Multi-perturbation latent jitter consistency (deterministic local generator)
        m = self.cfg.jitter_samples
        rms = z.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(0.1)
        # Deterministic seed offset from batch shape for reproducible evaluation
        gen = torch.Generator(device=z.device)
        gen.manual_seed(1337 + bsz)
        noise = torch.randn((m, bsz, d), generator=gen, device=z.device, dtype=z.dtype)
        z_jit = z.unsqueeze(0) + noise * (rms.unsqueeze(0) * self.cfg.jitter_noise_scale)
        lg_jit, _, _ = self._head_forward(z_jit.reshape(m * bsz, d), fast_params=fast_params)
        p_jit = F.softmax(lg_jit.reshape(m, bsz, n_act), dim=-1)
        pred_jit = p_jit.argmax(dim=-1)  # [m, B]
        jitter_agree = (pred_jit == pred_act.unsqueeze(0)).float().mean(dim=0, keepdim=True).T  # [B, 1]
        # Mean KL(p || p_jit) scaled to [0, 1]
        p_exp = probs.unsqueeze(0).clamp_min(1e-7)
        kl_jit = (p_exp * (torch.log(p_exp) - torch.log(p_jit.clamp_min(1e-7)))).sum(dim=-1).mean(dim=0)
        jitter_kl = (kl_jit.clamp(0.0, 2.0) / 2.0).unsqueeze(-1)

        # 5-6: Fast-vs-slow logit energy ratio & fast-weight Frobenius norm
        slow_e = logits_slow.norm(dim=-1, keepdim=True)
        fast_e = logits_fast.norm(dim=-1, keepdim=True)
        fast_energy_ratio = fast_e / (slow_e + fast_e + 1e-6)

        if fast_params is not None:
            fnorm = math.sqrt(
                float(
                    fast_params["core_delta"].pow(2).sum().item()
                    + fast_params["head_delta"].pow(2).sum().item()
                )
            )
        else:
            fnorm = math.sqrt(
                float(
                    self.core.fc_down.fast_delta.pow(2).sum().item()
                    + self.action_head.fast_delta.pow(2).sum().item()
                )
            )
        fast_norm_scaled = torch.full((bsz, 1), math.tanh(fnorm / 4.0), device=z.device, dtype=z.dtype)

        # 7-8: Recurrent thought trajectory convergence
        if prev_probs is not None:
            traj_tv = (0.5 * (probs - prev_probs).abs().sum(dim=-1, keepdim=True)).clamp(0.0, 1.0)
            traj_agree = (probs.argmax(dim=-1) == prev_probs.argmax(dim=-1)).float().unsqueeze(-1)
        else:
            traj_tv = torch.zeros((bsz, 1), device=z.device, dtype=z.dtype)
            traj_agree = torch.ones((bsz, 1), device=z.device, dtype=z.dtype)

        # 9-10: Regime maturity & parametric-vs-episodic coherence (zero query labels!)
        if support_x is None and self.regime_buffer_x:
            support_x = torch.cat(self.regime_buffer_x, dim=0)
            support_y = torch.cat(self.regime_buffer_y, dim=0)

        if support_x is not None and support_y is not None and support_x.shape[0] > 0:
            n_obs = support_x.shape[0]
            maturity = torch.full((bsz, 1), min(math.log1p(n_obs) / 4.0, 1.25), device=z.device, dtype=z.dtype)
            sup_pre = self.encode_prelude(support_x)
            q_u = F.normalize(x_pre, dim=-1)
            s_u = F.normalize(sup_pre, dim=-1)
            sim = q_u @ s_u.T  # [B, N_sup]
            attn = F.softmax(sim * 6.0, dim=-1)  # [B, N_sup]
            y_oh = F.one_hot(support_y, num_classes=n_act).float()  # [N_sup, A]
            epi_probs = attn @ y_oh  # [B, A]
            # How strongly does episodic nearest-neighbor memory endorse the parametric argmax?
            epi_coherence = epi_probs.gather(1, pred_act.unsqueeze(-1))
        else:
            maturity = torch.zeros((bsz, 1), device=z.device, dtype=z.dtype)
            epi_coherence = torch.full((bsz, 1), 1.0 / n_act, device=z.device, dtype=z.dtype)

        return torch.cat(
            [
                norm_entropy,
                margin,
                max_prob,
                jitter_agree,
                jitter_kl,
                fast_energy_ratio,
                fast_norm_scaled,
                traj_tv,
                traj_agree,
                maturity,
                epi_coherence,
            ],
            dim=-1,
        )

    def forward_v3(
        self,
        states: torch.Tensor,
        fast_params: Optional[Dict[str, torch.Tensor]] = None,
        recurrent_steps: Optional[int] = None,
        use_adaptive_halting: bool = False,
        track_utility: bool = False,
        support_x: Optional[torch.Tensor] = None,
        support_y: Optional[torch.Tensor] = None,
        return_trajectory: bool = False,
        compute_probe: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        """Forward pass with spectral step-gated recursion, O(1) adaptive halting, and probe.

        When `use_adaptive_halting=True` (inference):
        - Intermediate steps use an O(1) convergence gate (entropy + top-2 margin +
          trajectory Total Variation stability + action agreement) with ZERO redundant
          jitter/episodic overhead inside the loop — achieving real wall-clock speedups!
        - The full 11-feature `MechanisticValueProbe` runs ONCE at the final halted state
          (only when `compute_probe=True`), preserving full OOD calibration.
        """
        k_max = self.cfg.max_recurrent_steps if recurrent_steps is None else recurrent_steps
        x_pre = self.encode_prelude(states)
        z = x_pre
        bsz = states.shape[0]
        device = states.device
        inv_log_a = 1.0 / math.log(self.cfg.n_actions)

        core_ov = None
        if fast_params is not None:
            core_ov = (fast_params["core_delta"], fast_params["core_bias"])

        step_logits_list: List[torch.Tensor] = []
        prev_probs: Optional[torch.Tensor] = None
        exit_prev_probs = torch.zeros((bsz, self.cfg.n_actions), device=device, dtype=x_pre.dtype)
        has_exit_prev = False

        halting_active = use_adaptive_halting and (not self.training) and (k_max > 1)
        halted = torch.zeros(bsz, dtype=torch.bool, device=device)
        steps_used = torch.full((bsz,), k_max, dtype=torch.long, device=device)
        final_logits = torch.zeros((bsz, self.cfg.n_actions), device=device, dtype=x_pre.dtype)
        final_slow = torch.zeros((bsz, self.cfg.n_actions), device=device, dtype=x_pre.dtype)
        final_fast = torch.zeros((bsz, self.cfg.n_actions), device=device, dtype=x_pre.dtype)
        final_z = torch.zeros_like(z)
        final_val = torch.zeros(bsz, device=device, dtype=x_pre.dtype)
        final_mech = torch.zeros((bsz, MECHANISTIC_FEATURE_DIM), device=device, dtype=x_pre.dtype)

        last_act: Optional[torch.Tensor] = None
        last_logits: Optional[torch.Tensor] = None
        last_logits_slow: Optional[torch.Tensor] = None
        last_logits_fast: Optional[torch.Tensor] = None

        for step_idx in range(k_max):
            if halting_active and bool(halted.all().item()):
                break

            if halting_active and bool(halted.any().item()):
                active_idx = (~halted).nonzero(as_tuple=False).squeeze(-1)
                z_sub, _ = self.core.forward_step(
                    z[active_idx],
                    x_pre[active_idx],
                    step_idx=step_idx,
                    total_steps=k_max,
                    fast_override=core_ov,
                    track_utility=track_utility,
                )
                z = z.clone()
                z[active_idx] = z_sub
                lg_sub, lg_s_sub, lg_f_sub = self._head_forward(z_sub, fast_params=fast_params)
                p_sub = F.softmax(lg_sub.detach(), dim=-1)

                is_last = step_idx == (k_max - 1)
                if is_last:
                    newly_done_local = torch.ones(active_idx.shape[0], dtype=torch.bool, device=device)
                elif (step_idx + 1) >= self.cfg.halt_min_steps:
                    top2 = p_sub.topk(2, dim=-1).values
                    margin_sub = top2[:, 0] - top2[:, 1]
                    ent_sub = -(p_sub * torch.log(p_sub.clamp_min(1e-8))).sum(dim=-1) * inv_log_a
                    if prev_probs is not None:
                        prev_sub = prev_probs[active_idx]
                        tv_sub = 0.5 * (p_sub - prev_sub).abs().sum(dim=-1)
                        agree_sub = p_sub.argmax(dim=-1) == prev_sub.argmax(dim=-1)
                        conv_ok = agree_sub & (tv_sub <= self.cfg.halt_tv_threshold)
                    else:
                        conv_ok = torch.ones_like(margin_sub, dtype=torch.bool)
                    newly_done_local = (
                        (margin_sub >= self.cfg.halt_margin_threshold)
                        & (ent_sub <= self.cfg.halt_entropy_threshold)
                        & conv_ok
                    )
                else:
                    newly_done_local = torch.zeros(active_idx.shape[0], dtype=torch.bool, device=device)

                if bool(newly_done_local.any().item()):
                    done_global = active_idx[newly_done_local]
                    final_logits[done_global] = lg_sub[newly_done_local]
                    final_slow[done_global] = lg_s_sub[newly_done_local]
                    final_fast[done_global] = lg_f_sub[newly_done_local]
                    final_z[done_global] = z_sub[newly_done_local]
                    if prev_probs is not None:
                        exit_prev_probs[done_global] = prev_probs[done_global]
                        has_exit_prev = True
                    steps_used[done_global] = step_idx + 1
                    halted[done_global] = True

                if prev_probs is None:
                    prev_probs = torch.zeros((bsz, self.cfg.n_actions), device=device, dtype=p_sub.dtype)
                else:
                    prev_probs = prev_probs.clone()
                prev_probs[active_idx] = p_sub
                continue

            # Standard full-batch step
            z, last_act = self.core.forward_step(
                z,
                x_pre,
                step_idx=step_idx,
                total_steps=k_max,
                fast_override=core_ov,
                track_utility=track_utility,
            )
            need_head = (
                halting_active
                or return_trajectory
                or (step_idx == k_max - 1)
                or (compute_probe and step_idx == k_max - 2)
            )
            if not need_head:
                continue

            cur_logits, cur_slow, cur_fast = self._head_forward(z, fast_params=fast_params)
            if return_trajectory:
                step_logits_list.append(cur_logits)

            if halting_active:
                cur_probs = F.softmax(cur_logits.detach(), dim=-1)
                is_last = step_idx == (k_max - 1)
                if is_last:
                    newly_done = ~halted
                elif (step_idx + 1) >= self.cfg.halt_min_steps:
                    top2 = cur_probs.topk(2, dim=-1).values
                    margin_cur = top2[:, 0] - top2[:, 1]
                    ent_cur = -(cur_probs * torch.log(cur_probs.clamp_min(1e-8))).sum(dim=-1) * inv_log_a
                    if prev_probs is not None:
                        tv_cur = 0.5 * (cur_probs - prev_probs).abs().sum(dim=-1)
                        agree_cur = cur_probs.argmax(dim=-1) == prev_probs.argmax(dim=-1)
                        conv_ok = agree_cur & (tv_cur <= self.cfg.halt_tv_threshold)
                    else:
                        conv_ok = torch.ones_like(margin_cur, dtype=torch.bool)
                    newly_done = (
                        (~halted)
                        & (margin_cur >= self.cfg.halt_margin_threshold)
                        & (ent_cur <= self.cfg.halt_entropy_threshold)
                        & conv_ok
                    )
                else:
                    newly_done = torch.zeros(bsz, dtype=torch.bool, device=device)

                if bool(newly_done.any().item()):
                    final_logits[newly_done] = cur_logits[newly_done]
                    final_slow[newly_done] = cur_slow[newly_done]
                    final_fast[newly_done] = cur_fast[newly_done]
                    final_z[newly_done] = z[newly_done]
                    if prev_probs is not None:
                        exit_prev_probs[newly_done] = prev_probs[newly_done]
                        has_exit_prev = True
                    steps_used[newly_done] = step_idx + 1
                    halted[newly_done] = True

                prev_probs = cur_probs
            else:
                if step_idx == k_max - 2 and compute_probe:
                    prev_probs = F.softmax(cur_logits.detach(), dim=-1)
                last_logits = cur_logits
                last_logits_slow = cur_slow
                last_logits_fast = cur_fast

        self._last_hidden_act = last_act.detach() if last_act is not None else None

        if not halting_active:
            assert last_logits is not None and last_logits_slow is not None and last_logits_fast is not None
            final_logits = last_logits
            final_slow = last_logits_slow
            final_fast = last_logits_fast
            final_z = z
            probe_prev = prev_probs
        else:
            probe_prev = exit_prev_probs if has_exit_prev else None

        if compute_probe:
            final_mech = self.extract_mechanistic_features(
                final_z.detach(),
                x_pre.detach(),
                final_logits.detach(),
                final_slow.detach(),
                final_fast.detach(),
                prev_probs=probe_prev,
                fast_params=fast_params,
                support_x=support_x,
                support_y=support_y,
            )
            final_val = self.mech_probe(final_mech)

        extras: Dict[str, object] = {
            "z": final_z,
            "mech_features": final_mech,
            "steps_used": steps_used,
            "avg_steps": float(steps_used.float().mean().item()),
            "step_logits": step_logits_list,
        }
        return final_logits, final_val, extras

    def forward(
        self,
        states: torch.Tensor,
        recurrent_steps: Optional[int] = None,
        use_adaptive_halting: bool = False,
    ) -> torch.Tensor:
        logits, _, _ = self.forward_v3(
            states,
            recurrent_steps=recurrent_steps,
            use_adaptive_halting=use_adaptive_halting,
            compute_probe=False,
        )
        return logits

    # -----------------------------------------------------------------------
    # Invention #1b: Active Epistemic Experimentation (Board Selection)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def select_most_informative_boards(
        self,
        candidate_pool_x: torch.Tensor,
        n_select: int = 2,
        strategy: str = "epistemic_mechanistic",
    ) -> List[int]:
        """Select the `n_select` most informative boards from an unlabelled candidate pool.

        Strategies:
          - `random`: uniform passive baseline (first `n_select` indices)
          - `softmax_entropy`: naive maximum softmax entropy (vulnerable to small-sample overconfidence)
          - `epistemic_mechanistic`: Lazarus v3 Invention #1 — combines mechanistic
            predicted error `(1 - V_mech)`, decision-boundary jitter disagreement,
            and greedy batch-diverse latent + discrete-tile novelty!
        """
        n_cand = candidate_pool_x.shape[0]
        if n_select >= n_cand:
            return list(range(n_cand))
        if strategy == "random":
            return list(range(n_select))

        self.eval()
        logits, val_prob, extras = self.forward_v3(candidate_pool_x, use_adaptive_halting=False, compute_probe=True)
        mech = extras["mech_features"]  # type: ignore[assignment]
        assert isinstance(mech, torch.Tensor)

        if strategy == "softmax_entropy":
            scores = mech[:, 0]
            return [int(i) for i in torch.topk(scores, k=n_select).indices.tolist()]

        x_pre_u = F.normalize(self.encode_prelude(candidate_pool_x), dim=-1)
        seen_vecs: List[torch.Tensor] = []
        seen_states: List[torch.Tensor] = []
        if self.regime_buffer_x:
            sup_x = torch.cat(self.regime_buffer_x, dim=0)
            seen_vecs.append(F.normalize(self.encode_prelude(sup_x), dim=-1))
            seen_states.append(sup_x)

        # Combine mechanistic error risk + tight decision boundary + jitter sensitivity
        base_epistemic = (
            1.10 * (1.0 - val_prob)
            + 0.45 * (1.0 - mech[:, 1])  # small top-2 margin (boundary probe)
            + 0.45 * (1.0 - mech[:, 3])  # jitter disagreement
            + 0.30 * (1.0 - mech[:, 10]) # low episodic coherence
        )

        selected: List[int] = []
        available = [True] * n_cand
        for _ in range(n_select):
            if seen_vecs:
                seen_mat = torch.cat(seen_vecs, dim=0)
                max_sim = (x_pre_u @ seen_mat.T).max(dim=-1).values
                lat_novelty = (1.0 - max_sim).clamp(0.0, 2.0)

                seen_st = torch.cat(seen_states, dim=0)  # [N_seen, 4]
                # Normalized L1 tile distance to nearest observed board (discrete coverage)
                diff = (candidate_pool_x.unsqueeze(1) - seen_st.unsqueeze(0)).abs().float().mean(dim=-1)
                tile_novelty = (diff.min(dim=-1).values / float(max(self.cfg.n_symbols - 1, 1))).clamp(0.0, 1.0)
            else:
                lat_novelty = torch.ones(n_cand, device=candidate_pool_x.device)
                tile_novelty = torch.ones(n_cand, device=candidate_pool_x.device)

            total_score = base_epistemic + 0.45 * lat_novelty + 0.45 * tile_novelty
            for idx in range(n_cand):
                if not available[idx]:
                    total_score[idx] = -1e9
            best_idx = int(total_score.argmax().item())
            selected.append(best_idx)
            available[best_idx] = False
            seen_vecs.append(x_pre_u[best_idx : best_idx + 1])
            seen_states.append(candidate_pool_x[best_idx : best_idx + 1])

        return selected

    # -----------------------------------------------------------------------
    # Bi-Level Meta-Training (With Deep Supervision & Multi-Maturity Probe)
    # -----------------------------------------------------------------------

    def bilevel_meta_train_step(
        self,
        task_batch: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        outer_optimizer: torch.optim.Optimizer,
        inner_steps: int = 4,
        inner_lr: float = 0.28,
        second_order: bool = True,
    ) -> Dict[str, float]:
        """Bi-Level TTT-E2E Meta-Training for SpectralStepGatedCore + MechanisticValueProbe."""
        self.train()
        outer_optimizer.zero_grad()

        device = self.action_head.weight.device
        total_query_loss = torch.tensor(0.0, device=device)
        total_aux_loss = torch.tensor(0.0, device=device)
        total_probe_loss = torch.tensor(0.0, device=device)
        pre_accs: List[float] = []
        post_accs: List[float] = []

        for t_idx, (sx, sy, qx, qy) in enumerate(task_batch):
            fast = self.zero_fast_dict(requires_grad=True)

            # Maturity 1: Zero-shot (unadapted)
            pre_logits, pre_val, _ = self.forward_v3(
                qx, fast_params=fast, support_x=None, support_y=None, compute_probe=True
            )
            pre_correct = (pre_logits.detach().argmax(dim=-1) == qy).float()
            pre_accs.append(float(pre_correct.mean().item()))
            loss_v0 = F.binary_cross_entropy(pre_val.clamp(1e-5, 1.0 - 1e-5), pre_correct)

            # Maturity 2: Partial-shot probe supervision (on half the batch for 30% faster training)
            loss_vp: Optional[torch.Tensor] = None
            if t_idx % 2 == 0:
                n_partial = min(6, sx.shape[0])
                fast_p = self.zero_fast_dict(requires_grad=True)
                for _ in range(2):
                    p_lg, _, _ = self.forward_v3(sx[:n_partial], fast_params=fast_p, compute_probe=False)
                    p_loss = F.cross_entropy(p_lg, sy[:n_partial])
                    p_grads = torch.autograd.grad(p_loss, list(fast_p.values()), create_graph=False)
                    fast_p = {
                        k: (v - inner_lr * g.clamp(-5.0, 5.0)).detach().requires_grad_(True)
                        for (k, v), g in zip(fast_p.items(), p_grads)
                    }
                q_lg_p, q_val_p, _ = self.forward_v3(
                    qx, fast_params=fast_p, support_x=sx[:n_partial], support_y=sy[:n_partial], compute_probe=True
                )
                q_cor_p = (q_lg_p.detach().argmax(dim=-1) == qy).float()
                loss_vp = F.binary_cross_entropy(q_val_p.clamp(1e-5, 1.0 - 1e-5), q_cor_p)

            # Maturity 3: Full bi-level inner TTT adaptation
            for _ in range(inner_steps):
                s_logits, _, _ = self.forward_v3(sx, fast_params=fast, compute_probe=False)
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

            q_logits, q_val_full, extras = self.forward_v3(
                qx,
                fast_params=fast,
                support_x=sx,
                support_y=sy,
                return_trajectory=True,
                compute_probe=True,
            )
            q_loss = F.cross_entropy(q_logits, qy)
            q_correct = (q_logits.detach().argmax(dim=-1) == qy).float()
            loss_vfull = F.binary_cross_entropy(q_val_full.clamp(1e-5, 1.0 - 1e-5), q_correct)

            step_logits: List[torch.Tensor] = extras["step_logits"]  # type: ignore[assignment]
            aux = torch.tensor(0.0, device=device)
            if len(step_logits) > 1 and self.cfg.deep_supervision_weight > 0.0:
                n_inter = len(step_logits) - 1
                for idx_s in range(n_inter):
                    w_s = float(idx_s + 1) / float(n_inter * (n_inter + 1) / 2.0)
                    aux = aux + w_s * F.cross_entropy(step_logits[idx_s], qy)

            total_query_loss = total_query_loss + q_loss
            total_aux_loss = total_aux_loss + aux
            if loss_vp is not None:
                total_probe_loss = total_probe_loss + (loss_v0 + loss_vp + loss_vfull) / 3.0
            else:
                total_probe_loss = total_probe_loss + 0.5 * (loss_v0 + loss_vfull)
            post_accs.append(float(q_correct.mean().item()))

        n = float(max(len(task_batch), 1))
        loss = (
            (total_query_loss / n)
            + self.cfg.deep_supervision_weight * (total_aux_loss / n)
            + 0.85 * (total_probe_loss / n)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.5)
        outer_optimizer.step()

        return {
            "outer_query_loss": round(float((total_query_loss / n).item()), 4),
            "probe_bce_loss": round(float((total_probe_loss / n).item()), 4),
            "pre_ttt_acc": round(sum(pre_accs) / n, 4),
            "post_ttt_acc": round(sum(post_accs) / n, 4),
        }

    # -----------------------------------------------------------------------
    # Online Continual Loop (Surprise Gate + Skill Bank Crystallize/Recall + TTT)
    # -----------------------------------------------------------------------

    def reset_online_state(self, clear_skill_bank: bool = True) -> None:
        for layer in self.fast_layers():
            layer.reset_fast_weights()
        self.ema_surprise = 0.0
        self.ema_surprise_var = 0.25
        self.surprise_steps = 0
        self.high_surprise_streak = 0
        self.shift_events = 0
        self.regime_id = 0
        self.regime_rounds = 0
        self.regime_buffer_x.clear()
        self.regime_buffer_y.clear()
        self.regime_surprises.clear()
        self.archived_snapshots.clear()
        self.last_skill_retrieval = None
        if clear_skill_bank:
            self.skill_bank.clear()

    def crystallize_current_regime(self) -> Optional[ArchivedFastSkill]:
        """Explicitly attempt to archive the current mastered regime into `FastWeightSkillBank`."""
        if not self.cfg.enable_skill_bank or not self.regime_buffer_x:
            return None
        n_obs = sum(t.shape[0] for t in self.regime_buffer_x)
        tail = self.regime_surprises[-4:] if self.regime_surprises else [9.9]
        trailing_loss = sum(tail) / len(tail)
        return self.skill_bank.crystallize(
            fast_params=self.current_fast_dict(),
            source_regime_id=self.regime_id,
            trailing_loss=trailing_loss,
            n_obs=n_obs,
        )

    def snapshot_fast_state(self) -> Dict[str, object]:
        return {
            "fast_dict": self.current_fast_dict(),
            "ema_surprise": self.ema_surprise,
            "ema_surprise_var": self.ema_surprise_var,
            "surprise_steps": self.surprise_steps,
            "high_surprise_streak": self.high_surprise_streak,
            "shift_events": self.shift_events,
            "regime_id": self.regime_id,
            "regime_rounds": self.regime_rounds,
            "regime_buffer_x": [t.clone() for t in self.regime_buffer_x],
            "regime_buffer_y": [t.clone() for t in self.regime_buffer_y],
            "regime_surprises": list(self.regime_surprises),
        }

    @torch.no_grad()
    def restore_fast_state(self, snap: Dict[str, object]) -> None:
        self.load_fast_dict(snap["fast_dict"])  # type: ignore[arg-type]
        self.ema_surprise = float(snap["ema_surprise"])  # type: ignore[arg-type]
        self.ema_surprise_var = float(snap["ema_surprise_var"])  # type: ignore[arg-type]
        self.surprise_steps = int(snap["surprise_steps"])  # type: ignore[arg-type]
        self.high_surprise_streak = int(snap["high_surprise_streak"])  # type: ignore[arg-type]
        self.shift_events = int(snap["shift_events"])  # type: ignore[arg-type]
        self.regime_id = int(snap["regime_id"])  # type: ignore[arg-type]
        self.regime_rounds = int(snap["regime_rounds"])  # type: ignore[arg-type]
        self.regime_buffer_x = [t.clone() for t in snap["regime_buffer_x"]]  # type: ignore[union-attr]
        self.regime_buffer_y = [t.clone() for t in snap["regime_buffer_y"]]  # type: ignore[union-attr]
        self.regime_surprises = list(snap["regime_surprises"])  # type: ignore[arg-type]

    def online_interact_and_learn(
        self,
        obs_x: torch.Tensor,
        true_y: torch.Tensor,
        n_grad_steps: int = 4,
        max_regime_window: int = 32,
        use_surprise_gate: bool = True,
        use_skill_bank: Optional[bool] = None,
        calibrate_probe_online: bool = False,
        lr_override: Optional[float] = None,
    ) -> Dict[str, object]:
        """Single online round unifying surprise gate, Bayesian skill-bank shift/recall, and TTT."""
        self.eval()
        skill_bank_on = self.cfg.enable_skill_bank if use_skill_bank is None else use_skill_bank

        logits_before, val_pred, extras = self.forward_v3(
            obs_x,
            use_adaptive_halting=self.cfg.enable_adaptive_halting,
            compute_probe=calibrate_probe_online,
        )
        with torch.no_grad():
            inst_surprise = float(F.cross_entropy(logits_before, true_y).item())
            correct_vec = (logits_before.argmax(dim=-1) == true_y).float()
            was_correct = float(correct_vec.mean().item())
            val_score = float(val_pred.mean().item()) if calibrate_probe_online else 0.5
            avg_steps = float(extras["avg_steps"])  # type: ignore[arg-type]

        if calibrate_probe_online:
            mech_f: torch.Tensor = extras["mech_features"]  # type: ignore[assignment]
            p_pred = self.mech_probe(mech_f)
            p_loss = F.binary_cross_entropy(p_pred.clamp(1e-5, 1.0 - 1e-5), correct_vec)
            p_params = list(self.mech_probe.parameters())
            p_grads = torch.autograd.grad(p_loss, p_params, allow_unused=True)
            with torch.no_grad():
                for p, g in zip(p_params, p_grads):
                    if g is not None:
                        p.add_(g.clamp(-2.0, 2.0), alpha=-0.02)

        # Hysteresis Surprise-Gated Neuromodulation + Bayesian Skill-Bank-Assisted Shift Detection
        shift_detected = False
        bayesian_skill_shift: Optional[Dict[str, object]] = None
        crystallized_skill_id: Optional[int] = None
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

            # Bayesian Inverse-Surprise Shift Detection:
            # If the current model is suddenly surprised AND an archived skill in the bank
            # explains the new observation dramatically better than current weights, trigger
            # an immediate 1-round shift + recall instead of waiting for 2-strike confirmation!
            if (
                use_surprise_gate
                and skill_bank_on
                and len(self.skill_bank) > 0
                and not (extreme or self.high_surprise_streak >= 2)
                and self.regime_rounds >= 4
                and inst_surprise > max(1.05, self.ema_surprise + 0.35)
            ):
                cand_ret = self.skill_bank.retrieve_and_blend(self, obs_x, true_y)
                if (
                    bool(cand_ret["adopted"])
                    and float(cand_ret["blend_loss"]) < inst_surprise - 0.50
                    and float(cand_ret["blend_loss"]) < 0.80
                ):
                    bayesian_skill_shift = cand_ret

            if use_surprise_gate and (extreme or self.high_surprise_streak >= 2 or bayesian_skill_shift is not None):
                shift_detected = True
                self.shift_events += 1
                self.high_surprise_streak = 0
                self.archived_snapshots.append(self.snapshot_fast_state())

                # Invention #2a: Crystallize outgoing mastered regime BEFORE flushing!
                if skill_bank_on:
                    sk = self.crystallize_current_regime()
                    if sk is not None:
                        crystallized_skill_id = sk.skill_id

                for layer in self.fast_layers():
                    layer.reset_fast_weights()

                self.regime_id += 1
                self.regime_rounds = 0
                keep_prev = (not extreme) and (bayesian_skill_shift is None) and bool(self.regime_buffer_x)
                prev_x = self.regime_buffer_x[-1:] if keep_prev else []
                prev_y = self.regime_buffer_y[-1:] if keep_prev else []
                self.regime_buffer_x = prev_x
                self.regime_buffer_y = prev_y
                self.regime_surprises = []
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

        # Invention #2b: Surprise-Indexed Boltzmann Skill Bank Warm-Start
        retrieval_info: Optional[Dict[str, object]] = None
        recalled_warm_start = False
        recalled_mode = "none"
        recalled_loss = 9.9

        if skill_bank_on and len(self.skill_bank) > 0 and self.regime_rounds < 3:
            if bayesian_skill_shift is not None and train_x.shape[0] == obs_x.shape[0]:
                ret = bayesian_skill_shift
            else:
                ret = self.skill_bank.retrieve_and_blend(self, train_x, train_y)
            with torch.no_grad():
                cur_lg, _, _ = self.forward_v3(train_x, use_adaptive_halting=False, compute_probe=False)
                cur_loss = float(F.cross_entropy(cur_lg, train_y).item())
            if bool(ret["adopted"]) and float(ret["blend_loss"]) < cur_loss - 0.04:
                self.load_fast_dict(ret["blended_fast"])  # type: ignore[arg-type]
                retrieval_info = ret
                self.last_skill_retrieval = ret
                recalled_warm_start = True
                recalled_mode = str(ret["mode"])
                recalled_loss = float(ret["blend_loss"])
            elif shift_detected:
                retrieval_info = ret
                self.last_skill_retrieval = ret

        # Post-Recall Protection + Spectral-Bounded In-Place TTT:
        # CRITICAL DISCOVERY (Exp #009 Run 1): Never blast a cleanly recalled skill with
        # 8 boosted SGD steps on just 2 probe boards (that overwrites a 36-board crystallized
        # solution!). Scale step budget & LR smoothly to match recall certainty.
        base_lr = self.cfg.in_place_ttt_lr if lr_override is None else lr_override
        if recalled_warm_start and recalled_mode == "one_shot_recall" and recalled_loss < 0.70:
            eff_lr = base_lr * 0.25
            steps = 1
        elif recalled_warm_start:
            eff_lr = base_lr * 0.60
            steps = n_grad_steps
        else:
            eff_lr = base_lr * (self.cfg.surprise_lr_boost if shift_detected else 1.0)
            steps = n_grad_steps * 2 if shift_detected else n_grad_steps

        target_params: List[nn.Parameter] = []
        for layer in self.fast_layers():
            target_params.append(layer.fast_delta)
            if layer.fast_bias is not None:
                target_params.append(layer.fast_bias)

        if not shift_detected and not recalled_warm_start and self.cfg.fast_forget_base > 0:
            for layer in self.fast_layers():
                layer.decay_fast_weights(self.cfg.fast_forget_base)

        loss_after = recalled_loss if recalled_warm_start else inst_surprise
        for _ in range(steps):
            logits, _, _ = self.forward_v3(
                train_x, use_adaptive_halting=False, track_utility=True, compute_probe=False
            )
            loss = F.cross_entropy(logits, train_y)
            grads = torch.autograd.grad(loss, target_params, allow_unused=True)
            with torch.no_grad():
                for p, g in zip(target_params, grads):
                    if g is not None:
                        p.add_(g.clamp(-5.0, 5.0), alpha=-eff_lr)
                self.core.fc_down.fast_delta.copy_(
                    _spectral_frobenius_cap(self.core.fc_down.fast_delta, self.cfg.fast_norm_cap)
                )
                self.action_head.fast_delta.copy_(
                    _spectral_frobenius_cap(self.action_head.fast_delta, self.cfg.head_norm_cap)
                )
            loss_after = float(loss.item())

        for layer in self.fast_layers():
            layer.version += 1

        self.regime_surprises.append(loss_after)
        self.regime_rounds += 1

        return {
            "instant_surprise": round(inst_surprise, 4),
            "surprise_z": round(z_surp, 3),
            "shift_detected": shift_detected,
            "regime_id": self.regime_id,
            "was_correct": bool(was_correct >= 0.5),
            "value_pred": round(val_score, 4),
            "avg_steps": round(avg_steps, 3),
            "loss_after_ttt": round(loss_after, 4),
            "crystallized_skill_id": crystallized_skill_id,
            "skill_retrieval_mode": (
                str(retrieval_info["mode"]) if retrieval_info is not None else "none"
            ),
            "skill_bank_size": len(self.skill_bank),
        }

    # -----------------------------------------------------------------------
    # Long-Horizon Plasticity Hygiene (Inherited from v2, adapted for v3 Core)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def apply_plasticity_hygiene(
        self,
        shrink_factor: Optional[float] = None,
        perturb_std: Optional[float] = None,
        cbp_replace_rate: Optional[float] = None,
    ) -> int:
        sf = self.cfg.shrink_factor if shrink_factor is None else shrink_factor
        ps = self.cfg.perturb_std if perturb_std is None else perturb_std
        rate = self.cfg.cbp_replace_rate if cbp_replace_rate is None else cbp_replace_rate

        for module in [self.core.fc_up, self.core.fc_gate, self.core.fc_down, self.action_head]:
            module.weight.mul_(sf).add_(torch.randn_like(module.weight) * ps)

        util = self.core.unit_utility
        n_hidden = util.numel()
        n_replace = max(1, int(round(n_hidden * rate)))
        lowest_idx = torch.topk(util, k=n_replace, largest=False).indices
        fan_in = self.core.fc_up.weight.shape[1]
        bound = 1.0 / math.sqrt(fan_in)
        self.core.fc_up.weight[lowest_idx].uniform_(-bound, bound)
        self.core.fc_up.bias[lowest_idx].zero_()
        self.core.fc_gate.weight[lowest_idx].uniform_(-bound, bound)
        self.core.fc_gate.bias[lowest_idx].zero_()
        self.core.fc_down.weight[:, lowest_idx].zero_()
        self.core.fc_down.fast_delta[:, lowest_idx].zero_()
        util[lowest_idx] = util.mean().clamp_min(0.1)
        return int(n_replace)
