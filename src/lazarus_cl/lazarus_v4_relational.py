"""Lazarus v4 — Slot-to-Slot Relational Continual Reasoning Engine.

Targets the open structural bottleneck discovered in Experiment #009C:
flat-vector MLP recurrent cores (`v2` & `v3`, ~65-67K params) plateaued around
41.5-42.4% on strictly held-out Deep 2-Hop Pointer-Routing OOD rules because
collapsing the 4 board tiles into a single flat vector destroys explicit slot
registers needed for dynamic indirect addressing (`xs[ptr]`).

Lazarus v4 (`RelationalSlotReasoningEngine`, ~47K params = 0.18 MB FP32 —
28% SMALLER than v2/v3!) introduces:
1. Per-Slot Token Registers + Working-Memory `[CLS]` Register (`[B, 5, d]`):
   Preserves individual board tiles as addressable registers throughout all K
   recurrent reasoning steps (using only shared symbol + slot-index embeddings
   and the exact same scalar features as v2/v3).
2. In-Place Fast-Weight Multi-Head Relational Attention (`Delta_W_Q`, `Delta_W_V`):
   Fast weights live directly inside the Query and Value projections (as well as
   the SwiGLU down-projection and decision head), allowing online Test-Time
   Training to dynamically rewire *who attends to whom* on unseen multi-hop
   pointer-chasing rules in a few gradient steps.
3. Spectral-Bounded Step-Gated Recursion + O(1) Adaptive Halting + Calibrated
   `FastWeightSkillBank` (`min_zero_anchor_gain = 0.35`, Bayesian shift detection,
   and Post-Recall Protection) + `MechanisticValueProbe` with online calibration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .continual_reasoning_engine import InPlaceTTTLinear
from .lazarus_v3_engine import (
    MECHANISTIC_FEATURE_DIM,
    ArchivedFastSkill,
    FastWeightSkillBank,
    LazarusV3Config,
    MechanisticValueProbe,
    _spectral_frobenius_cap,
)


@dataclass
class LazarusV4Config(LazarusV3Config):
    d_model: int = 48
    n_heads: int = 4
    ffn_mult: int = 2
    max_recurrent_steps: int = 4
    recurrent_steps: int = 4
    in_place_ttt_lr: float = 0.30
    fast_norm_cap: float = 6.5
    head_norm_cap: float = 4.5
    deep_supervision_weight: float = 0.20
    # Calibrated v3.2 / v4 Zero-Anchor threshold (fixes Exp #009B alien_D Tour-1 false match)
    skill_bank_min_gain: float = 0.35
    skill_bank_beta: float = 4.5
    # Online probe calibration enabled by default in unified active mode (fixes Exp #009D ECE)
    calibrate_probe_online_default: bool = True


class RelationalSlotBlock(nn.Module):
    """Shared recurrent slot-to-slot relational Transformer block with In-Place Fast Q/V/FFN.

    Iterated K times over 5 latent registers `[slot_0, slot_1, slot_2, slot_3, CLS]`:
      - Step 1: attends across slots to compute intermediate pointers / relations
      - Step 2+: dereferences routed slot values and compares against target registers
      - Final steps: consolidates tactical decision into the `[CLS]` register.
    """

    def __init__(
        self,
        d_model: int = 48,
        n_heads: int = 4,
        ffn_mult: int = 2,
        max_steps: int = 4,
        fast_norm_cap: float = 6.5,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_steps = max_steps
        self.fast_norm_cap = fast_norm_cap
        hidden = d_model * ffn_mult

        self.step_emb = nn.Embedding(max_steps, d_model)
        nn.init.normal_(self.step_emb.weight, mean=0.0, std=0.05)

        # Relational Multi-Head Self-Attention with In-Place Fast Q & V projections
        self.norm_attn = nn.LayerNorm(d_model)
        self.q_proj = InPlaceTTTLinear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = InPlaceTTTLinear(d_model, d_model, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=True)

        # Per-token SwiGLU FFN with prelude anchor injection + In-Place Fast down-projection
        self.norm_ffn = nn.LayerNorm(d_model)
        self.fc_up = nn.Linear(d_model * 2, hidden)
        self.fc_gate = nn.Linear(d_model * 2, hidden)
        self.fc_down = InPlaceTTTLinear(hidden, d_model, bias=True)
        self.norm_out = nn.LayerNorm(d_model)

        # Learned per-step fast-weight gates (named without `fast_` so outer optimizer trains them!)
        init_gammas = torch.linspace(-0.2, 1.4, steps=max_steps) if max_steps > 1 else torch.tensor([1.4])
        self.step_gate_logits = nn.Parameter(init_gammas)
        self.step_res_scale = nn.Parameter(torch.ones(max_steps))
        self.register_buffer("unit_utility", torch.ones(hidden))

    def step_gammas(self) -> List[float]:
        return [round(float(v), 4) for v in torch.sigmoid(self.step_gate_logits).detach().tolist()]

    def forward_step(
        self,
        z_tokens: torch.Tensor,
        x_pre_tokens: torch.Tensor,
        step_idx: int,
        total_steps: int,
        fast_params: Optional[Dict[str, torch.Tensor]] = None,
        track_utility: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one relational thought step over `[B, T, d]` slot + CLS tokens."""
        bsz, n_tok, d = z_tokens.shape
        s_idx = min(step_idx, self.max_steps - 1)
        gamma_k = torch.sigmoid(self.step_gate_logits[s_idx])
        damping = 1.0 / math.sqrt(float(max(total_steps, 1)))
        res_gain = torch.clamp(self.step_res_scale[s_idx], 0.25, 2.5)

        step_vec = self.step_emb.weight[s_idx].view(1, 1, d)
        h_norm = self.norm_attn(z_tokens + step_vec)

        # 1. Relational Slot-to-Slot Attention with spectral-capped fast Q & V deltas
        if fast_params is not None:
            qd = _spectral_frobenius_cap(fast_params["q_delta"], self.fast_norm_cap) * gamma_k
            qb = _spectral_frobenius_cap(fast_params["q_bias"], self.fast_norm_cap * 0.5) * gamma_k
            vd = _spectral_frobenius_cap(fast_params["v_delta"], self.fast_norm_cap) * gamma_k
            vb = _spectral_frobenius_cap(fast_params["v_bias"], self.fast_norm_cap * 0.5) * gamma_k
            fd = _spectral_frobenius_cap(fast_params["core_delta"], self.fast_norm_cap) * gamma_k
            fb = _spectral_frobenius_cap(fast_params["core_bias"], self.fast_norm_cap * 0.5) * gamma_k
        else:
            qd = _spectral_frobenius_cap(self.q_proj.fast_delta, self.fast_norm_cap) * gamma_k
            qb = (
                _spectral_frobenius_cap(self.q_proj.fast_bias, self.fast_norm_cap * 0.5) * gamma_k
                if self.q_proj.fast_bias is not None
                else None
            )
            vd = _spectral_frobenius_cap(self.v_proj.fast_delta, self.fast_norm_cap) * gamma_k
            vb = (
                _spectral_frobenius_cap(self.v_proj.fast_bias, self.fast_norm_cap * 0.5) * gamma_k
                if self.v_proj.fast_bias is not None
                else None
            )
            fd = _spectral_frobenius_cap(self.fc_down.fast_delta, self.fast_norm_cap) * gamma_k
            fb = (
                _spectral_frobenius_cap(self.fc_down.fast_bias, self.fast_norm_cap * 0.5) * gamma_k
                if self.fc_down.fast_bias is not None
                else None
            )

        q = self.q_proj(h_norm, fast_delta_override=qd, fast_bias_override=qb)
        k = self.k_proj(h_norm)
        v = self.v_proj(h_norm, fast_delta_override=vd, fast_bias_override=vb)

        q = q.view(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        attn_w = F.softmax(scores, dim=-1)
        attn_ctx = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(bsz, n_tok, d)
        z_mid = z_tokens + (damping * res_gain) * self.o_proj(attn_ctx)

        # 2. Per-token SwiGLU FFN anchored to original board prelude tokens
        ffn_in = torch.cat([self.norm_ffn(z_mid), x_pre_tokens], dim=-1)
        act = F.silu(self.fc_up(ffn_in)) * torch.sigmoid(self.fc_gate(ffn_in))
        if track_utility:
            with torch.no_grad():
                mag = act.abs().mean(dim=(0, 1))
                self.unit_utility.mul_(0.95).add_(mag, alpha=0.05)

        ffn_delta = self.fc_down(act, fast_delta_override=fd, fast_bias_override=fb)
        z_next = self.norm_out(z_mid + (damping * res_gain) * ffn_delta)
        return z_next, act


class RelationalSlotReasoningEngine(nn.Module):
    """Project Lazarus v4: Relational Slot-Attention Continual Reasoning Engine (~47K params).

    Implements the same interface (`forward_v3`, `zero_fast_dict`, `online_interact_and_learn`,
    `select_most_informative_boards`, `bilevel_meta_train_step`) so `FastWeightSkillBank`
    and `MechanisticValueProbe` plug in seamlessly.
    """

    def __init__(self, cfg: Optional[LazarusV4Config] = None) -> None:
        super().__init__()
        self.cfg = cfg or LazarusV4Config()
        d = self.cfg.d_model

        # Shared symbol embedding + slot positional embedding + [CLS] decision register
        self.sym_emb = nn.Embedding(self.cfg.n_symbols, d)
        self.slot_pos_emb = nn.Embedding(self.cfg.n_slots, d)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d) * 0.05)
        self.slot_in_proj = nn.Sequential(
            nn.Linear(d + 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        self.core = RelationalSlotBlock(
            d_model=d,
            n_heads=self.cfg.n_heads,
            ffn_mult=self.cfg.ffn_mult,
            max_steps=self.cfg.max_recurrent_steps,
            fast_norm_cap=self.cfg.fast_norm_cap,
        )
        self.action_head = InPlaceTTTLinear(d, self.cfg.n_actions, bias=True)
        self.mech_probe = MechanisticValueProbe(hidden_dim=24)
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
        return [self.core.q_proj, self.core.v_proj, self.core.fc_down, self.action_head]

    def current_fast_dict(self) -> Dict[str, torch.Tensor]:
        assert (
            self.core.q_proj.fast_bias is not None
            and self.core.v_proj.fast_bias is not None
            and self.core.fc_down.fast_bias is not None
            and self.action_head.fast_bias is not None
        )
        return {
            "q_delta": self.core.q_proj.fast_delta.detach().clone(),
            "q_bias": self.core.q_proj.fast_bias.detach().clone(),
            "v_delta": self.core.v_proj.fast_delta.detach().clone(),
            "v_bias": self.core.v_proj.fast_bias.detach().clone(),
            "core_delta": self.core.fc_down.fast_delta.detach().clone(),
            "core_bias": self.core.fc_down.fast_bias.detach().clone(),
            "head_delta": self.action_head.fast_delta.detach().clone(),
            "head_bias": self.action_head.fast_bias.detach().clone(),
        }

    def zero_fast_dict(self, requires_grad: bool = False) -> Dict[str, torch.Tensor]:
        dev = self.action_head.weight.device
        assert (
            self.core.q_proj.fast_bias is not None
            and self.core.v_proj.fast_bias is not None
            and self.core.fc_down.fast_bias is not None
            and self.action_head.fast_bias is not None
        )
        return {
            "q_delta": torch.zeros_like(self.core.q_proj.fast_delta, device=dev, requires_grad=requires_grad),
            "q_bias": torch.zeros_like(self.core.q_proj.fast_bias, device=dev, requires_grad=requires_grad),
            "v_delta": torch.zeros_like(self.core.v_proj.fast_delta, device=dev, requires_grad=requires_grad),
            "v_bias": torch.zeros_like(self.core.v_proj.fast_bias, device=dev, requires_grad=requires_grad),
            "core_delta": torch.zeros_like(self.core.fc_down.fast_delta, device=dev, requires_grad=requires_grad),
            "core_bias": torch.zeros_like(self.core.fc_down.fast_bias, device=dev, requires_grad=requires_grad),
            "head_delta": torch.zeros_like(self.action_head.fast_delta, device=dev, requires_grad=requires_grad),
            "head_bias": torch.zeros_like(self.action_head.fast_bias, device=dev, requires_grad=requires_grad),
        }

    @torch.no_grad()
    def load_fast_dict(self, fast_dict: Dict[str, torch.Tensor]) -> None:
        self.core.q_proj.fast_delta.copy_(fast_dict["q_delta"])
        if self.core.q_proj.fast_bias is not None:
            self.core.q_proj.fast_bias.copy_(fast_dict["q_bias"])
        self.core.v_proj.fast_delta.copy_(fast_dict["v_delta"])
        if self.core.v_proj.fast_bias is not None:
            self.core.v_proj.fast_bias.copy_(fast_dict["v_bias"])
        self.core.fc_down.fast_delta.copy_(fast_dict["core_delta"])
        if self.core.fc_down.fast_bias is not None:
            self.core.fc_down.fast_bias.copy_(fast_dict["core_bias"])
        self.action_head.fast_delta.copy_(fast_dict["head_delta"])
        if self.action_head.fast_bias is not None:
            self.action_head.fast_bias.copy_(fast_dict["head_bias"])
        for layer in self.fast_layers():
            layer.version += 1

    def encode_slot_tokens(self, states: torch.Tensor) -> torch.Tensor:
        """Encode discrete board `[B, 4]` into `[B, 5, d]` (4 slot registers + 1 `[CLS]`)."""
        bsz = states.shape[0]
        device = states.device
        pos_ids = torch.arange(self.cfg.n_slots, device=device).unsqueeze(0)
        sym = self.sym_emb(states) + self.slot_pos_emb(pos_ids)  # [B, 4, d]
        f_norm = ((states.float() / max(self.cfg.n_symbols - 1, 1)) * 2.0 - 1.0).unsqueeze(-1)
        f_par = ((states % 2).float() * 2.0 - 1.0).unsqueeze(-1)
        slot_toks = self.slot_in_proj(torch.cat([sym, f_norm, f_par], dim=-1))  # [B, 4, d]
        cls_tok = self.cls_token.expand(bsz, 1, -1)
        return torch.cat([slot_toks, cls_tok], dim=1)  # [B, 5, d]

    def encode_prelude(self, states: torch.Tensor) -> torch.Tensor:
        """Compact board summary vector `[B, d]` for episodic similarity & active novelty."""
        toks = self.encode_slot_tokens(states)
        return toks[:, : self.cfg.n_slots, :].mean(dim=1)

    def _head_forward(
        self,
        z_cls: torch.Tensor,
        fast_params: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits_slow = F.linear(z_cls, self.action_head.weight, self.action_head.bias)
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
        logits_fast = F.linear(z_cls, hd, hb)
        return logits_slow + logits_fast, logits_slow, logits_fast

    @torch.no_grad()
    def extract_mechanistic_features(
        self,
        z_cls: torch.Tensor,
        x_pre_vec: torch.Tensor,
        logits: torch.Tensor,
        logits_slow: torch.Tensor,
        logits_fast: torch.Tensor,
        prev_probs: Optional[torch.Tensor] = None,
        fast_params: Optional[Dict[str, torch.Tensor]] = None,
        support_x: Optional[torch.Tensor] = None,
        support_y: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the 11 domain-invariant mechanistic reliability features."""
        bsz, d = z_cls.shape
        n_act = self.cfg.n_actions
        probs = F.softmax(logits, dim=-1)
        pred_act = probs.argmax(dim=-1)

        norm_entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1, keepdim=True) / math.log(n_act)
        top2 = probs.topk(2, dim=-1).values
        max_prob = top2[:, 0:1]
        margin = top2[:, 0:1] - top2[:, 1:2]

        m = self.cfg.jitter_samples
        rms = z_cls.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(0.1)
        gen = torch.Generator(device=z_cls.device)
        gen.manual_seed(1337 + bsz)
        noise = torch.randn((m, bsz, d), generator=gen, device=z_cls.device, dtype=z_cls.dtype)
        z_jit = z_cls.unsqueeze(0) + noise * (rms.unsqueeze(0) * self.cfg.jitter_noise_scale)
        lg_jit, _, _ = self._head_forward(z_jit.reshape(m * bsz, d), fast_params=fast_params)
        p_jit = F.softmax(lg_jit.reshape(m, bsz, n_act), dim=-1)
        pred_jit = p_jit.argmax(dim=-1)
        jitter_agree = (pred_jit == pred_act.unsqueeze(0)).float().mean(dim=0, keepdim=True).T
        p_exp = probs.unsqueeze(0).clamp_min(1e-7)
        kl_jit = (p_exp * (torch.log(p_exp) - torch.log(p_jit.clamp_min(1e-7)))).sum(dim=-1).mean(dim=0)
        jitter_kl = (kl_jit.clamp(0.0, 2.0) / 2.0).unsqueeze(-1)

        slow_e = logits_slow.norm(dim=-1, keepdim=True)
        fast_e = logits_fast.norm(dim=-1, keepdim=True)
        fast_energy_ratio = fast_e / (slow_e + fast_e + 1e-6)

        if fast_params is not None:
            fnorm = math.sqrt(
                sum(float(fast_params[k].pow(2).sum().item()) for k in ("q_delta", "v_delta", "core_delta", "head_delta"))
            )
        else:
            fnorm = math.sqrt(sum(float(layer.fast_delta.pow(2).sum().item()) for layer in self.fast_layers()))
        fast_norm_scaled = torch.full((bsz, 1), math.tanh(fnorm / 5.0), device=z_cls.device, dtype=z_cls.dtype)

        if prev_probs is not None:
            traj_tv = (0.5 * (probs - prev_probs).abs().sum(dim=-1, keepdim=True)).clamp(0.0, 1.0)
            traj_agree = (probs.argmax(dim=-1) == prev_probs.argmax(dim=-1)).float().unsqueeze(-1)
        else:
            traj_tv = torch.zeros((bsz, 1), device=z_cls.device, dtype=z_cls.dtype)
            traj_agree = torch.ones((bsz, 1), device=z_cls.device, dtype=z_cls.dtype)

        if support_x is None and self.regime_buffer_x:
            support_x = torch.cat(self.regime_buffer_x, dim=0)
            support_y = torch.cat(self.regime_buffer_y, dim=0)

        if support_x is not None and support_y is not None and support_x.shape[0] > 0:
            n_obs = support_x.shape[0]
            maturity = torch.full((bsz, 1), min(math.log1p(n_obs) / 4.0, 1.25), device=z_cls.device, dtype=z_cls.dtype)
            sup_pre = self.encode_prelude(support_x)
            q_u = F.normalize(x_pre_vec, dim=-1)
            s_u = F.normalize(sup_pre, dim=-1)
            sim = q_u @ s_u.T
            attn = F.softmax(sim * 6.0, dim=-1)
            y_oh = F.one_hot(support_y, num_classes=n_act).float()
            epi_probs = attn @ y_oh
            epi_coherence = epi_probs.gather(1, pred_act.unsqueeze(-1))
        else:
            maturity = torch.zeros((bsz, 1), device=z_cls.device, dtype=z_cls.dtype)
            epi_coherence = torch.full((bsz, 1), 1.0 / n_act, device=z_cls.device, dtype=z_cls.dtype)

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
        """Forward pass with slot-to-slot relational recursion, O(1) halting, and mechanistic probe."""
        k_max = self.cfg.max_recurrent_steps if recurrent_steps is None else recurrent_steps
        x_pre_toks = self.encode_slot_tokens(states)  # [B, 5, d]
        z_toks = x_pre_toks
        bsz = states.shape[0]
        device = states.device
        inv_log_a = 1.0 / math.log(self.cfg.n_actions)

        step_logits_list: List[torch.Tensor] = []
        prev_probs: Optional[torch.Tensor] = None
        exit_prev_probs = torch.zeros((bsz, self.cfg.n_actions), device=device, dtype=x_pre_toks.dtype)
        has_exit_prev = False

        halting_active = use_adaptive_halting and (not self.training) and (k_max > 1)
        halted = torch.zeros(bsz, dtype=torch.bool, device=device)
        steps_used = torch.full((bsz,), k_max, dtype=torch.long, device=device)
        final_logits = torch.zeros((bsz, self.cfg.n_actions), device=device, dtype=x_pre_toks.dtype)
        final_slow = torch.zeros((bsz, self.cfg.n_actions), device=device, dtype=x_pre_toks.dtype)
        final_fast = torch.zeros((bsz, self.cfg.n_actions), device=device, dtype=x_pre_toks.dtype)
        final_z_cls = torch.zeros((bsz, self.cfg.d_model), device=device, dtype=x_pre_toks.dtype)
        final_val = torch.zeros(bsz, device=device, dtype=x_pre_toks.dtype)
        final_mech = torch.zeros((bsz, MECHANISTIC_FEATURE_DIM), device=device, dtype=x_pre_toks.dtype)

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
                    z_toks[active_idx],
                    x_pre_toks[active_idx],
                    step_idx=step_idx,
                    total_steps=k_max,
                    fast_params=fast_params,
                    track_utility=track_utility,
                )
                z_toks = z_toks.clone()
                z_toks[active_idx] = z_sub
                z_cls_sub = z_sub[:, -1, :]
                lg_sub, lg_s_sub, lg_f_sub = self._head_forward(z_cls_sub, fast_params=fast_params)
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
                    final_z_cls[done_global] = z_cls_sub[newly_done_local]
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

            z_toks, last_act = self.core.forward_step(
                z_toks,
                x_pre_toks,
                step_idx=step_idx,
                total_steps=k_max,
                fast_params=fast_params,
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

            z_cls = z_toks[:, -1, :]
            cur_logits, cur_slow, cur_fast = self._head_forward(z_cls, fast_params=fast_params)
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
                    final_z_cls[newly_done] = z_cls[newly_done]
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
            final_z_cls = z_toks[:, -1, :]
            probe_prev = prev_probs
        else:
            probe_prev = exit_prev_probs if has_exit_prev else None

        if compute_probe:
            x_pre_vec = x_pre_toks[:, : self.cfg.n_slots, :].mean(dim=1)
            final_mech = self.extract_mechanistic_features(
                final_z_cls.detach(),
                x_pre_vec.detach(),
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
            "z": final_z_cls,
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

    @torch.no_grad()
    def select_most_informative_boards(
        self,
        candidate_pool_x: torch.Tensor,
        n_select: int = 2,
        strategy: str = "epistemic_mechanistic",
    ) -> List[int]:
        n_cand = candidate_pool_x.shape[0]
        if n_select >= n_cand:
            return list(range(n_cand))
        if strategy == "random":
            return list(range(n_select))

        self.eval()
        _, val_prob, extras = self.forward_v3(candidate_pool_x, use_adaptive_halting=False, compute_probe=True)
        mech = extras["mech_features"]  # type: ignore[assignment]
        assert isinstance(mech, torch.Tensor)

        if strategy == "softmax_entropy":
            return [int(i) for i in torch.topk(mech[:, 0], k=n_select).indices.tolist()]

        x_pre_u = F.normalize(self.encode_prelude(candidate_pool_x), dim=-1)
        seen_vecs: List[torch.Tensor] = []
        seen_states: List[torch.Tensor] = []
        if self.regime_buffer_x:
            sup_x = torch.cat(self.regime_buffer_x, dim=0)
            seen_vecs.append(F.normalize(self.encode_prelude(sup_x), dim=-1))
            seen_states.append(sup_x)

        base_epistemic = (
            1.10 * (1.0 - val_prob)
            + 0.45 * (1.0 - mech[:, 1])
            + 0.45 * (1.0 - mech[:, 3])
            + 0.30 * (1.0 - mech[:, 10])
        )

        selected: List[int] = []
        available = [True] * n_cand
        for _ in range(n_select):
            if seen_vecs:
                seen_mat = torch.cat(seen_vecs, dim=0)
                max_sim = (x_pre_u @ seen_mat.T).max(dim=-1).values
                lat_novelty = (1.0 - max_sim).clamp(0.0, 2.0)

                seen_st = torch.cat(seen_states, dim=0)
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

    def bilevel_meta_train_step(
        self,
        task_batch: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        outer_optimizer: torch.optim.Optimizer,
        inner_steps: int = 4,
        inner_lr: float = 0.32,
        second_order: bool = True,
    ) -> Dict[str, float]:
        """Bi-Level TTT-E2E meta-training through In-Place Attention (Q/V) + FFN fast weights."""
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

            pre_logits, pre_val, _ = self.forward_v3(
                qx, fast_params=fast, support_x=None, support_y=None, compute_probe=True
            )
            pre_correct = (pre_logits.detach().argmax(dim=-1) == qy).float()
            pre_accs.append(float(pre_correct.mean().item()))
            loss_v0 = F.binary_cross_entropy(pre_val.clamp(1e-5, 1.0 - 1e-5), pre_correct)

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

    def online_interact_and_learn(
        self,
        obs_x: torch.Tensor,
        true_y: torch.Tensor,
        n_grad_steps: int = 4,
        max_regime_window: int = 32,
        use_surprise_gate: bool = True,
        use_skill_bank: Optional[bool] = None,
        calibrate_probe_online: Optional[bool] = None,
        lr_override: Optional[float] = None,
    ) -> Dict[str, object]:
        """Online continual loop with calibrated Zero-Anchor, Bayesian shift, and online probe cal."""
        self.eval()
        skill_bank_on = self.cfg.enable_skill_bank if use_skill_bank is None else use_skill_bank
        cal_probe = (
            self.cfg.calibrate_probe_online_default
            if calibrate_probe_online is None
            else calibrate_probe_online
        )

        logits_before, val_pred, extras = self.forward_v3(
            obs_x,
            use_adaptive_halting=self.cfg.enable_adaptive_halting,
            compute_probe=cal_probe,
        )
        with torch.no_grad():
            inst_surprise = float(F.cross_entropy(logits_before, true_y).item())
            correct_vec = (logits_before.argmax(dim=-1) == true_y).float()
            was_correct = float(correct_vec.mean().item())
            val_score = float(val_pred.mean().item()) if cal_probe else 0.5
            avg_steps = float(extras["avg_steps"])  # type: ignore[arg-type]

        if cal_probe:
            mech_f: torch.Tensor = extras["mech_features"]  # type: ignore[assignment]
            p_pred = self.mech_probe(mech_f)
            p_loss = F.binary_cross_entropy(p_pred.clamp(1e-5, 1.0 - 1e-5), correct_vec)
            p_params = list(self.mech_probe.parameters())
            p_grads = torch.autograd.grad(p_loss, p_params, allow_unused=True)
            with torch.no_grad():
                for p, g in zip(p_params, p_grads):
                    if g is not None:
                        p.add_(g.clamp(-2.0, 2.0), alpha=-0.025)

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

            if (
                use_surprise_gate
                and skill_bank_on
                and len(self.skill_bank) > 0
                and not (extreme or self.high_surprise_streak >= 2)
                and self.regime_rounds >= 4
                and inst_surprise > max(1.05, self.ema_surprise + 0.35)
            ):
                cand_ret = self.skill_bank.retrieve_and_blend(self, obs_x, true_y)  # type: ignore[arg-type]
                if (
                    bool(cand_ret["adopted"])
                    and float(cand_ret["blend_loss"]) < inst_surprise - 0.55
                    and float(cand_ret["blend_loss"]) < 0.75
                ):
                    bayesian_skill_shift = cand_ret

            if use_surprise_gate and (extreme or self.high_surprise_streak >= 2 or bayesian_skill_shift is not None):
                shift_detected = True
                self.shift_events += 1
                self.high_surprise_streak = 0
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

        retrieval_info: Optional[Dict[str, object]] = None
        recalled_warm_start = False
        recalled_mode = "none"
        recalled_loss = 9.9

        if skill_bank_on and len(self.skill_bank) > 0 and self.regime_rounds < 3:
            if bayesian_skill_shift is not None and train_x.shape[0] == obs_x.shape[0]:
                ret = bayesian_skill_shift
            else:
                ret = self.skill_bank.retrieve_and_blend(self, train_x, train_y)  # type: ignore[arg-type]
            with torch.no_grad():
                cur_lg, _, _ = self.forward_v3(train_x, use_adaptive_halting=False, compute_probe=False)
                cur_loss = float(F.cross_entropy(cur_lg, train_y).item())
            if bool(ret["adopted"]) and float(ret["blend_loss"]) < cur_loss - 0.05:
                self.load_fast_dict(ret["blended_fast"])  # type: ignore[arg-type]
                retrieval_info = ret
                self.last_skill_retrieval = ret
                recalled_warm_start = True
                recalled_mode = str(ret["mode"])
                recalled_loss = float(ret["blend_loss"])
            elif shift_detected:
                retrieval_info = ret
                self.last_skill_retrieval = ret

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
                for layer in (self.core.q_proj, self.core.v_proj, self.core.fc_down):
                    layer.fast_delta.copy_(_spectral_frobenius_cap(layer.fast_delta, self.cfg.fast_norm_cap))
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
