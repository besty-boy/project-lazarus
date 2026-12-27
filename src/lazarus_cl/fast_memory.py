"""Tier 1: Titans-inspired Surprise-Gated Fast Neural Memory (PyTorch).

Reference:
    Behrouz et al. (2025), "Titans: Learning to Memorize at Test Time",
    arXiv:2501.00663 (NeurIPS 2025).

Key equations implemented:
    Associative loss:  l(M_{t-1}; k_t, v_t) = || M_{t-1}(k_t) - v_t ||_2^2
    Surprise momentum: S_t = eta_t * S_{t-1} - theta_t * grad_M l(M_{t-1}; k_t, v_t)
    Memory update:     M_t = (1 - alpha_t) * M_{t-1} + S_t
    MAG fusion:        y_t = x_t + gate * M_t(q_t)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FastMemoryConfig


class TitansFastMemory(nn.Module):
    """Deep 2-layer MLP fast memory updated online at test time via surprise."""

    def __init__(self, d_model: int, config: FastMemoryConfig | None = None) -> None:
        super().__init__()
        self.d_model = d_model
        self.config = config or FastMemoryConfig(hidden_dim=d_model)
        h = self.config.hidden_dim

        # Slow projections (learned during pre-training / consolidation)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_q = nn.Linear(d_model, d_model, bias=False)

        # Data-dependent gates (alpha: forget, eta: momentum, theta: surprise lr)
        self.gate_proj = nn.Linear(d_model, 3)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, 0.0)

        # Memory-as-a-Gate (MAG) fusion weight
        self.fusion_gate = nn.Parameter(torch.tensor(self.config.gate_init))

        # Fast memory MLP weights (M_t) and momentum buffers (S_t)
        # Registered as buffers so they are updated online without polluting base optimizer
        self.register_buffer("m_w1", torch.empty(h, d_model))
        self.register_buffer("m_w2", torch.empty(d_model, h))
        self.register_buffer("s_w1", torch.zeros(h, d_model))
        self.register_buffer("s_w2", torch.zeros(d_model, h))

        self.reset_fast_memory()
        self.last_surprise: float = 0.0
        self.update_count: int = 0

    def reset_fast_memory(self, retention_factor: float = 0.0) -> None:
        """Reset or softly decay fast weights (e.g. after Sleep consolidation)."""
        with torch.no_grad():
            if retention_factor <= 0.0:
                nn.init.normal_(self.m_w1, mean=0.0, std=0.02)
                nn.init.normal_(self.m_w2, mean=0.0, std=0.02)
                self.s_w1.zero_()
                self.s_w2.zero_()
                self.update_count = 0
            else:
                self.m_w1.mul_(retention_factor)
                self.m_w2.mul_(retention_factor)
                self.s_w1.mul_(retention_factor)

    def _memory_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate deep associative memory M(x) = W2 @ SiLU(W1 @ x)."""
        hidden = F.silu(F.linear(x, self.m_w1))
        return F.linear(hidden, self.m_w2)

    @torch.no_grad()
    def online_update(self, x: torch.Tensor) -> float:
        """Update fast weights M_t using surprise gradient, momentum, and forget gate.

        Args:
            x: Tensor of shape (batch, seq_len, d_model) or (seq_len, d_model).

        Returns:
            Scalar surprise metric (mean associative reconstruction loss before update).
        """
        if not self.config.enabled:
            return 0.0

        flat = x.reshape(-1, self.d_model).detach()
        if flat.shape[0] == 0:
            return 0.0

        k = F.normalize(self.w_k(flat), dim=-1)
        v = self.w_v(flat)

        # Compute data-dependent gates averaged over the chunk
        gates = torch.sigmoid(self.gate_proj(flat.mean(dim=0)))
        alpha = float(gates[0].item()) * self.config.forget_decay * 2.0
        eta = float(gates[1].item()) * self.config.momentum_decay
        theta = (0.5 + float(gates[2].item())) * self.config.memory_lr

        # Manual analytic gradient of l(M; k, v) = 0.5 * mean(||M(k) - v||^2)
        pre_act = F.linear(k, self.m_w1)  # (N, h)
        act = F.silu(pre_act)
        pred = F.linear(act, self.m_w2)  # (N, d)
        err = pred - v  # (N, d)
        surprise = float((err.pow(2).sum(dim=-1).mean()).item())

        n = float(flat.shape[0])
        grad_w2 = (err.T @ act) / n  # (d, h)

        # Derivative of SiLU(z) = sigmoid(z) * (1 + z * (1 - sigmoid(z)))
        sig = torch.sigmoid(pre_act)
        silu_grad = sig * (1.0 + pre_act * (1.0 - sig))
        d_hidden = (err @ self.m_w2) * silu_grad  # (N, h)
        grad_w1 = (d_hidden.T @ k) / n  # (h, d)

        # Gradient clipping for numerical stability during continuous online updates
        grad_w1 = torch.clamp(grad_w1, -1.0, 1.0)
        grad_w2 = torch.clamp(grad_w2, -1.0, 1.0)

        # Titans update: S_t = eta * S_{t-1} - theta * grad, M_t = (1 - alpha) * M_{t-1} + S_t
        self.s_w1.mul_(eta).add_(grad_w1, alpha=-theta)
        self.s_w2.mul_(eta).add_(grad_w2, alpha=-theta)
        self.m_w1.mul_(1.0 - alpha).add_(self.s_w1)
        self.m_w2.mul_(1.0 - alpha).add_(self.s_w2)

        self.last_surprise = surprise
        self.update_count += 1
        return surprise

    def forward(self, x: torch.Tensor, update_memory: bool = False) -> torch.Tensor:
        """Read from fast neural memory and optionally update it online (MAG fusion)."""
        if not self.config.enabled:
            return x

        q = F.normalize(self.w_q(x), dim=-1)
        mem_out = self._memory_forward(q)

        if update_memory:
            self.online_update(x)

        gate = torch.tanh(self.fusion_gate)
        return x + gate * mem_out
