"""Tier 3a: Orthogonal Low-Rank Adaptation (O-LoRA) for Continual Learning.

Reference:
    Wang et al. (2023), "Orthogonal Subspace Learning for Language Model Continual Learning",
    arXiv:2310.14152.

Each consolidation cycle learns a new low-rank adapter (A_t, B_t) constrained to be
orthogonal to all previously committed input subspaces {A_1, ..., A_{t-1}}:
    L_orth = sum_{i < t} || A_t @ A_i^T ||_F^2

To keep memory strictly bounded on a 24 Go MacBook Pro M5 Pro (16 Go ceiling),
past subspaces are merged into the base weights (or a fixed cumulative delta)
and only orthonormal basis vectors of past A_i are retained (capped at max_subspaces).
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import OLoRAConfig


class OrthogonalLoRALinear(nn.Module):
    """Linear layer with frozen base weight + orthogonal continual LoRA adapters."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        config: OLoRAConfig | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.config = config or OLoRAConfig()
        self.rank = self.config.rank
        self.scaling = self.config.alpha / max(self.rank, 1)

        # Base linear weight (frozen during continual LoRA consolidation)
        self.base = nn.Linear(in_features, out_features, bias=bias)

        # Cumulative committed LoRA delta (merged from past tasks/sleep cycles)
        self.register_buffer("committed_delta", torch.zeros(out_features, in_features))

        # Active trainable LoRA matrices for the current consolidation cycle
        self.lora_a = nn.Parameter(torch.empty(self.rank, in_features))
        self.lora_b = nn.Parameter(torch.zeros(out_features, self.rank))
        self.reset_active_adapter()

        # List of frozen past A_i subspaces (each shape: [rank, in_features])
        self._past_subspaces: List[torch.Tensor] = []

    def reset_active_adapter(self) -> None:
        """Re-initialize active (A_t, B_t) so initial delta is zero."""
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def freeze_base(self) -> None:
        """Freeze base linear weights so only LoRA parameters train."""
        for p in self.base.parameters():
            p.requires_grad = False

    def unfreeze_base(self) -> None:
        """Unfreeze base linear weights (used during initial pre-training)."""
        for p in self.base.parameters():
            p.requires_grad = True

    def orthogonality_loss(self) -> torch.Tensor:
        """Compute O-LoRA orthogonality penalty sum_i || A_t @ A_i^T ||_F^2."""
        if not self._past_subspaces:
            return torch.tensor(0.0, device=self.lora_a.device, dtype=self.lora_a.dtype)
        loss = torch.tensor(0.0, device=self.lora_a.device, dtype=self.lora_a.dtype)
        a_norm = F.normalize(self.lora_a, dim=-1)
        for prev_a in self._past_subspaces:
            prev_norm = F.normalize(prev_a.to(self.lora_a.device), dim=-1)
            gram = a_norm @ prev_norm.T
            loss = loss + gram.pow(2).sum()
        return loss

    @torch.no_grad()
    def commit_subspace(self) -> None:
        """Merge active LoRA into committed_delta and archive A_t in past subspaces."""
        delta = (self.lora_b @ self.lora_a) * self.scaling
        if delta.abs().max().item() == 0.0:
            return
        self.committed_delta.add_(delta)
        self._past_subspaces.append(self.lora_a.detach().clone())

        # Keep subspace memory bounded via FIFO or SVD compression
        if len(self._past_subspaces) > self.config.max_subspaces:
            stacked = torch.cat(self._past_subspaces, dim=0)  # (k*r, in_features)
            _, _, vh = torch.linalg.svd(stacked, full_matrices=False)
            keep_rows = self.rank * (self.config.max_subspaces // 2)
            compressed = vh[:keep_rows].detach().clone()
            self._past_subspaces = [compressed]

        self.reset_active_adapter()

    def snapshot(self) -> Dict[str, object]:
        """Capture full adapter state for Stability Canary rollback."""
        return {
            "committed_delta": self.committed_delta.detach().clone(),
            "lora_a": self.lora_a.detach().clone(),
            "lora_b": self.lora_b.detach().clone(),
            "past_subspaces": [s.detach().clone() for s in self._past_subspaces],
        }

    @torch.no_grad()
    def restore(self, snap: Dict[str, object]) -> None:
        """Restore adapter state from a snapshot (rollback)."""
        self.committed_delta.copy_(snap["committed_delta"])  # type: ignore[arg-type]
        self.lora_a.copy_(snap["lora_a"])  # type: ignore[arg-type]
        self.lora_b.copy_(snap["lora_b"])  # type: ignore[arg-type]
        self._past_subspaces = [s.clone() for s in snap["past_subspaces"]]  # type: ignore[union-attr]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        committed_out = F.linear(x, self.committed_delta)
        lora_out = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return base_out + committed_out + lora_out


def collect_olora_layers(module: nn.Module) -> List[OrthogonalLoRALinear]:
    """Return all OrthogonalLoRALinear submodules in a model."""
    return [m for m in module.modules() if isinstance(m, OrthogonalLoRALinear)]


def total_orthogonality_loss(module: nn.Module) -> torch.Tensor:
    """Sum O-LoRA orthogonality penalties across all layers in a model."""
    layers = collect_olora_layers(module)
    if not layers:
        return torch.tensor(0.0)
    return sum((layer.orthogonality_loss() for layer in layers), torch.tensor(0.0, device=layers[0].lora_a.device))


def snapshot_olora_state(module: nn.Module) -> Dict[str, Dict[str, object]]:
    """Snapshot all O-LoRA layers by module name."""
    return {
        name: m.snapshot()
        for name, m in module.named_modules()
        if isinstance(m, OrthogonalLoRALinear)
    }


def restore_olora_state(module: nn.Module, state: Dict[str, Dict[str, object]]) -> None:
    """Restore all O-LoRA layers from a snapshot."""
    for name, m in module.named_modules():
        if isinstance(m, OrthogonalLoRALinear) and name in state:
            m.restore(state[name])
