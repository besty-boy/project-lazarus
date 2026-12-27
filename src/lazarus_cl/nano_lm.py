"""LazarusNanoLM: Compact Causal Transformer with O-LoRA + TitansFastMemory.

Purpose:
    Provides a real, self-contained autoregressive Transformer SLM in PyTorch
    that runs continual learning ablations on CPU in seconds while preserving
    the exact architectural components of the full Apple Silicon MLX system:
    - RMSNorm + Causal Multi-Head Attention + SwiGLU-style FFN
    - OrthogonalLoRALinear on attention & FFN projections
    - TitansFastMemory (MAG fusion) updated online during Wake
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FastMemoryConfig, OLoRAConfig
from .fast_memory import TitansFastMemory
from .olora import OrthogonalLoRALinear


class SimpleWordTokenizer:
    """Lightweight deterministic word/punctuation tokenizer for reproducible benchmarks."""

    PAD_TOKEN = "<pad>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    UNK_TOKEN = "<unk>"

    def __init__(self) -> None:
        self.token_to_id: Dict[str, int] = {
            self.PAD_TOKEN: 0,
            self.BOS_TOKEN: 1,
            self.EOS_TOKEN: 2,
            self.UNK_TOKEN: 3,
        }
        self.id_to_token: Dict[int, str] = {v: k for k, v in self.token_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def bos_id(self) -> int:
        return 1

    @property
    def eos_id(self) -> int:
        return 2

    @staticmethod
    def _split(text: str) -> List[str]:
        return re.findall(r"[A-Za-z0-9àâäéèêëïîôöùûüç_'-]+|[.,!?;:=/->]", text.lower())

    def fit(self, texts: Iterable[str]) -> "SimpleWordTokenizer":
        for text in texts:
            for tok in self._split(text):
                if tok not in self.token_to_id:
                    idx = len(self.token_to_id)
                    self.token_to_id[tok] = idx
                    self.id_to_token[idx] = tok
        return self

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        ids = [self.bos_id] if add_bos else []
        for tok in self._split(text):
            ids.append(self.token_to_id.get(tok, 3))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        specials = {0, 1, 2}
        tokens = [
            self.id_to_token.get(int(i), self.UNK_TOKEN)
            for i in ids
            if not (skip_special and int(i) in specials)
        ]
        return " ".join(tokens)


@dataclass
class NanoLMConfig:
    vocab_size: int = 512
    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 2
    max_seq_len: int = 128
    olora: OLoRAConfig = field(default_factory=lambda: OLoRAConfig(rank=8, alpha=16.0, lambda_orth=0.5))
    fast_memory: FastMemoryConfig = field(default_factory=lambda: FastMemoryConfig(enabled=True, hidden_dim=96))


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: NanoLMConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads

        self.q_proj = OrthogonalLoRALinear(cfg.d_model, cfg.d_model, config=cfg.olora)
        self.k_proj = OrthogonalLoRALinear(cfg.d_model, cfg.d_model, config=cfg.olora)
        self.v_proj = OrthogonalLoRALinear(cfg.d_model, cfg.d_model, config=cfg.olora)
        self.o_proj = OrthogonalLoRALinear(cfg.d_model, cfg.d_model, config=cfg.olora)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(b, t, c)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: NanoLMConfig, use_fast_memory: bool = False) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn_up = OrthogonalLoRALinear(cfg.d_model, cfg.d_model * 2, config=cfg.olora)
        self.ffn_down = OrthogonalLoRALinear(cfg.d_model * 2, cfg.d_model, config=cfg.olora)
        self.fast_memory = (
            TitansFastMemory(cfg.d_model, config=cfg.fast_memory) if use_fast_memory else None
        )

    def forward(self, x: torch.Tensor, update_fast_memory: bool = False) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        if self.fast_memory is not None:
            x = self.fast_memory(x, update_memory=update_fast_memory)
        x = x + self.ffn_down(F.silu(self.ffn_up(self.norm2(x))))
        return x


class LazarusNanoLM(nn.Module):
    """Compact causal Transformer SLM with O-LoRA + TitansFastMemory."""

    def __init__(self, cfg: NanoLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        # Attach TitansFastMemory to the final Transformer block (MAG architecture)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(cfg, use_fast_memory=(i == cfg.n_layers - 1))
                for i in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def fast_memory_modules(self) -> List[TitansFastMemory]:
        return [b.fast_memory for b in self.blocks if b.fast_memory is not None]

    def set_mode_base_pretrain(self) -> None:
        """Unfreeze all base weights for initial pre-training."""
        for p in self.parameters():
            p.requires_grad = True

    def set_mode_continual_lora(self) -> None:
        """Freeze base weights; only active O-LoRA matrices (A, B) remain trainable."""
        for p in self.parameters():
            p.requires_grad = False
        for m in self.modules():
            if isinstance(m, OrthogonalLoRALinear):
                m.lora_a.requires_grad = True
                m.lora_b.requires_grad = True

    def forward(
        self,
        input_ids: torch.Tensor,
        update_fast_memory: bool = False,
    ) -> torch.Tensor:
        b, t = input_ids.shape
        if t > self.cfg.max_seq_len:
            input_ids = input_ids[:, -self.cfg.max_seq_len :]
            t = self.cfg.max_seq_len
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x, update_fast_memory=update_fast_memory)
        return self.lm_head(self.final_norm(x))

    @torch.no_grad()
    def compute_surprise(self, input_ids: torch.Tensor, pad_id: int = 0) -> float:
        """Compute token-level cross-entropy surprisal (higher = more novel)."""
        if input_ids.shape[1] < 2:
            return 0.0
        logits = self.forward(input_ids[:, :-1], update_fast_memory=False)
        targets = input_ids[:, 1:]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=pad_id,
        )
        return float(loss.item())

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 12,
        eos_id: int = 2,
        update_fast_memory: bool = False,
    ) -> List[int]:
        """Greedy autoregressive generation."""
        device = self.tok_emb.weight.device
        ids = list(prompt_ids)
        # First pass updates fast memory on prompt if requested
        x = torch.tensor([ids], dtype=torch.long, device=device)
        logits = self.forward(x, update_fast_memory=update_fast_memory)
        next_tok = int(logits[0, -1].argmax().item())
        ids.append(next_tok)
        if next_tok == eos_id:
            return ids

        for _ in range(max_new_tokens - 1):
            x = torch.tensor([ids[-self.cfg.max_seq_len :]], dtype=torch.long, device=device)
            logits = self.forward(x, update_fast_memory=False)
            next_tok = int(logits[0, -1].argmax().item())
            ids.append(next_tok)
            if next_tok == eos_id:
                break
        return ids

    def count_parameters(self) -> Tuple[int, int]:
        """Return (total_params, trainable_params)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable
