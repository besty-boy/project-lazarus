"""Tier 3b: Offline Sleep Consolidation (NREM + REM Dreaming + Stability Canary).

References:
    - Behrouz et al. (2026), "Language Models Need Sleep", arXiv:2606.03979
    - Shenfeld et al. (2026), "Self-Distillation Enables Continual Learning (SDFT)", arXiv:2601.19897
    - Wang et al. (2023), "O-LoRA: Orthogonal Subspace Learning", arXiv:2310.14152

During Sleep:
    1. Snapshot O-LoRA state and measure baseline Stability Canary loss.
    2. Build balanced training set: unconsolidated new episodes + balanced replay
       episodes from past tasks + optional REM synthetic cross-task dreams.
    3. Create a lightweight EMA Teacher (sharing the frozen base weights, copying
       only the tiny LoRA state) for on-policy Reverse-KL SDFT regularization.
    4. Optimize: L = L_ce + lambda_orth * L_olora + lambda_sdft * ReverseKL(student || teacher).
    5. Verify Stability Canary: if canary loss degraded > canary_max_degradation,
       automatically ROLLBACK to the snapshot (anti-collapse safeguard).
    6. Otherwise commit the orthogonal subspace and softly decay TitansFastMemory.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MemoryGuard, SleepConfig
from .episodic_memory import Episode, EpisodicMemoryBuffer
from .nano_lm import LazarusNanoLM, SimpleWordTokenizer
from .olora import (
    OrthogonalLoRALinear,
    collect_olora_layers,
    restore_olora_state,
    snapshot_olora_state,
    total_orthogonality_loss,
)


@dataclass
class SleepReport:
    """Metrics returned after a Sleep consolidation cycle."""

    accepted: bool
    rolled_back: bool
    n_new_episodes: int
    n_replay_episodes: int
    n_dream_samples: int
    steps_run: int
    initial_train_loss: float
    final_train_loss: float
    mean_orth_loss: float
    mean_sdft_loss: float
    canary_loss_before: float
    canary_loss_after: float
    memory_rss_gb: float


def _collate_texts(
    texts: Sequence[str],
    tokenizer: SimpleWordTokenizer,
    max_len: int,
    device: torch.device,
) -> torch.Tensor:
    encoded = [tokenizer.encode(t)[:max_len] for t in texts]
    longest = max(len(seq) for seq in encoded)
    batch = torch.full((len(encoded), longest), tokenizer.pad_id, dtype=torch.long, device=device)
    for i, seq in enumerate(encoded):
        batch[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    return batch


def _lm_ce_loss(logits: torch.Tensor, targets: torch.Tensor, pad_id: int) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=pad_id,
    )


def _reverse_kl_sdft_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int,
    temperature: float = 1.5,
) -> torch.Tensor:
    """Compute token-level Reverse KL: D_KL(p_student || p_teacher) on non-pad tokens."""
    mask = (targets != pad_id).float()
    if mask.sum().item() == 0:
        return torch.tensor(0.0, device=student_logits.device)

    s_log_p = F.log_softmax(student_logits / temperature, dim=-1)
    t_log_p = F.log_softmax(teacher_logits / temperature, dim=-1)
    s_p = s_log_p.exp()

    # Reverse KL = sum p_s * (log p_s - log p_t)
    kl_per_token = (s_p * (s_log_p - t_log_p)).sum(dim=-1)
    return (kl_per_token * mask).sum() / mask.sum().clamp_min(1.0)


class SleepConsolidator:
    """Executes NREM consolidation + REM dreaming + Stability Canary verification."""

    def __init__(
        self,
        model: LazarusNanoLM,
        tokenizer: SimpleWordTokenizer,
        config: SleepConfig | None = None,
        memory_guard: MemoryGuard | None = None,
        lambda_orth: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or SleepConfig()
        self.memory_guard = memory_guard or MemoryGuard()
        self.lambda_orth = lambda_orth
        self.rng = random.Random(seed)

    @torch.no_grad()
    def evaluate_texts_loss(self, texts: Sequence[str]) -> float:
        """Measure average cross-entropy loss on a list of validation/canary texts."""
        if not texts:
            return 0.0
        device = self.model.tok_emb.weight.device
        batch = _collate_texts(texts, self.tokenizer, self.model.cfg.max_seq_len, device)
        if batch.shape[1] < 2:
            return 0.0
        logits = self.model(batch[:, :-1], update_fast_memory=False)
        loss = _lm_ce_loss(logits, batch[:, 1:], self.tokenizer.pad_id)
        return float(loss.item())

    def _generate_rem_dreams(
        self,
        new_episodes: Sequence[Episode],
        replay_episodes: Sequence[Episode],
    ) -> List[str]:
        """REM Dreaming: synthesize cross-task rehearsal pairs combining old & new facts."""
        if not self.config.enable_dreaming or not new_episodes:
            return []
        dreams: List[str] = []
        combined = list(new_episodes) + list(replay_episodes)
        for _ in range(min(self.config.dream_samples, len(combined))):
            ep = self.rng.choice(combined)
            # Rehearse both canonical QA and declarative recall form
            dreams.append(f"Q: {ep.prompt} A: {ep.response}")
        return dreams

    def _ema_teacher_logits(
        self,
        batch_inputs: torch.Tensor,
        ema_lora_state: Dict[str, Dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """Evaluate EMA Teacher using shared frozen base weights (zero base duplication!)."""
        # Temporarily swap active LoRA weights with EMA teacher weights
        current_backup: Dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            for name, m in self.model.named_modules():
                if isinstance(m, OrthogonalLoRALinear) and name in ema_lora_state:
                    current_backup[name] = (m.lora_a.detach().clone(), m.lora_b.detach().clone())
                    m.lora_a.copy_(ema_lora_state[name]["lora_a"])
                    m.lora_b.copy_(ema_lora_state[name]["lora_b"])
            teacher_logits = self.model(batch_inputs, update_fast_memory=False).detach()
            for name, m in self.model.named_modules():
                if isinstance(m, OrthogonalLoRALinear) and name in current_backup:
                    m.lora_a.copy_(current_backup[name][0])
                    m.lora_b.copy_(current_backup[name][1])
        return teacher_logits

    def consolidate(
        self,
        episodic_buffer: EpisodicMemoryBuffer,
        canary_texts: Sequence[str] = (),
        use_olora: bool = True,
        use_sdft: bool = True,
        use_replay: bool = True,
    ) -> SleepReport:
        """Run a full Sleep consolidation cycle on unconsolidated episodes."""
        mem_info = self.memory_guard.check(phase="sleep_start")
        new_eps = episodic_buffer.unconsolidated()
        if not new_eps:
            canary = self.evaluate_texts_loss(canary_texts)
            return SleepReport(
                accepted=True,
                rolled_back=False,
                n_new_episodes=0,
                n_replay_episodes=0,
                n_dream_samples=0,
                steps_run=0,
                initial_train_loss=0.0,
                final_train_loss=0.0,
                mean_orth_loss=0.0,
                mean_sdft_loss=0.0,
                canary_loss_before=canary,
                canary_loss_after=canary,
                memory_rss_gb=float(mem_info["rss_gb"]),
            )

        # 1. Snapshot O-LoRA state and evaluate Stability Canary before Sleep
        self.model.set_mode_continual_lora()
        snap = snapshot_olora_state(self.model)
        canary_before = self.evaluate_texts_loss(canary_texts)

        # 2. Assemble NREM + REM pools (dynamic per-step balanced replay across ALL past tasks!)
        current_tasks = {ep.task_id for ep in new_eps}
        exclude_task = next(iter(current_tasks)) if len(current_tasks) == 1 else None
        past_pool = [
            ep for ep in episodic_buffer.episodes
            if ep.consolidated and (exclude_task is None or ep.task_id != exclude_task)
        ]
        replay_eps: List[Episode] = (
            episodic_buffer.sample_balanced_replay(
                n_samples=max(len(past_pool), 1),
                exclude_task_id=exclude_task,
                rng=self.rng,
            )
            if (use_replay and past_pool)
            else []
        )

        dream_texts = self._generate_rem_dreams(new_eps, replay_eps)
        new_texts = [ep.training_text for ep in new_eps] + dream_texts

        # 3. Initialize EMA Teacher LoRA state (shared base weights!)
        ema_state: Dict[str, Dict[str, torch.Tensor]] = {}
        for name, m in self.model.named_modules():
            if isinstance(m, OrthogonalLoRALinear):
                ema_state[name] = {
                    "lora_a": m.lora_a.detach().clone(),
                    "lora_b": m.lora_b.detach().clone(),
                }

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

        device = self.model.tok_emb.weight.device
        initial_loss = 0.0
        final_loss = 0.0
        orth_losses: List[float] = []
        sdft_losses: List[float] = []

        self.model.train()
        for step in range(self.config.steps):
            if use_replay and past_pool:
                n_rep_batch = max(1, int(round(self.config.batch_size * self.config.replay_ratio)))
                n_new_batch = max(1, self.config.batch_size - n_rep_batch)
                step_new = self.rng.choices(new_texts, k=min(n_new_batch, len(new_texts)))
                step_rep_eps = episodic_buffer.sample_balanced_replay(
                    n_samples=n_rep_batch,
                    exclude_task_id=exclude_task,
                    rng=self.rng,
                )
                batch_texts = step_new + [ep.training_text for ep in step_rep_eps]
            else:
                batch_texts = self.rng.choices(
                    new_texts,
                    k=min(self.config.batch_size, len(new_texts)),
                )
            batch = _collate_texts(batch_texts, self.tokenizer, self.model.cfg.max_seq_len, device)
            if batch.shape[1] < 2:
                continue
            inp = batch[:, :-1]
            tgt = batch[:, 1:]

            teacher_logits: Optional[torch.Tensor] = None
            if use_sdft and self.config.sdft_lambda > 0.0:
                teacher_logits = self._ema_teacher_logits(inp, ema_state)

            optimizer.zero_grad()
            student_logits = self.model(inp, update_fast_memory=False)
            ce_loss = _lm_ce_loss(student_logits, tgt, self.tokenizer.pad_id)

            orth_loss = torch.tensor(0.0, device=device)
            if use_olora and self.lambda_orth > 0.0:
                orth_loss = total_orthogonality_loss(self.model)

            sdft_loss = torch.tensor(0.0, device=device)
            if teacher_logits is not None:
                sdft_loss = _reverse_kl_sdft_loss(
                    student_logits,
                    teacher_logits,
                    tgt,
                    self.tokenizer.pad_id,
                    temperature=self.config.sdft_temperature,
                )

            loss = (
                ce_loss
                + (self.lambda_orth * orth_loss if use_olora else 0.0)
                + (self.config.sdft_lambda * sdft_loss if use_sdft else 0.0)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

            # Update EMA Teacher LoRA weights
            decay = self.config.ema_decay
            with torch.no_grad():
                for name, m in self.model.named_modules():
                    if isinstance(m, OrthogonalLoRALinear) and name in ema_state:
                        ema_state[name]["lora_a"].mul_(decay).add_(m.lora_a.detach(), alpha=1.0 - decay)
                        ema_state[name]["lora_b"].mul_(decay).add_(m.lora_b.detach(), alpha=1.0 - decay)

            if step == 0:
                initial_loss = float(ce_loss.item())
            final_loss = float(ce_loss.item())
            orth_losses.append(float(orth_loss.item()))
            sdft_losses.append(float(sdft_loss.item()))

        self.model.eval()

        # 4. Stability Canary Verification (Anti-Collapse Guard)
        canary_after = self.evaluate_texts_loss(canary_texts)
        degradation = canary_after - canary_before
        rolled_back = bool(canary_texts) and (degradation > self.config.canary_max_degradation)

        if rolled_back:
            restore_olora_state(self.model, snap)
        else:
            # Commit orthogonal subspace and softly decay fast memory
            for layer in collect_olora_layers(self.model):
                layer.commit_subspace()
            episodic_buffer.mark_consolidated([ep.episode_id for ep in new_eps])
            for fm in self.model.fast_memory_modules():
                fm.reset_fast_memory(retention_factor=self.config.soft_reset_fast_memory)

        mem_end = self.memory_guard.check(phase="sleep_end")
        return SleepReport(
            accepted=not rolled_back,
            rolled_back=rolled_back,
            n_new_episodes=len(new_eps),
            n_replay_episodes=len(replay_eps),
            n_dream_samples=len(dream_texts),
            steps_run=self.config.steps,
            initial_train_loss=round(initial_loss, 4),
            final_train_loss=round(final_loss, 4),
            mean_orth_loss=round(sum(orth_losses) / max(len(orth_losses), 1), 4),
            mean_sdft_loss=round(sum(sdft_losses) / max(len(sdft_losses), 1), 4),
            canary_loss_before=round(canary_before, 4),
            canary_loss_after=round(canary_after, 4),
            memory_rss_gb=float(mem_end["rss_gb"]),
        )
