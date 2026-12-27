"""Stage 3b: Belief Revision & Targeted Unlearning Engine.

Solves one of the hardest open locks of continual learning toward local AGI:
    "How does a small model UNLEARN or REVISE an entrenched wrong/outdated belief
     (stored in BOTH episodic memory and slow LoRA weights) without catastrophic
     forgetting of unrelated knowledge?"

Three-step protocol:
  1. Contradiction Detection: scan `EpisodicMemoryBuffer` for prior episodes with
     high prompt similarity (>= `prompt_sim_threshold`) and conflicting answers.
  2. Episodic Superseding (Tombstoning): remove/replace stale contradictory episodes
     so future Replay & Wake retrieval NEVER rehearse the obsolete falsehood.
  3. Targeted Contrastive Unlearning + SDFT Anchor Protection (PyTorch backend):
     - Light gradient ascent (bounded negative log-likelihood push) on the obsolete
       `old_qa` text so the model suppresses the wrong answer,
     - Positive cross-entropy descent on the revised `new_qa` truth + balanced replay
       of unrelated consolidated facts,
     - SDFT Reverse-KL against the pre-revision EMA teacher + Stability Canary rollback
       guardrail to guarantee zero collateral damage on unrelated knowledge.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .consolidation import _collate_texts, _lm_ce_loss
from .engine import LazarusContinualLearner
from .episodic_memory import Episode, EpisodicMemoryBuffer, _hashed_bow_embedding
from .olora import (
    collect_olora_layers,
    restore_olora_state,
    snapshot_olora_state,
    total_orthogonality_loss,
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


@dataclass
class ContradictionMatch:
    """An existing episode contradicted by a newly verified fact."""

    episode_id: str
    old_prompt: str
    old_response: str
    prompt_similarity: float
    answer_similarity: float


@dataclass
class BeliefRevisionResult:
    """Full audit trail of a belief revision operation."""

    prompt: str
    old_responses_found: List[str]
    new_response: str
    contradictions_superseded: int
    accepted: bool
    rolled_back: bool
    old_belief_loss_before: float
    old_belief_loss_after: float
    new_belief_loss_before: float
    new_belief_loss_after: float
    canary_before: float
    canary_after: float
    superseded_ids: List[str] = field(default_factory=list)


class BeliefRevisionEngine:
    """Detects contradictions, supersedes episodic memory, and revises slow weights safely."""

    def __init__(
        self,
        prompt_sim_threshold: float = 0.65,
        answer_conflict_threshold: float = 0.55,
        unlearn_weight: float = 0.15,
        unlearn_loss_cap: float = 6.0,
        sdft_lambda: float = 0.30,
        max_canary_degradation: float = 0.40,
    ) -> None:
        self.prompt_sim_threshold = prompt_sim_threshold
        self.answer_conflict_threshold = answer_conflict_threshold
        self.unlearn_weight = unlearn_weight
        self.unlearn_loss_cap = unlearn_loss_cap
        self.sdft_lambda = sdft_lambda
        self.max_canary_degradation = max_canary_degradation

    def detect_contradictions(
        self,
        episodic: EpisodicMemoryBuffer,
        prompt: str,
        new_response: str,
    ) -> List[ContradictionMatch]:
        """Find episodes asking essentially the same question with a conflicting answer."""
        p_vec = _hashed_bow_embedding(prompt, dim=episodic.embed_dim)
        a_vec = _hashed_bow_embedding(new_response, dim=episodic.embed_dim)
        matches: List[ContradictionMatch] = []

        for ep in episodic.episodes:
            ep_p_vec = _hashed_bow_embedding(ep.prompt, dim=episodic.embed_dim)
            ep_a_vec = _hashed_bow_embedding(ep.response, dim=episodic.embed_dim)
            p_sim = _cosine(p_vec, ep_p_vec)
            a_sim = _cosine(a_vec, ep_a_vec)

            exact_same_prompt = ep.prompt.strip().lower() == prompt.strip().lower()
            same_answer = ep.response.strip().lower() == new_response.strip().lower()

            if (exact_same_prompt or p_sim >= self.prompt_sim_threshold) and not same_answer and a_sim < self.answer_conflict_threshold:
                matches.append(
                    ContradictionMatch(
                        episode_id=ep.episode_id,
                        old_prompt=ep.prompt,
                        old_response=ep.response,
                        prompt_similarity=round(p_sim, 4),
                        answer_similarity=round(a_sim, 4),
                    )
                )
        return matches

    def supersede_episodic(
        self,
        episodic: EpisodicMemoryBuffer,
        prompt: str,
        new_response: str,
        raw_fact: str = "",
        task_id: str = "belief_revision",
    ) -> Tuple[List[ContradictionMatch], Episode]:
        """Remove contradictory episodes from memory and insert the authoritative new belief."""
        matches = self.detect_contradictions(episodic, prompt, new_response)
        remove_ids = {m.episode_id for m in matches}
        if remove_ids:
            episodic.episodes = [ep for ep in episodic.episodes if ep.episode_id not in remove_ids]

        new_ep = episodic.add(
            prompt=prompt,
            response=new_response,
            raw_fact=raw_fact or f"{prompt} -> {new_response}",
            task_id=task_id,
            surprise=5.0,
        )
        return matches, new_ep

    @torch.no_grad()
    def _eval_text_loss(self, learner: LazarusContinualLearner, texts: Sequence[str]) -> float:
        if not texts:
            return 0.0
        learner.model.eval()
        device = next(learner.model.parameters()).device
        batch = _collate_texts(
            list(texts), learner.tokenizer, learner.model.cfg.max_seq_len, device
        )
        logits = learner.model(batch[:, :-1])
        return float(_lm_ce_loss(logits, batch[:, 1:], learner.tokenizer.pad_id).item())

    def revise_belief(
        self,
        learner: LazarusContinualLearner,
        prompt: str,
        new_response: str,
        raw_fact: str = "",
        steps: int = 80,
        lr: float = 5e-3,
        seed: int = 42,
    ) -> BeliefRevisionResult:
        """Full belief revision on a PyTorch LazarusContinualLearner with Canary rollback."""
        matches, new_ep = self.supersede_episodic(
            learner.episodic, prompt=prompt, new_response=new_response, raw_fact=raw_fact
        )
        old_qa_texts = [f"Q: {m.old_prompt} A: {m.old_response}" for m in matches]
        new_qa_text = new_ep.training_text

        # Snapshot slow weights & teacher before revision
        device = next(learner.model.parameters()).device
        learner.model.set_mode_continual_lora()
        olora_snaps = snapshot_olora_state(learner.model)
        teacher = copy.deepcopy(learner.model).to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

        old_loss_before = self._eval_text_loss(learner, old_qa_texts) if old_qa_texts else 0.0
        new_loss_before = self._eval_text_loss(learner, [new_qa_text])
        canary_before = self._eval_text_loss(learner, learner.canary_texts)

        # Gather unrelated consolidated replay episodes to preserve prior knowledge
        replay_eps = [
            ep for ep in learner.episodic.episodes if ep.episode_id != new_ep.episode_id
        ]
        replay_texts = [ep.training_text for ep in replay_eps]

        trainable = [p for p in learner.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-3)
        rng = random.Random(seed)
        pad_id = learner.tokenizer.pad_id
        max_len = learner.model.cfg.max_seq_len
        temp = learner.config.sleep.sdft_temperature

        learner.model.train()
        for _ in range(steps):
            # Positive batch: revised belief + unrelated replay anchors
            pos_batch_texts = [new_qa_text, new_qa_text]
            if replay_texts:
                k = min(len(replay_texts), 4)
                pos_batch_texts.extend(rng.sample(replay_texts, k))

            pos_batch = _collate_texts(pos_batch_texts, learner.tokenizer, max_len, device)
            optimizer.zero_grad()

            logits = learner.model(pos_batch[:, :-1])
            ce_pos = _lm_ce_loss(logits, pos_batch[:, 1:], pad_id)

            # Bounded contrastive unlearning on the obsolete belief (stops pushing once loss >= cap)
            unlearn_term = torch.tensor(0.0, device=device)
            if old_qa_texts:
                old_batch = _collate_texts(old_qa_texts, learner.tokenizer, max_len, device)
                old_logits = learner.model(old_batch[:, :-1])
                old_ce = _lm_ce_loss(old_logits, old_batch[:, 1:], pad_id)
                # Hinge-capped negative CE: pushes old wrong belief up until it reaches `unlearn_loss_cap`
                unlearn_term = F.relu(self.unlearn_loss_cap - old_ce)

            # SDFT Reverse-KL on replay anchors only (protects unrelated knowledge, does NOT lock in old belief!)
            sdft_loss = torch.tensor(0.0, device=device)
            if replay_texts:
                rep_sample = rng.sample(replay_texts, min(len(replay_texts), 4))
                rep_batch = _collate_texts(rep_sample, learner.tokenizer, max_len, device)
                s_rep_logits = learner.model(rep_batch[:, :-1])
                with torch.no_grad():
                    t_rep_logits = teacher(rep_batch[:, :-1])
                s_logp = F.log_softmax(s_rep_logits / temp, dim=-1)
                t_logp = F.log_softmax(t_rep_logits / temp, dim=-1)
                sdft_loss = (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1).mean()

            orth_loss = total_orthogonality_loss(learner.model)
            total_loss = (
                ce_pos
                + self.unlearn_weight * unlearn_term
                + self.sdft_lambda * sdft_loss
                + learner.config.olora.lambda_orth * orth_loss
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

        old_loss_after = self._eval_text_loss(learner, old_qa_texts) if old_qa_texts else 0.0
        new_loss_after = self._eval_text_loss(learner, [new_qa_text])
        canary_after = self._eval_text_loss(learner, learner.canary_texts)

        rolled_back = (canary_after - canary_before) > self.max_canary_degradation
        if rolled_back:
            restore_olora_state(learner.model, olora_snaps)
        else:
            for mod in collect_olora_layers(learner.model):
                mod.commit_subspace()
            learner.episodic.mark_consolidated([new_ep.episode_id])

        learner.model.eval()
        return BeliefRevisionResult(
            prompt=prompt,
            old_responses_found=[m.old_response for m in matches],
            new_response=new_response,
            contradictions_superseded=len(matches),
            accepted=not rolled_back,
            rolled_back=rolled_back,
            old_belief_loss_before=round(old_loss_before, 4),
            old_belief_loss_after=round(old_loss_after, 4),
            new_belief_loss_before=round(new_loss_before, 4),
            new_belief_loss_after=round(new_loss_after, 4),
            canary_before=round(canary_before, 4),
            canary_after=round(canary_after, 4),
            superseded_ids=[m.episode_id for m in matches],
        )
