"""Stage 2 (Identification): Architectural Metacognition & Active Inference Monitor.

References:
    - Mirror (arXiv:2604.19809) & Limits of Metacognitive Monitoring (arXiv:2609.34864):
      Verbal self-reported confidence is near-random (AUROC ~0.516). Reliable gap
      identification requires objective architectural signals.
    - R-Zero (arXiv:2508.05004): Self-consistency variance measures solver uncertainty.
    - Active Inference as Context Acquisition (arXiv:2608.19202): Epistemic value
      guides when to explore/learn vs. when to commit to an answer.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .nano_lm import LazarusNanoLM, SimpleWordTokenizer


@dataclass
class GapDiagnosis:
    """Objective metacognitive assessment of whether the model knows how to solve a problem."""

    query: str
    system1_answer: str
    mean_token_entropy: float
    self_consistency: float
    verifier_passed: Optional[bool]
    epistemic_uncertainty: float
    expected_info_gain: float
    decision: str  # "SOLVE_SYSTEM1" | "LEARN_AUTONOMOUSLY"
    reason: str


class MetacognitiveMonitor:
    """Architectural gap detector combining logit entropy, self-consistency, and verification."""

    def __init__(
        self,
        entropy_threshold: float = 1.15,
        consistency_threshold: float = 0.70,
        n_rollouts: int = 4,
        rollout_temperature: float = 0.7,
    ) -> None:
        self.entropy_threshold = entropy_threshold
        self.consistency_threshold = consistency_threshold
        self.n_rollouts = n_rollouts
        self.rollout_temperature = rollout_temperature

    @torch.no_grad()
    def _sample_rollout(
        self,
        model: LazarusNanoLM,
        tokenizer: SimpleWordTokenizer,
        prompt_ids: List[int],
        max_new_tokens: int = 8,
    ) -> tuple[str, float]:
        """Generate one stochastic answer and compute mean predictive entropy."""
        device = model.tok_emb.weight.device
        ids = list(prompt_ids)
        entropies: List[float] = []

        for _ in range(max_new_tokens):
            x = torch.tensor([ids[-model.cfg.max_seq_len :]], dtype=torch.long, device=device)
            logits = model(x, update_fast_memory=False)[0, -1]
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            ent = float(-(probs * log_probs).sum().item())
            entropies.append(ent)

            if self.rollout_temperature > 0.0:
                sample_probs = F.softmax(logits / self.rollout_temperature, dim=-1)
                next_tok = int(torch.multinomial(sample_probs, num_samples=1).item())
            else:
                next_tok = int(logits.argmax().item())
            ids.append(next_tok)
            if next_tok == tokenizer.eos_id:
                break

        answer = tokenizer.decode(ids[len(prompt_ids) :], skip_special=True).strip()
        mean_ent = sum(entropies) / max(len(entropies), 1)
        return answer, mean_ent

    def diagnose(
        self,
        model: LazarusNanoLM,
        tokenizer: SimpleWordTokenizer,
        query: str,
        greedy_answer: str,
        verifier: Optional[Callable[[str], bool]] = None,
        max_new_tokens: int = 8,
    ) -> GapDiagnosis:
        """Identify objectively whether the model can solve `query` or has a knowledge gap."""
        model.eval()
        prompt = f"Q: {query.strip()} A:"
        prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)

        rollout_answers: List[str] = []
        rollout_entropies: List[float] = []
        for _ in range(self.n_rollouts):
            ans, ent = self._sample_rollout(model, tokenizer, prompt_ids, max_new_tokens=max_new_tokens)
            rollout_answers.append(ans)
            rollout_entropies.append(ent)

        mean_entropy = sum(rollout_entropies) / max(len(rollout_entropies), 1)
        counts = Counter(rollout_answers)
        top_count = counts.most_common(1)[0][1] if counts else 0
        consistency = top_count / max(len(rollout_answers), 1)

        verifier_passed: Optional[bool] = None
        if verifier is not None:
            try:
                verifier_passed = bool(verifier(greedy_answer))
            except Exception:
                verifier_passed = False

        # Epistemic uncertainty combines normalized entropy & disagreement (Active Inference)
        norm_ent = min(1.0, mean_entropy / max(math.log(max(tokenizer.vocab_size, 2)), 1e-6))
        disagreement = 1.0 - consistency
        epistemic_uncertainty = round(0.55 * norm_ent + 0.45 * disagreement, 4)

        # Decision logic: architectural constraints override any overconfident single guess
        reasons: List[str] = []
        if verifier_passed is False:
            reasons.append("verifier_failed")
        if mean_entropy > self.entropy_threshold:
            reasons.append(f"high_entropy({mean_entropy:.2f}>{self.entropy_threshold:.2f})")
        if consistency < self.consistency_threshold:
            reasons.append(f"low_consistency({consistency:.2f}<{self.consistency_threshold:.2f})")

        # If a verifier explicitly confirms the greedy answer AND uncertainty is acceptable -> System 1
        if verifier_passed is True and mean_entropy <= self.entropy_threshold * 1.5:
            decision = "SOLVE_SYSTEM1"
            reason = "verified_system1_confident"
            expected_info_gain = 0.0
        elif reasons:
            decision = "LEARN_AUTONOMOUSLY"
            reason = ", ".join(reasons)
            # Active Inference: higher epistemic uncertainty => higher expected info gain from learning
            expected_info_gain = round(min(1.0, epistemic_uncertainty + (0.35 if verifier_passed is False else 0.0)), 4)
        else:
            decision = "SOLVE_SYSTEM1"
            reason = "low_entropy_high_consistency"
            expected_info_gain = round(epistemic_uncertainty * 0.2, 4)

        return GapDiagnosis(
            query=query,
            system1_answer=greedy_answer,
            mean_token_entropy=round(mean_entropy, 4),
            self_consistency=round(consistency, 4),
            verifier_passed=verifier_passed,
            epistemic_uncertainty=epistemic_uncertainty,
            expected_info_gain=expected_info_gain,
            decision=decision,
            reason=reason,
        )
