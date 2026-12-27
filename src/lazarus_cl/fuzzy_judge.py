"""Stage 3a: Multi-Criteria Fuzzy Judge & Active Inference Planner (Unverifiable Domains).

Extends Project Lazarus beyond formally verifiable Python code (`assert` tests) into
fuzzy, open-ended domains where no deterministic unit test exists.

Architecture (grounded in Mirror arXiv:2604.19809 & Active Inference arXiv:2608.19202):
  1. MultiCriteriaJudge: scores candidate answers on 4 orthogonal signals:
     - Grounding / evidence alignment (prevents unsupported fabrication)
     - Self-consistency across K sampled hypotheses (epistemic consensus)
     - Relevance to the query's core terms
     - Clarity & non-degeneracy
  2. ActiveInferencePlanner: computes epistemic uncertainty (disagreement + grounding gap)
     and decides between:
     - `accept_and_consolidate` (safe to store in episodic memory & Sleep)
     - `seek_evidence` (generates a targeted clarifying question / evidence request)
     - `reject` (blocks hallucinated or ungrounded answer from memory)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .episodic_memory import _hashed_bow_embedding

_STOPWORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of",
        "in", "on", "at", "for", "with", "by", "as", "it", "this", "that", "and",
        "or", "not", "what", "which", "who", "how", "why", "when", "where",
        "le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "est", "sont",
        "et", "ou", "en", "dans", "sur", "pour", "par", "avec", "que", "qui", "quoi",
    }
)


def _content_tokens(text: str) -> List[str]:
    raw = re.findall(r"[a-zA-Z0-9àâäéèêëïîôöùûüç_-]+", text.lower())
    return [t for t in raw if len(t) > 1 and t not in _STOPWORDS]


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


@dataclass
class CriterionBreakdown:
    """Detailed 4-criterion evaluation of a fuzzy/open-ended candidate."""

    grounding: float
    consistency: float
    relevance: float
    clarity: float
    aggregate: float
    epistemic_uncertainty: float


@dataclass
class JudgeVerdict:
    """Decision produced by MultiCriteriaJudge + ActiveInferencePlanner."""

    action: str  # "accept_and_consolidate" | "seek_evidence" | "reject"
    best_candidate: str
    scores: CriterionBreakdown
    clarifying_question: Optional[str] = None
    missing_terms: List[str] = field(default_factory=list)
    reason: str = ""


class MultiCriteriaJudge:
    """Evaluates open-ended responses without deterministic unit tests."""

    def __init__(
        self,
        accept_threshold: float = 0.65,
        seek_evidence_threshold: float = 0.35,
        uncertainty_seek_threshold: float = 0.42,
        rubric_fn: Optional[Callable[[str, str, Sequence[str]], float]] = None,
    ) -> None:
        self.accept_threshold = accept_threshold
        self.seek_evidence_threshold = seek_evidence_threshold
        self.uncertainty_seek_threshold = uncertainty_seek_threshold
        self.rubric_fn = rubric_fn

    def _score_grounding(self, candidate: str, evidence: Sequence[str]) -> Tuple[float, List[str]]:
        """Measure how well candidate claims are supported by provided evidence."""
        cand_toks = _content_tokens(candidate)
        if not cand_toks:
            return 0.0, []
        if not evidence:
            # No external evidence provided: neutral grounding (0.5) so active inference can flag gap
            return 0.5, []

        ev_text = " ".join(evidence)
        ev_set = set(_content_tokens(ev_text))
        if not ev_set:
            return 0.5, []

        supported = [t for t in cand_toks if t in ev_set]
        lexical_overlap = len(supported) / max(len(cand_toks), 1)

        # Penalize fabricated numbers that do not appear anywhere in evidence
        cand_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", candidate))
        ev_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", ev_text))
        ungrounded_nums = cand_nums - ev_nums
        num_penalty = 0.35 * min(len(ungrounded_nums), 2)

        ev_vec = _hashed_bow_embedding(ev_text)
        cand_vec = _hashed_bow_embedding(candidate)
        sem_sim = max(0.0, _cosine(ev_vec, cand_vec))

        score = max(0.0, min(1.0, 0.55 * lexical_overlap + 0.45 * sem_sim - num_penalty))
        unsupported = sorted(set(t for t in cand_toks if t not in ev_set))[:5]
        return round(score, 4), unsupported

    def _score_consistency(self, candidates: Sequence[str]) -> Tuple[int, float]:
        """Find consensus candidate and measure inter-sample agreement (0..1)."""
        cleaned = [c.strip() for c in candidates if c and c.strip()]
        if not cleaned:
            return 0, 0.0
        if len(cleaned) == 1:
            return 0, 0.55  # Single sample cannot prove multi-sample consensus

        vecs = [_hashed_bow_embedding(c) for c in cleaned]
        mean_sims: List[float] = []
        for i, vi in enumerate(vecs):
            sims = [max(0.0, _cosine(vi, vj)) for j, vj in enumerate(vecs) if i != j]
            mean_sims.append(sum(sims) / max(len(sims), 1))

        best_idx = int(np.argmax(mean_sims))
        consensus = float(mean_sims[best_idx])
        return best_idx, round(max(0.0, min(1.0, consensus)), 4)

    def _score_relevance(self, query: str, candidate: str) -> float:
        q_toks = set(_content_tokens(query))
        c_toks = set(_content_tokens(candidate))
        if not q_toks or not c_toks:
            return 0.0
        overlap = len(q_toks & c_toks) / max(len(q_toks), 1)
        sem = max(0.0, _cosine(_hashed_bow_embedding(query), _hashed_bow_embedding(candidate)))
        return round(max(0.0, min(1.0, 0.5 * overlap + 0.5 * sem)), 4)

    def _score_clarity(self, candidate: str) -> float:
        toks = candidate.strip().split()
        if len(toks) < 2:
            return 0.1
        unique_ratio = len(set(t.lower() for t in toks)) / len(toks)
        # Penalize degenerate repetition loops
        if unique_ratio < 0.35:
            return 0.15
        # Mildly penalize explicit uncertainty admissions so Active Inference catches them
        lower = candidate.lower()
        hedges = ("i don't know", "not sure", "unclear", "je ne sais pas", "incertain", "maybe")
        hedge_penalty = 0.25 if any(h in lower for h in hedges) else 0.0
        length_score = min(1.0, math.log1p(len(toks)) / math.log1p(25))
        return round(max(0.0, min(1.0, 0.5 * unique_ratio + 0.5 * length_score - hedge_penalty)), 4)

    def evaluate(
        self,
        query: str,
        candidates: Sequence[str],
        evidence: Sequence[str] = (),
    ) -> JudgeVerdict:
        """Score candidates across 4 criteria and decide accept / seek_evidence / reject."""
        cleaned = [c.strip() for c in candidates if c and c.strip()]
        if not cleaned:
            breakdown = CriterionBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
            return JudgeVerdict(
                action="reject",
                best_candidate="",
                scores=breakdown,
                reason="Empty candidate responses.",
            )

        best_idx, consistency = self._score_consistency(cleaned)
        best = cleaned[best_idx]
        grounding, unsupported = self._score_grounding(best, evidence)
        relevance = self._score_relevance(query, best)
        clarity = self._score_clarity(best)

        aggregate = 0.35 * grounding + 0.30 * consistency + 0.20 * relevance + 0.15 * clarity
        if self.rubric_fn is not None:
            ext = max(0.0, min(1.0, float(self.rubric_fn(query, best, evidence))))
            aggregate = 0.7 * aggregate + 0.3 * ext
        aggregate = round(max(0.0, min(1.0, aggregate)), 4)

        # Epistemic uncertainty rises when samples disagree OR external evidence is absent/weak
        no_evidence_penalty = 0.20 if not evidence else 0.0
        epistemic_uncertainty = round(
            max(0.0, min(1.0, 0.55 * (1.0 - consistency) + 0.45 * (1.0 - grounding) + no_evidence_penalty)),
            4,
        )

        breakdown = CriterionBreakdown(
            grounding=grounding,
            consistency=consistency,
            relevance=relevance,
            clarity=clarity,
            aggregate=aggregate,
            epistemic_uncertainty=epistemic_uncertainty,
        )

        # Active Inference decision rule:
        # 1. Strong aggregate + low epistemic uncertainty + grounded -> safe to consolidate
        if (
            aggregate >= self.accept_threshold
            and epistemic_uncertainty <= self.uncertainty_seek_threshold
            and grounding >= 0.45
        ):
            return JudgeVerdict(
                action="accept_and_consolidate",
                best_candidate=best,
                scores=breakdown,
                reason="High multi-criteria consensus and evidence grounding.",
            )

        # 2. Clear ungrounded hallucination (e.g. fabricated numbers against evidence, or confident ungrounded claim) -> reject
        if evidence and grounding < 0.25 and consistency >= 0.45:
            return JudgeVerdict(
                action="reject",
                best_candidate=best,
                scores=breakdown,
                missing_terms=unsupported,
                reason="Candidate contradicts or is ungrounded in provided evidence.",
            )

        # 3. Ambiguous / high epistemic uncertainty -> Active Inference: ask for evidence/clarification
        if aggregate >= self.seek_evidence_threshold or epistemic_uncertainty > self.uncertainty_seek_threshold:
            question = ActiveInferencePlanner.formulate_question(
                query=query,
                has_evidence=bool(evidence),
                consistency=consistency,
                unsupported_terms=unsupported,
            )
            return JudgeVerdict(
                action="seek_evidence",
                best_candidate=best,
                scores=breakdown,
                clarifying_question=question,
                missing_terms=unsupported,
                reason=(
                    f"High epistemic uncertainty ({epistemic_uncertainty:.2f}) — "
                    "active evidence gathering required before consolidation."
                ),
            )

        return JudgeVerdict(
            action="reject",
            best_candidate=best,
            scores=breakdown,
            missing_terms=unsupported,
            reason="Below minimum multi-criteria quality threshold.",
        )


class ActiveInferencePlanner:
    """Formulates targeted evidence-seeking questions to minimize epistemic uncertainty."""

    @staticmethod
    def formulate_question(
        query: str,
        has_evidence: bool,
        consistency: float,
        unsupported_terms: Sequence[str] = (),
    ) -> str:
        core_terms = _content_tokens(query)[:4]
        topic = " ".join(core_terms) if core_terms else query.strip()
        if not has_evidence:
            return (
                f"Manque de preuve vérifiable sur « {topic} » : "
                "peux-tu fournir une source, un critère ou un exemple concret ?"
            )
        if consistency < 0.45:
            return (
                f"Mes hypothèses divergent sur « {topic} » (cohérence={consistency:.2f}) : "
                "quel critère ou quelle contrainte doit primer ?"
            )
        if unsupported_terms:
            terms_str = ", ".join(unsupported_terms[:3])
            return (
                f"Certains éléments ({terms_str}) ne sont pas confirmés par les preuves sur « {topic} » : "
                "peux-tu confirmer ou préciser ?"
            )
        return f"Peux-tu préciser le contexte attendu pour « {topic} » avant que je consolide cette règle ?"
