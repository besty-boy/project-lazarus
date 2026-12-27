"""LazarusMind: Autonomous 4-Stage Cognitive Loop.

Implements the complete human-like autonomous learning cycle:
    1. UN PROBLÈME     : Receive a novel problem (optionally with a few input/output clues)
    2. IDENTIFICATION  : Architectural Metacognition (System 0 -> System 1 -> GapDiagnosis)
    3. APPRENTISSAGE   : Autonomous Self-Play Curriculum (AZR / R-Zero) + System 2 Hypothesis
                         Search verified against environment + Sleep consolidation (S2 -> S1)
    4. SOLUTION        : Verified resolution + Skill Crystallization (S2 -> S0)

Designed to plug directly into `LazarusContinualLearner` (PyTorch) or `MLXLazarusAgent` (M5 Pro).
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .consolidation import SleepReport
from .engine import LazarusContinualLearner
from .metacognition import GapDiagnosis, MetacognitiveMonitor
from .skill_library import CrystallizedSkill, SkillLibrary, safe_eval_expr


@dataclass
class Problem:
    """A task or novel rule problem submitted to LazarusMind."""

    problem_id: str
    domain: str
    query: str
    pattern_prefix: str = ""
    examples: List[Tuple[List[int], int]] = field(default_factory=list)
    verifier: Optional[Callable[[str], bool]] = None


@dataclass
class CognitiveTrace:
    """Full structured trace of the 4-stage autonomous cognitive cycle."""

    problem_id: str
    domain: str
    query: str
    stage2_identification: Optional[GapDiagnosis]
    stage3_learning_triggered: bool
    stage3_discovered_rule: Optional[str]
    stage3_curriculum_generated: int
    stage3_sleep_report: Optional[SleepReport]
    stage4_solution: str
    stage4_verified: Optional[bool]
    system_used: str  # "system0_skill" | "system1_weights" | "system2_autonomous_learning"
    crystallized_s0: bool
    elapsed_ms: float


# Candidate symbolic hypothesis space for System 2 rule induction (sandboxed AST expressions)
DEFAULT_HYPOTHESIS_LIBRARY: List[str] = [
    "a + b",
    "a - b",
    "a * b",
    "2 * a + b",
    "a + 2 * b",
    "2 * a - b",
    "3 * a + b",
    "a * a + b",
    "a * a - b",
    "a * b + a",
    "a * b + b",
    "a * b - a",
    "a * b - b",
    "(a + b) * 2",
    "(a - b) * 2",
    "a * a + b * b",
    "max(a, b) + min(a, b) * 2",
    "abs(a - b) * 3",
]


class CurriculumProposer:
    """AZR / R-Zero inspired autonomous curriculum generator.

    Given a discovered rule (verified on examples), synthesizes diverse, grounded
    practice Q&A episodes in the Zone of Proximal Development so the SLM can
    consolidate the skill into its System 1 weights via Sleep (S2 -> S1) WITHOUT
    ever seeing the held-out test inputs!
    """

    def __init__(
        self,
        hypothesis_space: Optional[Sequence[str]] = None,
        seed: int = 42,
    ) -> None:
        self.hypothesis_space = list(hypothesis_space or DEFAULT_HYPOTHESIS_LIBRARY)
        self.rng = random.Random(seed)

    def induce_rule(self, examples: Sequence[Tuple[List[int], int]]) -> Optional[str]:
        """System 2 search: find the simplest sandboxed rule matching 100% of examples."""
        if not examples:
            return None
        for expr in self.hypothesis_space:
            matched = True
            for args, expected in examples:
                env = {"a": int(args[0]), "b": int(args[1])} if len(args) >= 2 else {"a": int(args[0])}
                try:
                    if safe_eval_expr(expr, env) != int(expected):
                        matched = False
                        break
                except Exception:
                    matched = False
                    break
            if matched:
                return expr
        return None

    def generate_self_play_curriculum(
        self,
        domain: str,
        pattern_prefix: str,
        rule_expr: str,
        n_exercises: int = 12,
        exclude_pairs: Optional[Sequence[Tuple[int, int]]] = None,
        value_range: Tuple[int, int] = (1, 9),
    ) -> List[Tuple[str, str]]:
        """Generate verified (query, answer) practice exercises with ZERO human labels."""
        excluded = set(exclude_pairs or ())
        exercises: List[Tuple[str, str]] = []
        seen: set[Tuple[int, int]] = set()
        attempts = 0

        while len(exercises) < n_exercises and attempts < n_exercises * 10:
            attempts += 1
            a = self.rng.randint(value_range[0], value_range[1])
            b = self.rng.randint(value_range[0], value_range[1])
            if (a, b) in excluded or (a, b) in seen:
                continue
            try:
                ans = safe_eval_expr(rule_expr, {"a": a, "b": b})
            except Exception:
                continue
            seen.add((a, b))
            q = f"{pattern_prefix} {a} {b}".strip()
            exercises.append((q, str(ans)))

        return exercises


class LazarusMind:
    """Full autonomous cognitive agent: Problem -> Identification -> Learning -> Solution."""

    def __init__(
        self,
        learner: LazarusContinualLearner,
        monitor: Optional[MetacognitiveMonitor] = None,
        skill_library: Optional[SkillLibrary] = None,
        proposer: Optional[CurriculumProposer] = None,
        enable_system0: bool = True,
    ) -> None:
        self.learner = learner
        self.monitor = monitor if monitor is not None else MetacognitiveMonitor()
        self.skills = skill_library if skill_library is not None else SkillLibrary()
        self.proposer = proposer if proposer is not None else CurriculumProposer(seed=learner.config.seed)
        self.enable_system0 = enable_system0
        self.traces: List[CognitiveTrace] = []

    def solve_autonomously(
        self,
        problem: Problem,
        curriculum_size: int = 12,
        consolidate_s1: bool = True,
    ) -> CognitiveTrace:
        """Execute the 4-stage loop on `problem` without receiving the test answer."""
        t0 = time.perf_counter()

        # ------------------------------------------------------------------
        # STAGE 1 & 2a: Try System 0 (already crystallized verified skill)
        # ------------------------------------------------------------------
        if self.enable_system0:
            s0_hit = self.skills.match_and_execute(problem.domain, problem.query)
            if s0_hit is not None:
                skill, ans = s0_hit
                verified = bool(problem.verifier(ans)) if problem.verifier is not None else True
                if verified:
                    trace = CognitiveTrace(
                        problem_id=problem.problem_id,
                        domain=problem.domain,
                        query=problem.query,
                        stage2_identification=None,
                        stage3_learning_triggered=False,
                        stage3_discovered_rule=skill.expression,
                        stage3_curriculum_generated=0,
                        stage3_sleep_report=None,
                        stage4_solution=ans,
                        stage4_verified=verified,
                        system_used="system0_skill",
                        crystallized_s0=False,
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                    self.traces.append(trace)
                    return trace

        # ------------------------------------------------------------------
        # STAGE 2b: Try System 1 (fast weights + slow weights) & Identify gap
        # ------------------------------------------------------------------
        s1_answer = self.learner.answer(problem.query, max_new_tokens=6, use_episodic_hint=False)
        diagnosis = self.monitor.diagnose(
            model=self.learner.model,
            tokenizer=self.learner.tokenizer,
            query=problem.query,
            greedy_answer=s1_answer,
            verifier=problem.verifier,
            max_new_tokens=6,
        )

        if diagnosis.decision == "SOLVE_SYSTEM1":
            trace = CognitiveTrace(
                problem_id=problem.problem_id,
                domain=problem.domain,
                query=problem.query,
                stage2_identification=diagnosis,
                stage3_learning_triggered=False,
                stage3_discovered_rule=None,
                stage3_curriculum_generated=0,
                stage3_sleep_report=None,
                stage4_solution=s1_answer,
                stage4_verified=diagnosis.verifier_passed,
                system_used="system1_weights",
                crystallized_s0=False,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            self.traces.append(trace)
            return trace

        # ------------------------------------------------------------------
        # STAGE 3: AUTONOMOUS LEARNING (System 2 Induction + AZR Self-Play + Sleep)
        # ------------------------------------------------------------------
        discovered_rule = self.proposer.induce_rule(problem.examples)
        curriculum_count = 0
        sleep_report: Optional[SleepReport] = None
        crystallized = False

        # Extract test args so we NEVER leak the test instance into the self-play curriculum!
        test_nums = [int(n) for n in re.findall(r"-?\d+", problem.query)]
        excluded = [(test_nums[0], test_nums[1])] if len(test_nums) >= 2 else []

        if discovered_rule is not None:
            # 3a. Generate grounded self-play exercises (ZERO human labels!)
            prefix = problem.pattern_prefix or problem.domain
            exercises = self.proposer.generate_self_play_curriculum(
                domain=problem.domain,
                pattern_prefix=prefix,
                rule_expr=discovered_rule,
                n_exercises=curriculum_size,
                exclude_pairs=excluded,
            )
            # Also include the observed few-shot clues themselves
            for ex_args, ex_out in problem.examples:
                ex_q = f"{prefix} {' '.join(str(v) for v in ex_args)}".strip()
                exercises.append((ex_q, str(ex_out)))

            for q, a in exercises:
                # Expand tokenizer vocabulary dynamically if needed for nano experiments
                self.learner.episodic.add(
                    prompt=q,
                    response=a,
                    raw_fact=f"{q} -> {a} (rule: {discovered_rule})",
                    task_id=problem.domain,
                    surprise=max(2.0, diagnosis.mean_token_entropy),
                )
                curriculum_count += 1

            # 3b. S2 -> S1 Distillation via Sleep Consolidation (O-LoRA + SDFT + Replay + Canary)
            if consolidate_s1:
                sleep_report = self.learner.sleep()

            # 3c. S2 -> S0 Crystallization into verified SkillLibrary
            if self.enable_system0:
                skill = CrystallizedSkill(
                    skill_id=f"skill_{problem.domain}",
                    domain=problem.domain,
                    pattern_prefix=prefix,
                    expression=discovered_rule,
                    arg_names=["a", "b"],
                    verified_examples=list(problem.examples),
                )
                crystallized = self.skills.register(skill)

        # ------------------------------------------------------------------
        # STAGE 4: VERIFIED SOLUTION
        # ------------------------------------------------------------------
        if discovered_rule is not None and len(test_nums) >= 2:
            final_answer = str(safe_eval_expr(discovered_rule, {"a": test_nums[0], "b": test_nums[1]}))
        else:
            final_answer = self.learner.answer(problem.query, max_new_tokens=6, use_episodic_hint=True)

        verified_final = (
            bool(problem.verifier(final_answer)) if problem.verifier is not None else None
        )

        trace = CognitiveTrace(
            problem_id=problem.problem_id,
            domain=problem.domain,
            query=problem.query,
            stage2_identification=diagnosis,
            stage3_learning_triggered=True,
            stage3_discovered_rule=discovered_rule,
            stage3_curriculum_generated=curriculum_count,
            stage3_sleep_report=sleep_report,
            stage4_solution=final_answer,
            stage4_verified=verified_final,
            system_used="system2_autonomous_learning",
            crystallized_s0=crystallized,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        self.traces.append(trace)
        return trace

    def cognitive_stats(self) -> Dict[str, object]:
        """Summarize System 0 / System 1 / System 2 amortization metrics."""
        total = len(self.traces)
        by_sys: Dict[str, int] = {"system0_skill": 0, "system1_weights": 0, "system2_autonomous_learning": 0}
        verified_ok = 0
        for tr in self.traces:
            by_sys[tr.system_used] = by_sys.get(tr.system_used, 0) + 1
            if tr.stage4_verified is True:
                verified_ok += 1
        return {
            "total_problems": total,
            "verified_solved": verified_ok,
            "solve_rate": round(verified_ok / max(total, 1), 4),
            "by_system": by_sys,
            "crystallized_skills_count": len(self.skills),
            "system2_escalation_rate": round(
                by_sys["system2_autonomous_learning"] / max(total, 1), 4
            ),
        }
