"""Autonomous Python Problem Solver & Skill Crystallizer (Mac MLX + Colab GPU).

Implements the exact human-like loop for real, free-form coding & reasoning tasks:
    1. UN PROBLÈME     : Receive a problem description + unit tests (or verifiable goal)
    2. IDENTIFICATION  : Check PythonSkillLibrary (System 0) -> else try initial hypothesis
    3. APPRENTISSAGE   : If tests fail, inspect traceback, revise hypothesis up to K rounds
                         (System 2 trial-and-error anchored in PythonSandbox!)
    4. SOLUTION        : Once ALL tests pass:
                         - Crystallize verified Python function into `PythonSkillLibrary` (S2 -> S0)
                         - Store verified (problem, code) + SEAL study pair into `EpisodicMemoryBuffer`
                           for permanent Sleep consolidation (S2 -> S1)
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from .episodic_memory import EpisodicMemoryBuffer
from .python_sandbox import PythonSandbox, SandboxResult


@dataclass
class CodingProblem:
    """A free-form Python coding or algorithmic reasoning problem with verifiable tests."""

    problem_id: str
    title: str
    description: str
    function_name: str
    tests: List[str]
    domain: str = "python_reasoning"


@dataclass
class PythonSkill:
    """A verified Python function crystallized from System 2 into System 0."""

    skill_id: str
    domain: str
    function_name: str
    description: str
    code: str
    tests: List[str]
    uses: int = 0


@dataclass
class AutonomousSolveTrace:
    """Full audit trail of an autonomous problem-solving & learning episode."""

    problem_id: str
    solved: bool
    system_used: str  # "system0_python_skill" | "system2_self_corrected" | "failed"
    attempts: int
    final_code: str
    last_sandbox_result: SandboxResult
    crystallized_s0: bool
    stored_for_sleep_s1: bool
    elapsed_ms: float
    attempt_errors: List[str] = field(default_factory=list)


def extract_python_code(raw_response: str) -> str:
    """Extract Python code from markdown fences if present, else return cleaned text."""
    fence = re.search(r"```(?:python)?\s*\n(.*?)```", raw_response, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return raw_response.strip()


class PythonSkillLibrary:
    """Persistent System 0 repository of verified Python skills (shared Mac <-> Colab)."""

    def __init__(self) -> None:
        self.skills: Dict[str, PythonSkill] = {}

    def __len__(self) -> int:
        return len(self.skills)

    def register(self, skill: PythonSkill, sandbox: PythonSandbox) -> bool:
        """Register skill only if it passes 100% of its own unit tests in the sandbox."""
        res = sandbox.run_tests(skill.code, skill.tests)
        if not res.passed:
            return False
        self.skills[skill.function_name] = skill
        return True

    def lookup(self, function_name: str) -> Optional[PythonSkill]:
        skill = self.skills.get(function_name)
        if skill is not None:
            skill.uses += 1
        return skill

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(s) for s in self.skills.values()]
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PythonSkillLibrary":
        lib = cls()
        if not path.exists():
            return lib
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data:
            s = PythonSkill(**item)
            lib.skills[s.function_name] = s
        return lib


class AutonomousCodeLearner:
    """Backend-agnostic autonomous coder (works with Apple MLX 7B/8B AND Colab PyTorch 7B/8B)."""

    def __init__(
        self,
        generator_fn: Callable[[str], str],
        episodic_buffer: EpisodicMemoryBuffer,
        skill_library: Optional[PythonSkillLibrary] = None,
        sandbox: Optional[PythonSandbox] = None,
        max_attempts: int = 4,
    ) -> None:
        self.generator_fn = generator_fn
        self.episodic = episodic_buffer
        self.skills = skill_library if skill_library is not None else PythonSkillLibrary()
        self.sandbox = sandbox if sandbox is not None else PythonSandbox(timeout_sec=2.0)
        self.max_attempts = max_attempts

    def _build_initial_prompt(self, problem: CodingProblem) -> str:
        tests_preview = "\n".join(problem.tests[:2])
        return (
            "Tu es Lazarus, un petit modèle autonome qui apprend en testant ses hypothèses.\n"
            f"Écris une fonction Python propre nommée `{problem.function_name}`.\n"
            f"Problème : {problem.description}\n"
            f"Exemples de tests :\n{tests_preview}\n\n"
            "Réponds UNIQUEMENT avec le code Python dans un bloc ```python ... ``` (sans import système)."
        )

    def _build_repair_prompt(
        self,
        problem: CodingProblem,
        previous_code: str,
        res: SandboxResult,
        fixation_detected: bool = False,
    ) -> str:
        all_tests = "\n".join(problem.tests)
        fixation_block = (
            "\nATTENTION (FIXATION DÉTECTÉE) : tu reproduis la même erreur que la tentative précédente.\n"
            "Ne masque PAS le bug avec un `raise ValueError`. Trace l'exécution étape par étape sur le test "
            "fautif, vérifie chaque condition `if/elif` (opérateurs exacts présents dans les tests, signes "
            "négatifs, valeurs empilées/retournées) et réécris proprement la logique.\n"
            if fixation_detected
            else ""
        )
        return (
            "Ta tentative précédente a échoué aux tests dans le bac à sable.\n"
            f"Problème : {problem.description}\n"
            f"Suite complète des tests à satisfaire :\n{all_tests}\n"
            f"Code précédent :\n```python\n{previous_code}\n```\n"
            f"Résultat des tests : {res.passed_tests}/{res.total_tests} réussis.\n"
            f"Erreur observée ({res.error_type}) : {res.error_message}\n"
            f"{fixation_block}\n"
            f"Identifie la cause racine exacte, corrige la fonction `{problem.function_name}`, et réponds UNIQUEMENT "
            "avec le code Python corrigé dans un bloc ```python ... ```."
        )

    def solve_and_learn(self, problem: CodingProblem) -> AutonomousSolveTrace:
        """Execute Problem -> Identification -> Hypothesis/Test/Repair -> Crystallize & Learn."""
        t0 = time.perf_counter()

        # 1. Stage 2a — Check System 0 (already crystallized verified Python skill)
        existing = self.skills.lookup(problem.function_name)
        if existing is not None:
            res = self.sandbox.run_tests(existing.code, problem.tests)
            if res.passed:
                return AutonomousSolveTrace(
                    problem_id=problem.problem_id,
                    solved=True,
                    system_used="system0_python_skill",
                    attempts=0,
                    final_code=existing.code,
                    last_sandbox_result=res,
                    crystallized_s0=False,
                    stored_for_sleep_s1=False,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

        # 2. Stage 2b & 3 — Iterative Hypothesis -> Sandbox Test -> Self-Correction (System 2)
        prompt = self._build_initial_prompt(problem)
        attempt_errors: List[str] = []
        seen_error_types: List[Optional[str]] = []
        last_code = ""
        last_res = SandboxResult(
            passed=False,
            passed_tests=0,
            total_tests=len(problem.tests),
            error_type="NotRun",
            error_message="",
            elapsed_ms=0.0,
        )

        for attempt in range(1, self.max_attempts + 1):
            raw = self.generator_fn(prompt)
            last_code = extract_python_code(raw)
            last_res = self.sandbox.run_tests(last_code, problem.tests)
            if last_res.passed:
                # 3. Stage 4 — Verified Solution! Crystallize S2 -> S0 and queue S2 -> S1 Sleep!
                skill = PythonSkill(
                    skill_id=f"py_{problem.problem_id}",
                    domain=problem.domain,
                    function_name=problem.function_name,
                    description=problem.description,
                    code=last_code,
                    tests=list(problem.tests),
                )
                crystallized = self.skills.register(skill, self.sandbox)

                # Higher surprise if it took multiple self-correction attempts!
                surprise_score = 2.0 + 1.2 * (attempt - 1)
                self.episodic.add(
                    prompt=f"Write Python function `{problem.function_name}`: {problem.description}",
                    response=last_code,
                    raw_fact=f"Verified Python solution for {problem.title}:\n{last_code}",
                    task_id=problem.domain,
                    surprise=surprise_score,
                )
                return AutonomousSolveTrace(
                    problem_id=problem.problem_id,
                    solved=True,
                    system_used="system2_self_corrected",
                    attempts=attempt,
                    final_code=last_code,
                    last_sandbox_result=last_res,
                    crystallized_s0=crystallized,
                    stored_for_sleep_s1=True,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    attempt_errors=attempt_errors,
                )

            fixation_detected = (
                len(seen_error_types) >= 1 and seen_error_types[-1] == last_res.error_type
            )
            seen_error_types.append(last_res.error_type)
            attempt_errors.append(f"attempt {attempt}: {last_res.error_type}: {last_res.error_message}")
            prompt = self._build_repair_prompt(
                problem, last_code, last_res, fixation_detected=fixation_detected
            )

        return AutonomousSolveTrace(
            problem_id=problem.problem_id,
            solved=False,
            system_used="failed",
            attempts=self.max_attempts,
            final_code=last_code,
            last_sandbox_result=last_res,
            crystallized_s0=False,
            stored_for_sleep_s1=False,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            attempt_errors=attempt_errors,
        )
