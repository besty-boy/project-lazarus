"""Stage 4b (Crystallization S2 -> S0): Verified Executable Skill Library.

References:
    - Program Distillation: Transferring LLM Capability from System 2 to System 0
      (arXiv:2611.19461, Nov 2026)
    - Think Once, Act Fast / JevRSI (arXiv:2611.22432, Nov 2026)

When System 2 discovers a generalizable rule/formula verified against examples,
SkillLibrary crystallizes it into a safe, sandboxed System 0 skill (AST-checked
arithmetic/symbolic expression) that executes in microseconds with 0% forgetting.
"""

from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


# Strictly whitelisted AST operators (zero arbitrary code execution risk)
_SAFE_BIN_OPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS: Dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: Dict[str, Callable[..., Any]] = {
    "abs": abs,
    "min": min,
    "max": max,
}


def safe_eval_expr(expr: str, env: Dict[str, int]) -> int:
    """Safely evaluate a pure integer arithmetic expression using AST whitelisting."""
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        if isinstance(node, ast.Name) and node.id in env:
            return int(env[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and right > 12:
                raise ValueError("Exponent too large for safe sandbox")
            return int(_SAFE_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
            return int(_SAFE_UNARY_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            args = [_eval(a) for a in node.args]
            return int(_SAFE_FUNCS[node.func.id](*args))
        raise ValueError(f"Disallowed AST node in skill expression: {type(node).__name__}")

    return _eval(tree)


@dataclass
class CrystallizedSkill:
    """A verified System 0 rule distilled from System 2 problem solving."""

    skill_id: str
    domain: str
    pattern_prefix: str
    expression: str  # e.g. "2 * a + b" or "a * a - b"
    arg_names: List[str] = field(default_factory=lambda: ["a", "b"])
    verified_examples: List[Tuple[List[int], int]] = field(default_factory=list)
    uses: int = 0

    def execute(self, args: List[int]) -> int:
        env = {name: int(val) for name, val in zip(self.arg_names, args)}
        result = safe_eval_expr(self.expression, env)
        self.uses += 1
        return result


class SkillLibrary:
    """Persistent repository of verified System 0 skills (S2 -> S0 distillation)."""

    def __init__(self) -> None:
        self.skills: Dict[str, CrystallizedSkill] = {}

    def __len__(self) -> int:
        return len(self.skills)

    def register(self, skill: CrystallizedSkill) -> bool:
        """Verify a candidate skill against all its unit examples before registering."""
        for args, expected in skill.verified_examples:
            try:
                env = {name: int(val) for name, val in zip(skill.arg_names, args)}
                if safe_eval_expr(skill.expression, env) != expected:
                    return False
            except Exception:
                return False
        self.skills[skill.domain] = skill
        return True

    def match_and_execute(self, domain: str, query: str) -> Optional[Tuple[CrystallizedSkill, str]]:
        """Attempt instant System 0 resolution if a verified skill exists for `domain`."""
        skill = self.skills.get(domain)
        if skill is None:
            # Also allow matching by prefix inside the query text
            for s in self.skills.values():
                if s.pattern_prefix and s.pattern_prefix.lower() in query.lower():
                    skill = s
                    break
        if skill is None:
            return None

        nums = [int(n) for n in re.findall(r"-?\d+", query)]
        if len(nums) < len(skill.arg_names):
            return None
        try:
            val = skill.execute(nums[: len(skill.arg_names)])
            return (skill, str(val))
        except Exception:
            return None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(s) for s in self.skills.values()]
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SkillLibrary":
        lib = cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data:
            item["verified_examples"] = [
                (list(pair[0]), int(pair[1])) for pair in item.get("verified_examples", [])
            ]
            s = CrystallizedSkill(**item)
            lib.skills[s.domain] = s
        return lib
