"""Isolated, AST-checked Python Sandbox for Autonomous Hypothesis Verification.

Inspired by Absolute Zero Reasoner (arXiv:2505.03335): a local code executor
serves as an objective, grounded oracle so a small language model can propose
hypotheses, run unit tests, read exact error traces, self-correct, and only
consolidate verified solutions into long-term memory.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence

FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "urllib",
        "http",
        "requests",
        "pathlib",
        "ctypes",
        "importlib",
        "multiprocessing",
        "threading",
        "signal",
        "pty",
        "fcntl",
        "pickle",
    }
)

FORBIDDEN_CALLS = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
    }
)


@dataclass
class SandboxResult:
    """Structured outcome of executing candidate Python code against unit tests."""

    passed: bool
    passed_tests: int
    total_tests: int
    error_type: Optional[str]
    error_message: str
    elapsed_ms: float
    security_blocked: bool = False


def validate_python_safety(code: str) -> Optional[str]:
    """Static AST check rejecting dangerous imports, builtins, and dunder escapes.

    Returns:
        None if safe, otherwise a human-readable violation reason.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return f"Forbidden import: {root}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return f"Forbidden import-from: {root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return f"Forbidden call: {node.func.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return f"Forbidden dunder attribute access: {node.attr}"
    return None


class PythonSandbox:
    """Executes candidate Python code against unit tests in an isolated subprocess."""

    def __init__(self, timeout_sec: float = 2.0) -> None:
        self.timeout_sec = timeout_sec

    def run_tests(self, candidate_code: str, test_assertions: Sequence[str]) -> SandboxResult:
        """Run `candidate_code` followed by each assertion in `test_assertions`."""
        t0 = time.perf_counter()
        total = len(test_assertions)

        violation = validate_python_safety(candidate_code)
        if violation is not None:
            is_syntax = violation.startswith("SyntaxError:")
            return SandboxResult(
                passed=False,
                passed_tests=0,
                total_tests=total,
                error_type="SyntaxError" if is_syntax else "SecurityError",
                error_message=violation,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                security_blocked=not is_syntax,
            )

        # Harness runs each assertion and reports exact index, failing test & exception via JSON
        harness = (
            "import json\n"
            f"TESTS = {json.dumps(list(test_assertions))}\n"
            "passed = 0\n"
            "err_type = None\n"
            "err_msg = ''\n"
            "current_test = None\n"
            "ns = {}\n"
            "try:\n"
            f"    exec({json.dumps(candidate_code)}, ns)\n"
            "    for idx, t in enumerate(TESTS):\n"
            "        current_test = f'test #{idx + 1}: {t}'\n"
            "        exec(t, ns)\n"
            "        passed += 1\n"
            "except Exception as exc:\n"
            "    err_type = type(exc).__name__\n"
            "    prefix = f'[{current_test}] ' if current_test else ''\n"
            "    err_msg = f'{prefix}{exc}'\n"
            "print(json.dumps({'passed': passed, 'total': len(TESTS), 'err_type': err_type, 'err_msg': err_msg}))\n"
        )

        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                passed=False,
                passed_tests=0,
                total_tests=total,
                error_type="TimeoutError",
                error_message=f"Execution exceeded {self.timeout_sec}s timeout.",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stdout = proc.stdout.strip().splitlines()
        if proc.returncode != 0 or not stdout:
            return SandboxResult(
                passed=False,
                passed_tests=0,
                total_tests=total,
                error_type="RuntimeError",
                error_message=(proc.stderr or "Subprocess failed").strip()[:400],
                elapsed_ms=elapsed_ms,
            )

        try:
            payload = json.loads(stdout[-1])
        except json.JSONDecodeError:
            return SandboxResult(
                passed=False,
                passed_tests=0,
                total_tests=total,
                error_type="HarnessError",
                error_message=stdout[-1][:300],
                elapsed_ms=elapsed_ms,
            )

        passed_n = int(payload["passed"])
        ok = (payload["err_type"] is None) and (passed_n == total)
        return SandboxResult(
            passed=ok,
            passed_tests=passed_n,
            total_tests=total,
            error_type=payload["err_type"],
            error_message=str(payload["err_msg"]),
            elapsed_ms=elapsed_ms,
        )
