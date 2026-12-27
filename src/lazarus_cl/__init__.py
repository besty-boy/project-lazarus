"""Lazarus-CL: Continual Learning Engine for Small Language Models.

Designed for Apple Silicon (MacBook Pro M5 Pro 24 Go, strict 16 Go RAM ceiling)
with a dual backend:
- PyTorch backend for reproducible ablations, testing, and CUDA/CPU experimentation.
- Native Apple MLX backend for 4-bit quantized SLMs (e.g. Qwen2.5-7B / Qwen3-8B).
"""

from .config import (
    FastMemoryConfig,
    LazarusCLConfig,
    MemoryBudgetConfig,
    MemoryGuard,
    OLoRAConfig,
    SleepConfig,
)
from .autonomous_coder import (
    AutonomousCodeLearner,
    AutonomousSolveTrace,
    CodingProblem,
    PythonSkill,
    PythonSkillLibrary,
)
from .episodic_memory import Episode, EpisodicMemoryBuffer
from .python_sandbox import PythonSandbox, SandboxResult
from .self_editor import SelfEdit, SelfEditor
from .skill_library import CrystallizedSkill, SkillLibrary

__all__ = [
    "AutonomousCodeLearner",
    "AutonomousSolveTrace",
    "CodingProblem",
    "CrystallizedSkill",
    "Episode",
    "EpisodicMemoryBuffer",
    "FastMemoryConfig",
    "LazarusCLConfig",
    "MemoryBudgetConfig",
    "MemoryGuard",
    "OLoRAConfig",
    "PythonSandbox",
    "PythonSkill",
    "PythonSkillLibrary",
    "SandboxResult",
    "SelfEdit",
    "SelfEditor",
    "SkillLibrary",
    "SleepConfig",
]
