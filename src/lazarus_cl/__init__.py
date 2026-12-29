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
from .continual_reasoning_engine import (
    InContextFrozenBaseline,
    InPlaceTTTLinear,
    ReasoningEngineConfig,
    RuleSpec,
    ShiftingRulesArena,
    SmallContinualReasoningEngine,
)
from .episodic_memory import Episode, EpisodicMemoryBuffer
from .fuzzy_judge import ActiveInferencePlanner, CriterionBreakdown, JudgeVerdict, MultiCriteriaJudge
from .lazarus_v3_engine import (
    ArchivedFastSkill,
    DeepRuleSpec,
    DeepTwoHopRuleArena,
    FastWeightSkillBank,
    LazarusV3Config,
    LazarusV3Engine,
    MechanisticValueProbe,
    SpectralStepGatedCore,
)
from .lazarus_v4_relational import (
    LazarusV4Config,
    RelationalSlotBlock,
    RelationalSlotReasoningEngine,
)
from .lora_skill_bank import (
    ArchivedLoRASkill,
    LoRASkillBank,
    LoRASkillRetrieval,
    post_recall_schedule,
)
from .python_sandbox import PythonSandbox, SandboxResult
from .self_editor import SelfEdit, SelfEditor
from .skill_library import CrystallizedSkill, SkillLibrary
from .world_model_jepa import GridWorldEnv, JEPAConfig, LatentWorldModelJEPA

__all__ = [
    "ActiveInferencePlanner",
    "ArchivedFastSkill",
    "ArchivedLoRASkill",
    "AutonomousCodeLearner",
    "AutonomousSolveTrace",
    "CodingProblem",
    "CriterionBreakdown",
    "CrystallizedSkill",
    "DeepRuleSpec",
    "DeepTwoHopRuleArena",
    "Episode",
    "EpisodicMemoryBuffer",
    "FastMemoryConfig",
    "FastWeightSkillBank",
    "GridWorldEnv",
    "InContextFrozenBaseline",
    "InPlaceTTTLinear",
    "JEPAConfig",
    "JudgeVerdict",
    "LatentWorldModelJEPA",
    "LazarusCLConfig",
    "LazarusV3Config",
    "LazarusV3Engine",
    "LazarusV4Config",
    "LoRASkillBank",
    "LoRASkillRetrieval",
    "MechanisticValueProbe",
    "MemoryBudgetConfig",
    "MemoryGuard",
    "MultiCriteriaJudge",
    "OLoRAConfig",
    "PythonSandbox",
    "PythonSkill",
    "PythonSkillLibrary",
    "ReasoningEngineConfig",
    "RelationalSlotBlock",
    "RelationalSlotReasoningEngine",
    "RuleSpec",
    "SandboxResult",
    "SelfEdit",
    "SelfEditor",
    "ShiftingRulesArena",
    "SkillLibrary",
    "SleepConfig",
    "SmallContinualReasoningEngine",
    "SpectralStepGatedCore",
    "post_recall_schedule",
]
