"""Configuration dataclasses and strict RAM budget guard for Lazarus-CL."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


@dataclass
class MemoryBudgetConfig:
    """Strict unified memory ceiling (MacBook Pro M5 Pro 24 Go -> 16 Go max)."""

    max_ram_gb: float = 16.0
    warn_ram_gb: float = 13.5
    enforce_strict: bool = True


@dataclass
class FastMemoryConfig:
    """Titans-inspired surprise-gated fast neural memory (Tier 1 - Wake)."""

    enabled: bool = True
    hidden_dim: int = 128
    memory_lr: float = 0.08
    momentum_decay: float = 0.85
    forget_decay: float = 0.02
    surprise_threshold: float = 1.5
    gate_init: float = 0.15


@dataclass
class OLoRAConfig:
    """Orthogonal Low-Rank Adaptation (O-LoRA) configuration (Tier 3 - Sleep)."""

    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    lambda_orth: float = 0.5
    max_subspaces: int = 8


@dataclass
class SleepConfig:
    """Offline Sleep Consolidation (NREM + REM Dreaming + Stability Canary)."""

    steps: int = 40
    batch_size: int = 8
    lr: float = 3e-3
    weight_decay: float = 1e-4
    replay_ratio: float = 0.4
    sdft_lambda: float = 0.35
    sdft_temperature: float = 1.5
    ema_decay: float = 0.92
    enable_dreaming: bool = True
    dream_samples: int = 8
    canary_max_degradation: float = 0.25
    soft_reset_fast_memory: float = 0.5


@dataclass
class LazarusCLConfig:
    """Top-level configuration for the Lazarus Continual Learning Engine."""

    memory_budget: MemoryBudgetConfig = field(default_factory=MemoryBudgetConfig)
    fast_memory: FastMemoryConfig = field(default_factory=FastMemoryConfig)
    olora: OLoRAConfig = field(default_factory=OLoRAConfig)
    sleep: SleepConfig = field(default_factory=SleepConfig)
    episodic_capacity: int = 1000
    auto_sleep_episode_threshold: int = 20
    storage_dir: Optional[Path] = None
    seed: int = 42


class MemoryGuard:
    """Monitors active process RAM and enforces the Project Lazarus 16 Go ceiling."""

    def __init__(self, config: MemoryBudgetConfig | None = None) -> None:
        self.config = config or MemoryBudgetConfig()

    def current_rss_gb(self) -> float:
        """Return current process resident memory (RSS) in gigabytes."""
        if psutil is None:
            return 0.0
        proc = psutil.Process()
        return proc.memory_info().rss / (1024**3)

    def check(self, phase: str = "wake") -> dict[str, float | str | bool]:
        """Verify memory is within budget; raise MemoryError if strict ceiling exceeded."""
        rss_gb = self.current_rss_gb()
        over_limit = rss_gb > self.config.max_ram_gb
        status = "ok"
        if over_limit:
            status = "exceeded"
            if self.config.enforce_strict:
                raise MemoryError(
                    f"[Lazarus MemoryGuard] Phase '{phase}' exceeded strict ceiling: "
                    f"{rss_gb:.2f} Go > {self.config.max_ram_gb:.2f} Go."
                )
        elif rss_gb > self.config.warn_ram_gb:
            status = "warning"
        return {
            "phase": phase,
            "rss_gb": round(rss_gb, 4),
            "max_ram_gb": self.config.max_ram_gb,
            "utilization_pct": round(100.0 * rss_gb / max(self.config.max_ram_gb, 1e-6), 2),
            "status": status,
            "within_budget": not over_limit,
        }
