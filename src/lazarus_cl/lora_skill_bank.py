"""Backend-Agnostic & Apple-MLX-Ready LoRA Fast-Weight Skill Bank.

Ports Lazarus v3/v4 Invention #2 (`FastWeightSkillBank`, Bayesian shift
detection, Boltzmann compositional blending with Zero-Delta Anchor, and
Post-Recall Protection) directly to 4-bit SLMs (`Qwen2.5-7B-4bit`,
`Qwen3-8B-4bit`) running on MacBook Pro M5 Pro (Apple MLX, <= 16 Go RAM)
as well as PyTorch/NumPy environments.

Storage footprint on M5 Pro:
- A single rank-8 LoRA adapter across 16 attention/MLP projections on a 7B/8B
  model weighs ~4-8 MB in FP16 -> 100 crystallized skills fit in < 600 MB on
  disk/RAM, well below the 16 Go unified memory ceiling.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


AdapterWeights = Dict[str, np.ndarray]


@dataclass
class ArchivedLoRASkill:
    """Metadata + compressed NumPy/FP16 payload for one crystallized LoRA skill."""

    skill_id: int
    name: str
    weights: AdapterWeights
    unit_vec: np.ndarray
    crystallized_loss: float
    n_obs: int
    memory_bytes: int
    recall_count: int = 0
    tags: List[str] = field(default_factory=list)
    prototype: Optional[np.ndarray] = None


@dataclass(frozen=True)
class LoRASkillRetrieval:
    """Result of perplexity/loss-indexed Boltzmann retrieval over a LoRA skill bank."""

    adopted: bool
    mode: str  # "clean_slate_zero_anchor" | "one_shot_recall" | "boltzmann_blend"
    blended_weights: AdapterWeights
    zero_loss: float
    selected_loss: float
    best_skill_loss: float
    best_skill_id: int
    weights: List[float]
    probe_latency_ms: float
    recommended_steps: int
    recommended_lr_scale: float


def _to_numpy(arr: object) -> np.ndarray:
    """Convert NumPy, PyTorch, or Apple MLX array cleanly to float32 NumPy."""
    if isinstance(arr, np.ndarray):
        return arr.astype(np.float32, copy=False)
    # PyTorch tensor support without hard dependency
    if hasattr(arr, "detach") and hasattr(arr, "cpu") and hasattr(arr, "numpy"):
        return arr.detach().cpu().numpy().astype(np.float32, copy=False)  # type: ignore[union-attr]
    # Apple MLX array support (`np.asarray(mx_array)`)
    return np.asarray(arr, dtype=np.float32)


def _normalize_adapter(weights: Dict[str, object]) -> AdapterWeights:
    return {k: _to_numpy(v).copy() for k, v in sorted(weights.items())}


def _flatten_unit(weights: AdapterWeights) -> np.ndarray:
    flat = np.concatenate([weights[k].reshape(-1).astype(np.float32) for k in sorted(weights.keys())])
    norm = float(np.linalg.norm(flat))
    return flat / max(norm, 1e-8)


def _adapter_bytes(weights: AdapterWeights, dtype_bytes: int = 2) -> int:
    """Return FP16 storage footprint (bytes) by default for Apple Silicon MLX."""
    return sum(int(v.size) * dtype_bytes for v in weights.values())


def post_recall_schedule(
    mode: str,
    selected_loss: float,
    base_steps: int = 4,
    shift_detected: bool = False,
) -> Tuple[int, float]:
    """Post-Recall Protection (Exp #009 & #011 7B/8B M5 Pro discovery): prevent small-batch overwrite.

    Returns `(recommended_steps, recommended_lr_scale)`:
      - Mastered 1-shot recall (`selected_loss < 0.25`): 0 steps, 0.0 LR (Pure-Recall Lock;
        Exp #011 v2 showed even 1 step at 0.25x LR on 2 probes degrades an already-converged 7B/8B skill).
      - Moderate 1-shot recall (`0.25 <= selected_loss < 0.70`): 1 ultra-gentle step at 0.15x LR.
      - Boltzmann hybrid blend: `base_steps` at 0.50x LR (warm-start refinement).
      - Clean-slate zero-anchor on shift: `base_steps * 2` at 1.50x LR.
    """
    if selected_loss < 0.25:
        return 0, 0.0
    if mode == "one_shot_recall" and selected_loss < 0.70:
        return 1, 0.15
    if mode in {"one_shot_recall", "boltzmann_blend"}:
        return max(1, base_steps), 0.50
    if shift_detected:
        return max(1, base_steps * 2), 1.50
    return max(1, base_steps), 1.0


class LoRASkillBank:
    """Surprise/Perplexity-indexed library of compact LoRA adapters (Apple MLX & PyTorch ready)."""

    def __init__(
        self,
        max_skills: int = 64,
        boltzmann_beta: float = 1.8,
        dedup_cosine_threshold: float = 0.92,
        min_zero_anchor_gain: float = 0.35,
        min_obs_to_crystallize: int = 4,
        max_loss_to_crystallize: float = 1.15,
    ) -> None:
        self.max_skills = max_skills
        self.boltzmann_beta = boltzmann_beta
        self.dedup_cosine_threshold = dedup_cosine_threshold
        self.min_zero_anchor_gain = min_zero_anchor_gain
        self.min_obs_to_crystallize = min_obs_to_crystallize
        self.max_loss_to_crystallize = max_loss_to_crystallize
        self.skills: List[ArchivedLoRASkill] = []
        self._next_id: int = 0

    def __len__(self) -> int:
        return len(self.skills)

    def total_memory_mb(self) -> float:
        return round(sum(s.memory_bytes for s in self.skills) / (1024.0 * 1024.0), 4)

    def clear(self) -> None:
        self.skills.clear()
        self._next_id = 0

    def crystallize(
        self,
        adapter_weights: Dict[str, object],
        trailing_loss: float,
        n_obs: int,
        name: str = "",
        tags: Optional[List[str]] = None,
        prototype: Optional[object] = None,
    ) -> Optional[ArchivedLoRASkill]:
        """Archive a mastered LoRA adapter with cosine-similarity deduplication."""
        if n_obs < self.min_obs_to_crystallize or trailing_loss > self.max_loss_to_crystallize:
            return None
        if not adapter_weights:
            return None

        norm_w = _normalize_adapter(adapter_weights)
        l2 = math.sqrt(sum(float(np.sum(v * v)) for v in norm_w.values()))
        if l2 < 1e-5:
            return None
        u_vec = _flatten_unit(norm_w)

        proto_vec: Optional[np.ndarray] = None
        if prototype is not None:
            p = _to_numpy(prototype).reshape(-1)
            p_norm = float(np.linalg.norm(p))
            if p_norm > 1e-8:
                proto_vec = (p / p_norm).astype(np.float32)

        for sk in self.skills:
            if sk.unit_vec.shape == u_vec.shape:
                cos = float(np.dot(u_vec, sk.unit_vec))
                if cos >= self.dedup_cosine_threshold:
                    for k in sk.weights:
                        sk.weights[k] = 0.5 * sk.weights[k] + 0.5 * norm_w[k]
                    sk.unit_vec = _flatten_unit(sk.weights)
                    sk.crystallized_loss = min(sk.crystallized_loss, trailing_loss)
                    sk.n_obs = max(sk.n_obs, n_obs)
                    if proto_vec is not None:
                        if sk.prototype is not None and sk.prototype.shape == proto_vec.shape:
                            merged_p = 0.5 * sk.prototype + 0.5 * proto_vec
                            sk.prototype = (merged_p / max(float(np.linalg.norm(merged_p)), 1e-8)).astype(np.float32)
                        else:
                            sk.prototype = proto_vec
                    return sk

        sid = self._next_id
        self._next_id += 1
        skill = ArchivedLoRASkill(
            skill_id=sid,
            name=name or f"skill_{sid:03d}",
            weights=norm_w,
            unit_vec=u_vec,
            crystallized_loss=float(trailing_loss),
            n_obs=int(n_obs),
            memory_bytes=_adapter_bytes(norm_w, dtype_bytes=2),
            tags=list(tags or []),
            prototype=proto_vec,
        )
        self.skills.append(skill)

        if len(self.skills) > self.max_skills:
            evict_idx = min(
                range(len(self.skills)),
                key=lambda i: (self.skills[i].recall_count, -self.skills[i].crystallized_loss, i),
            )
            self.skills.pop(evict_idx)
        return skill

    def retrieve_and_blend(
        self,
        eval_loss_fn: Callable[[AdapterWeights], float],
        template_weights: Optional[Dict[str, object]] = None,
        base_steps: int = 4,
        shift_detected: bool = False,
        query_prototype: Optional[object] = None,
        prefilter_top_m: Optional[int] = None,
    ) -> LoRASkillRetrieval:
        """Evaluate Zero-Delta Anchor + archived LoRA skills via `eval_loss_fn`.

        On Apple Silicon MLX, `eval_loss_fn(adapter_dict)` loads the tiny LoRA tensors
        into the active `MLXOrthogonalLoRALinear` layers and computes forward-only NLL
        loss on the 1-4 probe examples in milliseconds (zero backward pass!).
        When `query_prototype` and `prefilter_top_m` are provided (and skills store
        prototypes), a 2-stage O(1) cosine pre-filter restricts forward probing to the
        top-M candidates (Exp #013C: 4.37x speedup and 100% routing at K=32).
        """
        t0 = time.perf_counter()
        if template_weights is not None:
            zero_w: AdapterWeights = {k: np.zeros_like(_to_numpy(v)) for k, v in sorted(template_weights.items())}
        elif self.skills:
            zero_w = {k: np.zeros_like(v) for k, v in self.skills[0].weights.items()}
        else:
            zero_w = {}

        zero_loss = float(eval_loss_fn(zero_w))
        if not self.skills:
            steps, lr_scale = post_recall_schedule("clean_slate_zero_anchor", zero_loss, base_steps, shift_detected)
            return LoRASkillRetrieval(
                adopted=False,
                mode="clean_slate_zero_anchor",
                blended_weights=zero_w,
                zero_loss=round(zero_loss, 4),
                selected_loss=round(zero_loss, 4),
                best_skill_loss=round(zero_loss, 4),
                best_skill_id=-1,
                weights=[1.0],
                probe_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                recommended_steps=steps,
                recommended_lr_scale=lr_scale,
            )

        candidates = self.skills
        if (
            query_prototype is not None
            and prefilter_top_m is not None
            and prefilter_top_m > 0
            and len(self.skills) > prefilter_top_m
            and all(sk.prototype is not None for sk in self.skills)
        ):
            qp = _to_numpy(query_prototype).reshape(-1)
            qp_norm = float(np.linalg.norm(qp))
            if qp_norm > 1e-8 and self.skills[0].prototype is not None and qp.shape == self.skills[0].prototype.shape:
                qp = (qp / qp_norm).astype(np.float32)
                ranked = sorted(
                    self.skills,
                    key=lambda sk: float(np.dot(sk.prototype, qp)),  # type: ignore[arg-type]
                    reverse=True,
                )
                candidates = ranked[:prefilter_top_m]

        losses: List[float] = [zero_loss]
        for sk in candidates:
            losses.append(float(eval_loss_fn(sk.weights)))

        skill_losses = losses[1:]
        best_rel = min(range(len(skill_losses)), key=lambda i: skill_losses[i])
        best_skill_loss = skill_losses[best_rel]
        best_skill = candidates[best_rel]

        # Compute Boltzmann compositional blend over candidate skills + zero anchor
        arr_l = np.array(losses, dtype=np.float64)
        logits = -self.boltzmann_beta * (arr_l - arr_l.min())
        exp_l = np.exp(logits - logits.max())
        w_vec = exp_l / exp_l.sum()
        w_list = [float(x) for x in w_vec.tolist()]

        # Also evaluate pure-skill Boltzmann blend (for true compositional hybrids like 0.5*A + 0.5*B
        # where each single skill is equidistant to zero, yet their sum matches the hybrid!)
        arr_sk = np.array(skill_losses, dtype=np.float64)
        lg_sk = -self.boltzmann_beta * (arr_sk - arr_sk.min())
        exp_sk = np.exp(lg_sk - lg_sk.max())
        w_sk = exp_sk / exp_sk.sum()

        blended_full: AdapterWeights = {k: np.zeros_like(v) for k, v in zero_w.items()}
        blended_skills: AdapterWeights = {k: np.zeros_like(v) for k, v in zero_w.items()}
        for idx, sk in enumerate(candidates):
            wm = w_list[idx + 1]
            ws = float(w_sk[idx])
            for k in zero_w:
                if wm > 1e-5:
                    blended_full[k] = blended_full[k] + (wm * sk.weights[k]).astype(np.float32)
                if ws > 1e-5:
                    blended_skills[k] = blended_skills[k] + (ws * sk.weights[k]).astype(np.float32)

        loss_full = float(eval_loss_fn(blended_full))
        loss_skills = float(eval_loss_fn(blended_skills))
        if loss_skills < loss_full:
            blended, blend_loss = blended_skills, loss_skills
            eff_weights = [0.0] + [float(x) for x in w_sk.tolist()]
        else:
            blended, blend_loss = blended_full, loss_full
            eff_weights = w_list

        # Strict calibrated Zero-Delta Anchor guard against negative transfer
        # (relative cap 0.30 * zero_loss avoids mathematical impossibility when zero_loss < min_zero_anchor_gain)
        eff_margin = min(self.min_zero_anchor_gain, 0.30 * max(zero_loss, 0.0))
        if min(best_skill_loss, blend_loss) >= zero_loss - eff_margin:
            steps, lr_scale = post_recall_schedule("clean_slate_zero_anchor", zero_loss, base_steps, shift_detected)
            return LoRASkillRetrieval(
                adopted=False,
                mode="clean_slate_zero_anchor",
                blended_weights=zero_w,
                zero_loss=round(zero_loss, 4),
                selected_loss=round(zero_loss, 4),
                best_skill_loss=round(best_skill_loss, 4),
                best_skill_id=best_skill.skill_id,
                weights=[1.0] + [0.0] * len(candidates),
                probe_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                recommended_steps=steps,
                recommended_lr_scale=lr_scale,
            )

        if best_skill_loss + 0.02 < blend_loss:
            chosen = {k: v.copy() for k, v in best_skill.weights.items()}
            chosen_loss = best_skill_loss
            mode = "one_shot_recall"
        else:
            chosen = blended
            chosen_loss = blend_loss
            mode = "one_shot_recall" if max(eff_weights[1:]) >= 0.85 else "boltzmann_blend"

        best_skill.recall_count += 1
        steps, lr_scale = post_recall_schedule(mode, chosen_loss, base_steps, shift_detected)
        return LoRASkillRetrieval(
            adopted=True,
            mode=mode,
            blended_weights=chosen,
            zero_loss=round(zero_loss, 4),
            selected_loss=round(chosen_loss, 4),
            best_skill_loss=round(best_skill_loss, 4),
            best_skill_id=best_skill.skill_id,
            weights=[round(x, 4) for x in eff_weights],
            probe_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            recommended_steps=steps,
            recommended_lr_scale=lr_scale,
        )

    def should_trigger_bayesian_shift(
        self,
        current_surprise: float,
        ema_surprise: float,
        eval_loss_fn: Callable[[AdapterWeights], float],
        min_improvement_over_current: float = 0.55,
        max_recalled_loss: float = 0.80,
    ) -> Optional[LoRASkillRetrieval]:
        """Bayesian Inverse-Surprise Shift Detection (zero task labels required)."""
        if not self.skills or current_surprise <= max(1.05, ema_surprise + 0.35):
            return None
        ret = self.retrieve_and_blend(eval_loss_fn=eval_loss_fn, shift_detected=True)
        if (
            ret.adopted
            and ret.selected_loss < current_surprise - min_improvement_over_current
            and ret.selected_loss < max_recalled_loss
        ):
            return ret
        return None

    def save(self, directory: Path | str) -> Path:
        """Persist the skill bank to disk in compact FP16 `.npz` archives + `index.json`."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        index = {
            "max_skills": self.max_skills,
            "boltzmann_beta": self.boltzmann_beta,
            "dedup_cosine_threshold": self.dedup_cosine_threshold,
            "min_zero_anchor_gain": self.min_zero_anchor_gain,
            "next_id": self._next_id,
            "skills": [],
        }
        for sk in self.skills:
            fname = f"skill_{sk.skill_id:04d}.npz"
            fp16_map = {k: v.astype(np.float16) for k, v in sk.weights.items()}
            np.savez_compressed(root / fname, **fp16_map)
            index["skills"].append(
                {
                    "skill_id": sk.skill_id,
                    "name": sk.name,
                    "file": fname,
                    "crystallized_loss": sk.crystallized_loss,
                    "n_obs": sk.n_obs,
                    "memory_bytes": sk.memory_bytes,
                    "recall_count": sk.recall_count,
                    "tags": sk.tags,
                }
            )
        idx_path = root / "index.json"
        idx_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
        return idx_path

    @classmethod
    def load(cls, directory: Path | str) -> "LoRASkillBank":
        root = Path(directory)
        data = json.loads((root / "index.json").read_text(encoding="utf-8"))
        bank = cls(
            max_skills=int(data["max_skills"]),
            boltzmann_beta=float(data["boltzmann_beta"]),
            dedup_cosine_threshold=float(data["dedup_cosine_threshold"]),
            min_zero_anchor_gain=float(data["min_zero_anchor_gain"]),
        )
        bank._next_id = int(data["next_id"])
        for entry in data["skills"]:
            npz = np.load(root / entry["file"])
            weights: AdapterWeights = {k: npz[k].astype(np.float32) for k in npz.files}
            bank.skills.append(
                ArchivedLoRASkill(
                    skill_id=int(entry["skill_id"]),
                    name=str(entry["name"]),
                    weights=weights,
                    unit_vec=_flatten_unit(weights),
                    crystallized_loss=float(entry["crystallized_loss"]),
                    n_obs=int(entry["n_obs"]),
                    memory_bytes=int(entry["memory_bytes"]),
                    recall_count=int(entry["recall_count"]),
                    tags=list(entry.get("tags", [])),
                )
            )
        return bank
