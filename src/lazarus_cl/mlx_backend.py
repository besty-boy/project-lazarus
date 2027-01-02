"""Native Apple Silicon (MLX) Continual Learning Backend for MacBook Pro M5 Pro 24 Go.

This module implements the exact 3-tier Lazarus-CL architecture directly on top of
Apple MLX (`mlx` + `mlx-lm`), exploiting:
- Unified Memory Architecture (307 Go/s on M5 Pro) with strict <= 16 Go active ceiling
- M5 GPU Neural Accelerators (4x faster prefill & QLoRA backward matmuls on macOS >= 26.2)
- Shared Frozen 4-bit Base Weights for SDFT EMA Teacher (< 0.1 Go overhead!)
- Orthogonal LoRA (O-LoRA) subspace isolation on attention & MLP projections
- SEAL Self-Editing generated directly by the 7B-8B 4-bit SLM itself
- Stability Canary automatic rollback to prevent Model Collapse

Recommended models for MacBook Pro M5 Pro (24 Go RAM, plafond 16 Go):
- Sweet spot (SDFT + SEAL optimal): "mlx-community/Qwen2.5-7B-Instruct-4bit" (~4.5 Go)
                                 or "mlx-community/Qwen3-8B-4bit" (~4.8 Go)
- Ultra-fast / Mobile-like:         "mlx-community/Qwen2.5-3B-Instruct-4bit" (~1.9 Go)
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .autonomous_coder import AutonomousCodeLearner, CodingProblem, PythonSkillLibrary
from .config import LazarusCLConfig, MemoryBudgetConfig
from .episodic_memory import Episode, EpisodicMemoryBuffer
from .lora_skill_bank import LoRASkillBank, LoRASkillRetrieval
from .self_editor import SelfEditor

try:  # Native Apple Silicon MLX (macOS arm64)
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map, tree_unflatten

    HAS_MLX = True
except ImportError:  # Running on Linux/non-Apple-Silicon host
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    optim = None  # type: ignore[assignment]
    HAS_MLX = False

try:
    import mlx_lm

    HAS_MLX_LM = True
except ImportError:
    mlx_lm = None  # type: ignore[assignment]
    HAS_MLX_LM = False


RECOMMENDED_M5_PRO_MODELS: Dict[str, Dict[str, Any]] = {
    "qwen3-8b-4bit": {
        "repo": "mlx-community/Qwen3-8B-4bit",
        "weights_gb": 4.8,
        "wake_ram_gb": 6.0,
        "sleep_ram_gb": 9.5,
        "notes": "Sweet spot M5 Pro 24 Go : fort ICL pour SEAL + SDFT, ~45-50 tok/s.",
    },
    "qwen2.5-7b-4bit": {
        "repo": "mlx-community/Qwen2.5-7B-Instruct-4bit",
        "weights_gb": 4.5,
        "wake_ram_gb": 5.7,
        "sleep_ram_gb": 9.2,
        "notes": "Référence SEAL (arXiv:2506.10943) & SDFT (arXiv:2601.19897) à 7B.",
    },
    "qwen2.5-3b-4bit": {
        "repo": "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "weights_gb": 1.9,
        "wake_ram_gb": 2.8,
        "sleep_ram_gb": 5.2,
        "notes": "Ultra-rapide (~100+ tok/s) / profil smartphone ; préférer O-LoRA + Replay.",
    },
}


def require_mlx() -> None:
    if not HAS_MLX or not HAS_MLX_LM:
        raise RuntimeError(
            "Apple MLX (`mlx` et `mlx-lm`) est requis pour exécuter le backend M5 Pro. "
            "Sur votre MacBook Pro M5 Pro, installez-le avec :\n"
            "    pip install mlx mlx-lm psutil numpy"
        )


class MLXMemoryGuard:
    """Enforces Project Lazarus's strict 16 Go unified memory ceiling on Apple Silicon."""

    def __init__(self, config: MemoryBudgetConfig | None = None) -> None:
        self.config = config or MemoryBudgetConfig(max_ram_gb=16.0)

    def configure_metal_limits(self) -> None:
        """Apply hard Metal GPU memory & cache limits in MLX."""
        require_mlx()
        limit_bytes = int(self.config.max_ram_gb * (1024**3))
        cache_bytes = int(2.0 * (1024**3))
        if hasattr(mx, "set_memory_limit"):
            mx.set_memory_limit(limit_bytes)
        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(cache_bytes)

    def check(self, phase: str = "wake") -> Dict[str, Any]:
        require_mlx()
        active_gb = mx.get_active_memory() / (1024**3)
        peak_gb = mx.get_peak_memory() / (1024**3)
        over = active_gb > self.config.max_ram_gb
        if over and self.config.enforce_strict:
            mx.clear_cache()
            raise MemoryError(
                f"[MLXMemoryGuard] Phase '{phase}' : {active_gb:.2f} Go > plafond {self.config.max_ram_gb:.2f} Go."
            )
        return {
            "phase": phase,
            "active_gb": round(active_gb, 3),
            "peak_gb": round(peak_gb, 3),
            "max_ram_gb": self.config.max_ram_gb,
            "within_budget": not over,
        }


if HAS_MLX:

    class MLXOrthogonalLoRALinear(nn.Module):
        """O-LoRA wrapper around any MLX Linear or 4-bit QuantizedLinear layer."""

        def __init__(
            self,
            base_layer: nn.Module,
            in_features: int,
            out_features: int,
            rank: int = 16,
            alpha: float = 32.0,
            max_subspaces: int = 8,
        ) -> None:
            super().__init__()
            self.base_layer = base_layer
            self.base_layer.freeze()
            self.rank = rank
            self.scale = alpha / max(rank, 1)
            self.max_subspaces = max_subspaces

            # Active trainable LoRA matrices (BF16/FP32)
            self.lora_a = mx.random.normal((in_features, rank)) * (1.0 / math.sqrt(in_features))
            self.lora_b = mx.zeros((rank, out_features))

            # Frozen committed adapters from past Sleep cycles (list of (A_i, B_i))
            self._committed_pairs: List[Tuple[mx.array, mx.array]] = []

        def orthogonality_loss(self) -> mx.array:
            """O-LoRA penalty: sum_i || norm(A_t)^T @ norm(A_i) ||_F^2."""
            if not self._committed_pairs:
                return mx.array(0.0)
            a_norm = self.lora_a / (mx.linalg.norm(self.lora_a, axis=0, keepdims=True) + 1e-8)
            loss = mx.array(0.0)
            for prev_a, _ in self._committed_pairs:
                prev_norm = prev_a / (mx.linalg.norm(prev_a, axis=0, keepdims=True) + 1e-8)
                gram = mx.matmul(a_norm.T, prev_norm)
                loss = loss + mx.sum(gram * gram)
            return loss

        def commit_subspace(self) -> None:
            """Freeze current (A_t, B_t) into committed history and reset active adapter."""
            self._committed_pairs.append((mx.array(self.lora_a), mx.array(self.lora_b)))
            if len(self._committed_pairs) > self.max_subspaces:
                self._committed_pairs.pop(0)
            in_features, rank = self.lora_a.shape
            _, out_features = self.lora_b.shape
            self.lora_a = mx.random.normal((in_features, rank)) * (1.0 / math.sqrt(in_features))
            self.lora_b = mx.zeros((rank, out_features))

        def snapshot(self) -> Dict[str, Any]:
            return {
                "lora_a": mx.array(self.lora_a),
                "lora_b": mx.array(self.lora_b),
                "committed": [(mx.array(a), mx.array(b)) for a, b in self._committed_pairs],
            }

        def restore(self, snap: Dict[str, Any]) -> None:
            self.lora_a = mx.array(snap["lora_a"])
            self.lora_b = mx.array(snap["lora_b"])
            self._committed_pairs = [(mx.array(a), mx.array(b)) for a, b in snap["committed"]]

        def __call__(self, x: mx.array) -> mx.array:
            y = self.base_layer(x)
            for prev_a, prev_b in self._committed_pairs:
                y = y + self.scale * mx.matmul(mx.matmul(x, prev_a), prev_b)
            y = y + self.scale * mx.matmul(mx.matmul(x, self.lora_a), self.lora_b)
            return y


@dataclass
class MLXSleepSummary:
    accepted: bool
    rolled_back: bool
    steps: int
    n_new_episodes: int
    n_replay_episodes: int
    loss_start: float
    loss_end: float
    canary_before: float
    canary_after: float
    active_ram_gb: float
    peak_ram_gb: float


class MLXLazarusAgent:
    """Turnkey Continual Learning Agent for MacBook Pro M5 Pro (24 Go RAM, <= 16 Go)."""

    def __init__(
        self,
        model_id: str = "mlx-community/Qwen2.5-7B-Instruct-4bit",
        config: LazarusCLConfig | None = None,
        storage_dir: Path | str = Path("models/lazarus_cl_state"),
        target_layers: int = 8,
        target_modules: Sequence[str] = ("q_proj", "v_proj"),
    ) -> None:
        require_mlx()
        self.model_id = model_id
        self.config = config or LazarusCLConfig()
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.target_layers = target_layers
        self.target_modules = tuple(target_modules)

        self.memory_guard = MLXMemoryGuard(self.config.memory_budget)
        self.memory_guard.configure_metal_limits()

        # Load 4-bit quantized base SLM in unified memory (~4.5-4.8 Go for 7B-8B)
        self.model, self.tokenizer = mlx_lm.load(model_id)
        self.model.freeze()

        # Inject O-LoRA / LoRA-FA wrappers into the top `target_layers`
        self.olora_layers: List[Any] = []
        self._inject_olora(target_layers=target_layers, target_modules=self.target_modules)

        # Tier 2: Persistent Episodic Memory + SEAL Self-Editor backed by this exact SLM!
        mem_path = self.storage_dir / "episodic_memory.json"
        if mem_path.exists():
            self.episodic = EpisodicMemoryBuffer.load(mem_path)
        else:
            self.episodic = EpisodicMemoryBuffer(capacity=self.config.episodic_capacity)

        self.self_editor = SelfEditor(generator_fn=self._raw_generate)
        self.python_skills = PythonSkillLibrary.load(self.storage_dir / "python_skills.json")
        bank_dir = self.storage_dir / "lora_skill_bank"
        if (bank_dir / "index.json").exists():
            self.lora_skill_bank = LoRASkillBank.load(bank_dir)
        else:
            self.lora_skill_bank = LoRASkillBank(min_zero_anchor_gain=0.35)
        self.autonomous_coder = AutonomousCodeLearner(
            generator_fn=lambda p: self._raw_generate(p, max_tokens=384),
            episodic_buffer=self.episodic,
            skill_library=self.python_skills,
            max_attempts=4,
        )
        self.canary_texts: List[str] = [
            "Q: What is 2 + 2? A: 4.",
            "Q: What is the capital of France? A: Paris.",
            "Q: Explain what a CPU does in one sentence. A: A CPU executes program instructions and coordinates computer operations.",
        ]
        self.chat_history: List[Dict[str, str]] = []
        self.rng = random.Random(self.config.seed)

    def _wrap_projection(self, parent: Any, proj_name: str) -> None:
        proj = getattr(parent, proj_name, None)
        if proj is None:
            return
        weight = proj.weight
        out_dim = weight.shape[0]
        if hasattr(proj, "bits") and hasattr(proj, "group_size"):
            in_dim = weight.shape[1] * (32 // proj.bits)
        else:
            in_dim = weight.shape[1]
        wrapped = MLXOrthogonalLoRALinear(
            base_layer=proj,
            in_features=in_dim,
            out_features=out_dim,
            rank=self.config.olora.rank,
            alpha=self.config.olora.alpha,
            max_subspaces=self.config.olora.max_subspaces,
        )
        setattr(parent, proj_name, wrapped)
        self.olora_layers.append(wrapped)

    def _inject_olora(
        self,
        target_layers: int,
        target_modules: Sequence[str] = ("q_proj", "v_proj"),
    ) -> None:
        """Attach MLXOrthogonalLoRALinear to the last N transformer layers' requested projections."""
        attn_names = {"q_proj", "k_proj", "v_proj", "o_proj"}
        mlp_names = {"gate_proj", "up_proj", "down_proj"}
        layers = getattr(getattr(self.model, "model", self.model), "layers", [])
        selected = layers[-target_layers:] if target_layers > 0 else layers
        for layer in selected:
            attn = getattr(layer, "self_attn", None)
            mlp = getattr(layer, "mlp", None)
            for proj_name in target_modules:
                if proj_name in attn_names and attn is not None:
                    self._wrap_projection(attn, proj_name)
                elif proj_name in mlp_names and mlp is not None:
                    self._wrap_projection(mlp, proj_name)

    def _format_chat_prompt(
        self, messages: List[Dict[str, str]], enable_thinking: bool = False
    ) -> str:
        """Apply the model's native chat template (Qwen2.5 / Qwen3) for proper EOS stopping."""
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(
            self.tokenizer, "chat_template", None
        ):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        # Fallback if tokenizer has no chat template
        lines = [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
        return "\n".join(lines) + "\nAssistant:"

    def _raw_generate(
        self, prompt: str, max_tokens: int = 220, use_chat_template: bool = True
    ) -> str:
        """Generate text using mlx_lm on the M5 Pro GPU."""
        formatted = (
            self._format_chat_prompt([{"role": "user", "content": prompt}], enable_thinking=False)
            if use_chat_template
            else prompt
        )
        return mlx_lm.generate(
            self.model,
            self.tokenizer,
            prompt=formatted,
            max_tokens=max_tokens,
            verbose=False,
        )

    def reset_chat(self) -> None:
        """Clear multi-turn conversation history."""
        self.chat_history.clear()

    def compute_surprise(self, text: str) -> float:
        """Compute cross-entropy surprisal of `text` under current weights."""
        ids = self.tokenizer.encode(text)
        if len(ids) < 2:
            return 0.0
        arr = mx.array([ids])
        logits = self.model(arr[:, :-1])
        loss = nn.losses.cross_entropy(logits, arr[:, 1:], reduction="mean")
        mx.eval(loss)
        return float(loss.item())

    def wake_chat(self, user_message: str, max_tokens: int = 768) -> Tuple[str, float]:
        """Wake phase interaction: retrieve relevant episodic context + chat template + surprise."""
        self.memory_guard.check(phase="wake_chat")
        hits = self.episodic.retrieve(user_message, top_k=3)
        context_lines = [f"- {ep.raw_fact}" for ep, score in hits if score > 0.25]
        system_prompt = (
            "Tu es Lazarus, un assistant IA local à apprentissage continu tournant sur Apple Silicon. "
            "Réponds de manière claire, concise, rigoureuse et dans la langue de l'utilisateur."
        )
        if context_lines:
            system_prompt += "\n\nSouvenirs pertinents en mémoire :\n" + "\n".join(context_lines)

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        messages.extend(self.chat_history[-10:])
        messages.append({"role": "user", "content": user_message})

        prompt = self._format_chat_prompt(messages, enable_thinking=False)
        response = mlx_lm.generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            verbose=False,
        ).strip()
        surprise = self.compute_surprise(user_message)

        self.chat_history.append({"role": "user", "content": user_message})
        self.chat_history.append({"role": "assistant", "content": response})
        if len(self.chat_history) > 12:
            self.chat_history = self.chat_history[-12:]
        return response, round(surprise, 4)

    def revise_belief(
        self, prompt: str, new_response: str, raw_fact: str = ""
    ) -> Dict[str, Any]:
        """Supersede contradictory episodic memories and queue corrected truth for /sleep."""
        from .belief_revision import BeliefRevisionEngine

        self.memory_guard.check(phase="wake_revise")
        engine = BeliefRevisionEngine()
        matches, new_ep = engine.supersede_episodic(
            self.episodic,
            prompt=prompt,
            new_response=new_response,
            raw_fact=raw_fact or f"{prompt} -> {new_response}",
        )
        self.episodic.save(self.storage_dir / "episodic_memory.json")
        return {
            "contradictions_superseded": len(matches),
            "old_responses": [m.old_response for m in matches],
            "new_episode_id": new_ep.episode_id,
            "unconsolidated_total": len(self.episodic.unconsolidated()),
        }

    def teach(self, fact_or_document: str, task_id: str = "user_knowledge") -> Dict[str, Any]:
        """Wake self-learning: measure surprise -> SEAL self-edit -> store in Episodic Buffer."""
        self.memory_guard.check(phase="wake_teach")
        surprise = self.compute_surprise(fact_or_document)
        self_edit = self.self_editor.generate_self_edit(fact_or_document, surprise=surprise)

        added = 0
        if self_edit.grounded:
            for q, a in self_edit.qa_pairs:
                self.episodic.add(
                    prompt=q,
                    response=a,
                    raw_fact=fact_or_document,
                    task_id=task_id,
                    surprise=surprise,
                )
                added += 1
        self.episodic.save(self.storage_dir / "episodic_memory.json")
        return {
            "surprise": round(surprise, 4),
            "grounded": self_edit.grounded,
            "grounding_score": self_edit.grounding_score,
            "qa_pairs_added": added,
            "unconsolidated_total": len(self.episodic.unconsolidated()),
        }

    def solve_python_problem(self, problem: CodingProblem) -> Dict[str, Any]:
        """Autonomous Problem -> Hypothesis -> Sandbox Test -> Self-Correct -> Learn loop."""
        self.memory_guard.check(phase="wake_solve")
        trace = self.autonomous_coder.solve_and_learn(problem)
        if trace.solved:
            self.python_skills.save(self.storage_dir / "python_skills.json")
            self.episodic.save(self.storage_dir / "episodic_memory.json")
        return {
            "problem_id": trace.problem_id,
            "solved": trace.solved,
            "system_used": trace.system_used,
            "attempts": trace.attempts,
            "crystallized_s0": trace.crystallized_s0,
            "stored_for_sleep_s1": trace.stored_for_sleep_s1,
            "elapsed_ms": trace.elapsed_ms,
            "attempt_errors": trace.attempt_errors,
            "final_code": trace.final_code,
        }

    def sleep(self, steps: Optional[int] = None) -> MLXSleepSummary:
        """Sleep phase on M5 Pro: O-LoRA + Shared-Base EMA SDFT + Balanced Replay + Canary."""
        self.memory_guard.check(phase="sleep_start")
        new_eps = self.episodic.unconsolidated()
        if not new_eps:
            mem = self.memory_guard.check(phase="sleep_noop")
            return MLXSleepSummary(
                accepted=True,
                rolled_back=False,
                steps=0,
                n_new_episodes=0,
                n_replay_episodes=0,
                loss_start=0.0,
                loss_end=0.0,
                canary_before=0.0,
                canary_after=0.0,
                active_ram_gb=mem["active_gb"],
                peak_ram_gb=mem["peak_gb"],
            )

        snaps = [layer.snapshot() for layer in self.olora_layers]
        canary_before = sum(self.compute_surprise(t) for t in self.canary_texts) / max(
            len(self.canary_texts), 1
        )

        # Ensure at least 1:1 balanced replay so long code episodes never overwhelm short anchors
        n_replay = max(len(new_eps), int(len(new_eps) * max(self.config.sleep.replay_ratio, 1.0)))
        replay_eps = self.episodic.sample_balanced_replay(n_samples=n_replay, rng=self.rng)
        train_texts = [ep.training_text for ep in new_eps] + [ep.training_text for ep in replay_eps]

        # Initialize EMA Teacher LoRA weights (base 4-bit weights stay shared & frozen!)
        ema_pairs = [(mx.array(l.lora_a), mx.array(l.lora_b)) for l in self.olora_layers]

        optimizer = optim.AdamW(learning_rate=self.config.sleep.lr)
        n_steps = steps or self.config.sleep.steps
        lambda_orth = self.config.olora.lambda_orth
        lambda_sdft = self.config.sleep.sdft_lambda
        temp = self.config.sleep.sdft_temperature

        def loss_fn(model: nn.Module, tokens: mx.array, teacher_logits: mx.array) -> mx.array:
            logits = model(tokens[:, :-1])
            ce = nn.losses.cross_entropy(logits, tokens[:, 1:], reduction="mean")
            orth = sum((l.orthogonality_loss() for l in self.olora_layers), mx.array(0.0))

            # On-policy Reverse KL against EMA Teacher
            s_logp = nn.log_softmax(logits / temp, axis=-1)
            t_logp = nn.log_softmax(teacher_logits / temp, axis=-1)
            rev_kl = mx.mean(mx.sum(mx.exp(s_logp) * (s_logp - t_logp), axis=-1))
            return ce + lambda_orth * orth + lambda_sdft * rev_kl

        loss_and_grad = nn.value_and_grad(self.model, loss_fn)
        loss_start = 0.0
        loss_end = 0.0

        for step in range(n_steps):
            text = self.rng.choice(train_texts)
            ids = self.tokenizer.encode(text)
            if len(ids) < 2:
                continue
            tokens = mx.array([ids])

            # Evaluate EMA Teacher using the SAME 4-bit base weights (< 0.1 Go extra RAM)
            saved = [(l.lora_a, l.lora_b) for l in self.olora_layers]
            for l, (ea, eb) in zip(self.olora_layers, ema_pairs):
                l.lora_a, l.lora_b = ea, eb
            teacher_logits = mx.stop_gradient(self.model(tokens[:, :-1]))
            mx.eval(teacher_logits)
            for l, (sa, sb) in zip(self.olora_layers, saved):
                l.lora_a, l.lora_b = sa, sb

            loss, grads = loss_and_grad(self.model, tokens, teacher_logits)
            optimizer.update(self.model, grads)
            mx.eval(self.model.parameters(), optimizer.state, loss)

            # Update EMA Teacher LoRA weights
            decay = self.config.sleep.ema_decay
            ema_pairs = [
                (
                    decay * ea + (1.0 - decay) * l.lora_a,
                    decay * eb + (1.0 - decay) * l.lora_b,
                )
                for l, (ea, eb) in zip(self.olora_layers, ema_pairs)
            ]

            val = float(loss.item())
            if step == 0:
                loss_start = val
            loss_end = val

        # Stability Canary check
        canary_after = sum(self.compute_surprise(t) for t in self.canary_texts) / max(
            len(self.canary_texts), 1
        )
        rolled_back = (canary_after - canary_before) > self.config.sleep.canary_max_degradation
        if rolled_back:
            for layer, snap in zip(self.olora_layers, snaps):
                layer.restore(snap)
        else:
            for layer in self.olora_layers:
                layer.commit_subspace()
            self.episodic.mark_consolidated([ep.episode_id for ep in new_eps])
            self.episodic.save(self.storage_dir / "episodic_memory.json")

        mx.clear_cache()
        mem = self.memory_guard.check(phase="sleep_end")
        return MLXSleepSummary(
            accepted=not rolled_back,
            rolled_back=rolled_back,
            steps=n_steps,
            n_new_episodes=len(new_eps),
            n_replay_episodes=len(replay_eps),
            loss_start=round(loss_start, 4),
            loss_end=round(loss_end, 4),
            canary_before=round(canary_before, 4),
            canary_after=round(canary_after, 4),
            active_ram_gb=mem["active_gb"],
            peak_ram_gb=mem["peak_gb"],
        )

    # ------------------------------------------------------------------
    # Lazarus v3/v4: Apple Silicon MLX LoRA Fast-Weight Skill Bank (LoRA-FA)
    # ------------------------------------------------------------------

    def init_orthonormal_lora_a(self, seed: int = 42) -> None:
        """Initialize frozen `lora_a` matrices on the Stiefel manifold (A^T A = I_r).

        Inspired by SOAR (arXiv:2610.16664): orthonormal columns give every archived
        `B_m` skill an identical isometric coordinate system (unit column norm = 1.0,
        matching Kaiming scale) with zero cross-rank correlation and 100% deterministic
        reproducibility across seeds/sessions.
        """
        rng = np.random.default_rng(seed)
        for layer in self.olora_layers:
            in_features, rank = int(layer.lora_a.shape[0]), int(layer.lora_a.shape[1])
            g = rng.standard_normal((in_features, rank)).astype(np.float32)
            q, _ = np.linalg.qr(g, mode="reduced")
            layer.lora_a = mx.array(q.astype(np.float32))
            layer.lora_b = mx.zeros_like(layer.lora_b)
        mx.eval([l.lora_a for l in self.olora_layers], [l.lora_b for l in self.olora_layers])

    def reset_active_lora(self, keep_a_basis: bool = True) -> None:
        """Reset active fast LoRA weights to exact Zero-Delta Anchor (Delta_W = A @ 0 = 0).

        With `keep_a_basis=True` (LoRA-FA), `lora_a` stays as a fixed random Kaiming basis
        so: (1) B=0 gives exact zero delta with non-zero gradient dL/dB = A^T g (no saddle),
        (2) Boltzmann blending A @ sum(pi_m B_m) = sum(pi_m A B_m) is 100% linear (zero cross-terms!),
        and (3) each archived skill stores only B matrices (~2x smaller on disk).
        """
        for layer in self.olora_layers:
            if not keep_a_basis:
                in_features, rank = layer.lora_a.shape
                layer.lora_a = mx.random.normal((in_features, rank)) * (1.0 / math.sqrt(in_features))
            layer.lora_b = mx.zeros_like(layer.lora_b)
        mx.eval([l.lora_a for l in self.olora_layers], [l.lora_b for l in self.olora_layers])

    def export_active_lora_weights(self, only_b: bool = True) -> Dict[str, Any]:
        """Export current active LoRA matrices (default: B-only for exact linear LoRA-FA)."""
        weights: Dict[str, Any] = {}
        for idx, layer in enumerate(self.olora_layers):
            if not only_b:
                weights[f"l{idx:02d}_a"] = mx.array(layer.lora_a)
            weights[f"l{idx:02d}_b"] = mx.array(layer.lora_b)
        return weights

    def load_active_lora_weights(self, weights: Dict[str, Any]) -> None:
        """Load a recalled or Boltzmann-blended LoRA skill into active O-LoRA layers."""
        for idx, layer in enumerate(self.olora_layers):
            ka, kb = f"l{idx:02d}_a", f"l{idx:02d}_b"
            if ka in weights:
                layer.lora_a = mx.array(weights[ka])
            if kb in weights:
                layer.lora_b = mx.array(weights[kb])
        mx.eval([l.lora_a for l in self.olora_layers], [l.lora_b for l in self.olora_layers])

    def _encode_prompt_completion(self, prompt: str, completion: str) -> Tuple[List[int], int]:
        """Encode (prompt, completion) cleanly and return (full_ids, prompt_len)."""
        p_ids = list(self.tokenizer.encode(prompt))
        try:
            c_ids = list(self.tokenizer.encode(completion, add_special_tokens=False))
        except TypeError:
            full_ids = list(self.tokenizer.encode(prompt + completion))
            c_ids = full_ids[len(p_ids) :]
        if not p_ids or not c_ids:
            full_ids = list(self.tokenizer.encode(prompt + completion))
            return full_ids, max(1, len(full_ids) - 1)
        return p_ids + c_ids, len(p_ids)

    def compute_completion_surprise(self, prompt: str, completion: str) -> float:
        """Compute conditional cross-entropy exclusively on `completion` tokens given `prompt`."""
        full_ids, prompt_len = self._encode_prompt_completion(prompt, completion)
        if len(full_ids) < 2 or prompt_len >= len(full_ids):
            return 0.0
        arr = mx.array([full_ids])
        logits = self.model(arr[:, :-1])
        loss = nn.losses.cross_entropy(
            logits[:, prompt_len - 1 :, :],
            arr[:, prompt_len:],
            reduction="mean",
        )
        mx.eval(loss)
        return float(loss.item())

    def fast_ttt_adapt(
        self,
        samples: Sequence[Union[str, Tuple[str, str]]],
        steps: int = 18,
        lr: float = 1e-3,
        freeze_lora_a: bool = True,
        grad_clip: float = 1.0,
        accumulate_batch: bool = False,
        shuffle: bool = True,
        cosine_decay: bool = True,
        early_stop_loss: float = 0.0,
    ) -> Dict[str, Any]:
        """Fast online Test-Time Training on active LoRA adapters (base 4-bit weights frozen).

        Accepts either raw text strings (full-sequence NLL) or `(prompt, completion)` tuples
        (completion-only masked NLL, focusing 100% of LoRA capacity on the rule output).
        When `accumulate_batch=True`, each optimizer step averages gradients across all samples,
        eliminating single-example recency bias and gradient variance.
        """
        self.memory_guard.check(phase="fast_ttt_start")
        encoded: List[Tuple[List[int], int]] = []
        for item in samples:
            if isinstance(item, tuple) and len(item) == 2:
                ids, p_len = self._encode_prompt_completion(item[0], item[1])
                if len(ids) >= 2 and p_len < len(ids):
                    encoded.append((ids, p_len))
            else:
                ids = list(self.tokenizer.encode(str(item)))
                if len(ids) >= 2:
                    encoded.append((ids, 1))

        if not encoded or steps <= 0:
            mem = self.memory_guard.check(phase="fast_ttt_noop")
            return {
                "steps": 0,
                "steps_done": 0,
                "micro_steps": 0,
                "lr": lr,
                "accumulate_batch": accumulate_batch,
                "loss_start": 0.0,
                "loss_end": 0.0,
                "elapsed_s": 0.0,
                "active_ram_gb": mem["active_gb"],
                "peak_ram_gb": mem["peak_gb"],
            }

        for layer in self.olora_layers:
            layer.unfreeze(keys="lora_b", recurse=False)
            if freeze_lora_a:
                layer.freeze(keys="lora_a", recurse=False)

        t0 = time.perf_counter()
        loss_start = 0.0
        loss_end = 0.0
        steps_done = 0
        micro_steps = 0
        try:
            optimizer = optim.AdamW(learning_rate=lr)

            def loss_fn(model: nn.Module, tokens: mx.array, prompt_len: int) -> mx.array:
                logits = model(tokens[:, :-1])
                return nn.losses.cross_entropy(
                    logits[:, prompt_len - 1 :, :],
                    tokens[:, prompt_len:],
                    reduction="mean",
                )

            loss_and_grad = nn.value_and_grad(self.model, loss_fn)
            order = list(range(len(encoded)))
            for step in range(steps):
                if cosine_decay and steps > 1:
                    prog = step / float(steps - 1)
                    cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                    optimizer.learning_rate = cur_lr

                if accumulate_batch:
                    acc_grads: Any = None
                    step_loss_sum = 0.0
                    for ids, p_len in encoded:
                        tokens = mx.array([ids])
                        loss, grads = loss_and_grad(self.model, tokens, p_len)
                        mx.eval(loss, grads)
                        step_loss_sum += float(loss.item())
                        micro_steps += 1
                        if acc_grads is None:
                            acc_grads = grads
                        else:
                            acc_grads = tree_map(
                                lambda a, b: (a + b) if isinstance(a, mx.array) else a,
                                acc_grads,
                                grads,
                            )
                            mx.eval(acc_grads)
                    inv_n = 1.0 / float(len(encoded))
                    mean_grads = tree_map(
                        lambda g: (g * inv_n) if isinstance(g, mx.array) else g,
                        acc_grads,
                    )
                    if grad_clip > 0.0:
                        mean_grads = tree_map(
                            lambda g: mx.clip(g, -grad_clip, grad_clip) if isinstance(g, mx.array) else g,
                            mean_grads,
                        )
                    optimizer.update(self.model, mean_grads)
                    mx.eval(self.model.parameters(), optimizer.state)
                    val = step_loss_sum * inv_n
                else:
                    if shuffle and (step % len(encoded) == 0):
                        self.rng.shuffle(order)
                    ids, p_len = encoded[order[step % len(encoded)]]
                    tokens = mx.array([ids])
                    loss, grads = loss_and_grad(self.model, tokens, p_len)
                    micro_steps += 1
                    if grad_clip > 0.0:
                        grads = tree_map(
                            lambda g: mx.clip(g, -grad_clip, grad_clip) if isinstance(g, mx.array) else g,
                            grads,
                        )
                    optimizer.update(self.model, grads)
                    mx.eval(self.model.parameters(), optimizer.state, loss)
                    val = float(loss.item())

                steps_done = step + 1
                if step == 0:
                    loss_start = val
                loss_end = val
                if accumulate_batch and early_stop_loss > 0.0 and val <= early_stop_loss:
                    break
        finally:
            if freeze_lora_a:
                for layer in self.olora_layers:
                    layer.unfreeze(keys="lora_a", recurse=False)

        elapsed_s = round(time.perf_counter() - t0, 3)
        mx.clear_cache()
        mem = self.memory_guard.check(phase="fast_ttt_end")
        return {
            "steps": steps,
            "steps_done": steps_done,
            "micro_steps": micro_steps,
            "lr": lr,
            "accumulate_batch": accumulate_batch,
            "loss_start": round(loss_start, 4),
            "loss_end": round(loss_end, 4),
            "elapsed_s": elapsed_s,
            "active_ram_gb": mem["active_gb"],
            "peak_ram_gb": mem["peak_gb"],
        }

    def extract_prompt_embeddings(
        self,
        prompts: Sequence[Union[str, Tuple[str, str]]],
        use_zero_anchor: bool = True,
    ) -> List[np.ndarray]:
        """Extract unit-normalized frozen base-model last-token hidden states `h_0(x)`.

        Always evaluates at `Delta_W = 0` (when `use_zero_anchor=True`) so domain prototypes
        live in a 100% stationary, adapter-invariant coordinate frame (~7 KB FP16/skill).
        """
        backbone = getattr(self.model, "model", None)
        if backbone is None:
            return []
        saved = self.export_active_lora_weights(only_b=True) if use_zero_anchor else None
        if use_zero_anchor:
            self.reset_active_lora(keep_a_basis=True)
        embs: List[np.ndarray] = []
        try:
            for item in prompts:
                p_str = item[0] if isinstance(item, tuple) and len(item) == 2 else str(item)
                ids = list(self.tokenizer.encode(p_str))
                if not ids:
                    continue
                h = backbone(mx.array([ids]))[0, -1, :].astype(mx.float32)
                mx.eval(h)
                v = np.asarray(h, dtype=np.float32)
                vn = float(np.linalg.norm(v))
                if vn > 1e-8:
                    embs.append((v / vn).astype(np.float32))
        finally:
            if saved is not None:
                self.load_active_lora_weights(saved)
        return embs

    def crystallize_lora_skill(
        self,
        name: str,
        trailing_loss: float,
        n_obs: int,
        tags: Optional[List[str]] = None,
        only_b: bool = True,
        prototype_prompts: Optional[Sequence[Union[str, Tuple[str, str]]]] = None,
    ) -> Optional[int]:
        """Archive current mastered LoRA weights into persistent FP16 `lora_skill_bank`."""
        proto_embs = (
            self.extract_prompt_embeddings(prototype_prompts, use_zero_anchor=True)
            if prototype_prompts
            else None
        )
        sk = self.lora_skill_bank.crystallize(
            adapter_weights=self.export_active_lora_weights(only_b=only_b),
            trailing_loss=trailing_loss,
            n_obs=n_obs,
            name=name,
            tags=tags,
            prototype_embeddings=proto_embs,
        )
        if sk is not None:
            self.lora_skill_bank.save(self.storage_dir / "lora_skill_bank")
            return sk.skill_id
        return None

    def recall_lora_skill(
        self,
        probes: Sequence[Union[str, Tuple[str, str]]],
        apply_if_adopted: bool = True,
        shift_detected: bool = True,
        only_b: bool = True,
        reset_on_zero_anchor: bool = True,
        base_steps: int = 4,
        use_domain_prototype: bool = True,
        prefilter_top_m: Optional[int] = None,
    ) -> LoRASkillRetrieval:
        """Evaluate Zero-Delta Anchor + archived LoRA skills on probes (forward-only).

        When `use_domain_prototype=True` and archived skills store base-model prototypes,
        uses Factorized Bayesian Routing `P(m | x, y) ∝ P(x | m) · P(y | x, m)` with
        O(1) Domain OOD rejection.
        """
        saved = self.export_active_lora_weights(only_b=only_b)
        q_embs = (
            self.extract_prompt_embeddings(probes, use_zero_anchor=True)
            if use_domain_prototype
            and self.lora_skill_bank.skills
            and any(sk.prototype is not None for sk in self.lora_skill_bank.skills)
            else None
        )

        def eval_fn(cand_weights: Dict[str, Any]) -> float:
            self.load_active_lora_weights(cand_weights)
            vals: List[float] = []
            for p in probes:
                if isinstance(p, tuple) and len(p) == 2:
                    vals.append(self.compute_completion_surprise(p[0], p[1]))
                else:
                    vals.append(self.compute_surprise(str(p)))
            return sum(vals) / max(len(vals), 1)

        ret = self.lora_skill_bank.retrieve_and_blend(
            eval_loss_fn=eval_fn,
            template_weights=saved,
            base_steps=base_steps,
            shift_detected=shift_detected,
            query_embeddings=q_embs,
            prefilter_top_m=prefilter_top_m,
        )
        if apply_if_adopted:
            if ret.adopted:
                self.load_active_lora_weights(ret.blended_weights)
            elif reset_on_zero_anchor:
                self.reset_active_lora(keep_a_basis=only_b)
            else:
                self.load_active_lora_weights(saved)
        else:
            self.load_active_lora_weights(saved)
        mx.clear_cache()
        return ret


