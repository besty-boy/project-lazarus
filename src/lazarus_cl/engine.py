"""High-level Wake / Sleep Continual Learning Orchestrator (PyTorch backend)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from .config import LazarusCLConfig, MemoryGuard
from .consolidation import SleepConsolidator, SleepReport
from .episodic_memory import Episode, EpisodicMemoryBuffer
from .nano_lm import LazarusNanoLM, SimpleWordTokenizer
from .self_editor import SelfEdit, SelfEditor


@dataclass
class WakeResult:
    """Outcome of a single Wake observation or self-learning step."""

    surprise: float
    stored_in_episodic: bool
    self_edit: Optional[SelfEdit]
    n_episodes_added: int
    fast_memory_surprise: float
    auto_sleep_triggered: bool
    sleep_report: Optional[SleepReport] = None


class LazarusContinualLearner:
    """End-to-end 3-tier continual learner (Titans Fast Memory + SEAL + Sleep O-LoRA/SDFT)."""

    def __init__(
        self,
        model: LazarusNanoLM,
        tokenizer: SimpleWordTokenizer,
        config: LazarusCLConfig | None = None,
        canary_texts: Sequence[str] = (),
    ) -> None:
        self.config = config or LazarusCLConfig()
        self.model = model
        self.tokenizer = tokenizer
        self.canary_texts: List[str] = list(canary_texts)

        self.memory_guard = MemoryGuard(self.config.memory_budget)
        self.episodic = EpisodicMemoryBuffer(capacity=self.config.episodic_capacity)
        self.self_editor = SelfEditor()
        self.consolidator = SleepConsolidator(
            model=self.model,
            tokenizer=self.tokenizer,
            config=self.config.sleep,
            memory_guard=self.memory_guard,
            lambda_orth=self.config.olora.lambda_orth,
            seed=self.config.seed,
        )
        self.sleep_history: List[SleepReport] = []

    def observe(
        self,
        raw_text: str,
        task_id: str = "general",
        force_store: bool = False,
        auto_sleep: bool = True,
    ) -> WakeResult:
        """Wake phase: read new info, measure surprise, update fast memory, self-edit if novel."""
        self.memory_guard.check(phase="wake_observe")
        device = self.model.tok_emb.weight.device
        ids = self.tokenizer.encode(raw_text)[: self.model.cfg.max_seq_len]
        x = torch.tensor([ids], dtype=torch.long, device=device)

        # 1. Measure cross-entropy surprise BEFORE updating fast memory
        surprise = self.model.compute_surprise(x, pad_id=self.tokenizer.pad_id)

        # 2. Online update of Tier 1 TitansFastMemory (milliseconds)
        self.model.eval()
        with torch.no_grad():
            self.model(x, update_fast_memory=True)
        fm_modules = self.model.fast_memory_modules()
        fm_surprise = fm_modules[0].last_surprise if fm_modules else 0.0

        # 3. Surprise-gated SEAL Self-Edit & Tier 2 Episodic Storage
        should_store = force_store or (surprise >= self.config.fast_memory.surprise_threshold)
        self_edit: Optional[SelfEdit] = None
        added = 0

        if should_store:
            self_edit = self.self_editor.generate_self_edit(raw_text, surprise=surprise)
            if self_edit.grounded:
                for q, a in self_edit.qa_pairs:
                    self.episodic.add(
                        prompt=q,
                        response=a,
                        raw_fact=raw_text,
                        task_id=task_id,
                        surprise=surprise,
                    )
                    added += 1

        # 4. Optional automatic Sleep trigger when episodic buffer accumulates enough novel items
        sleep_report: Optional[SleepReport] = None
        auto_triggered = False
        if (
            auto_sleep
            and len(self.episodic.unconsolidated()) >= self.config.auto_sleep_episode_threshold
        ):
            sleep_report = self.sleep()
            auto_triggered = True

        return WakeResult(
            surprise=round(surprise, 4),
            stored_in_episodic=(added > 0),
            self_edit=self_edit,
            n_episodes_added=added,
            fast_memory_surprise=round(fm_surprise, 4),
            auto_sleep_triggered=auto_triggered,
            sleep_report=sleep_report,
        )

    def answer(self, question: str, max_new_tokens: int = 10, use_episodic_hint: bool = False) -> str:
        """Answer a query using slow weights + fast weights (and optional episodic retrieval)."""
        self.model.eval()
        prompt = f"Q: {question.strip()} A:"
        if use_episodic_hint:
            hits = self.episodic.retrieve(question, top_k=1)
            if hits and hits[0][1] > 0.35:
                ep = hits[0][0]
                prompt = f"Fact: {ep.raw_fact} Q: {question.strip()} A:"

        prompt_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        gen_ids = self.model.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_id=self.tokenizer.eos_id,
            update_fast_memory=False,
        )
        new_ids = gen_ids[len(prompt_ids) :]
        return self.tokenizer.decode(new_ids, skip_special=True).strip()

    def sleep(
        self,
        use_olora: bool = True,
        use_sdft: bool = True,
        use_replay: bool = True,
    ) -> SleepReport:
        """Trigger an offline Sleep consolidation cycle."""
        report = self.consolidator.consolidate(
            episodic_buffer=self.episodic,
            canary_texts=self.canary_texts,
            use_olora=use_olora,
            use_sdft=use_sdft,
            use_replay=use_replay,
        )
        self.sleep_history.append(report)
        if self.config.storage_dir is not None:
            self.save_memory(Path(self.config.storage_dir) / "episodic_memory.json")
        return report

    def save_memory(self, path: Path) -> None:
        self.episodic.save(path)

    def status(self) -> Dict[str, object]:
        total_p, train_p = self.model.count_parameters()
        return {
            "total_params": total_p,
            "trainable_lora_params": train_p,
            "episodes_total": len(self.episodic),
            "episodes_unconsolidated": len(self.episodic.unconsolidated()),
            "sleep_cycles_completed": len(self.sleep_history),
            "memory": self.memory_guard.check(phase="status"),
        }
