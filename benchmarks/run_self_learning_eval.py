"""Experiment #002: Autonomous Self-Learning & Anti-Collapse Canary Benchmark (Q8).

Tests the complete autonomous self-learning loop:
  1. Novelty detection: high surprise on unseen raw facts vs. low surprise on known facts.
  2. SEAL Self-Editor: distills raw declarative sentences into grounded atomic Q&A pairs,
     and rejects ungrounded/hallucinated edits.
  3. Sleep consolidation: converts episodic memories into slow weights -> verifies
     surprise drop and no-context Q&A recall.
  4. Anti-Collapse Stability Canary: injects corrupted/contradictory training data with
     a strict canary threshold and verifies AUTOMATIC ROLLBACK protects prior knowledge.

Saves raw JSON results to `benchmarks/results_exp002_self_learning.json`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch

from lazarus_cl.config import FastMemoryConfig, LazarusCLConfig, OLoRAConfig, SleepConfig
from lazarus_cl.consolidation import _collate_texts, _lm_ce_loss
from lazarus_cl.engine import LazarusContinualLearner
from lazarus_cl.nano_lm import LazarusNanoLM, NanoLMConfig, SimpleWordTokenizer
from lazarus_cl.self_editor import SelfEditor


def main() -> None:
    torch.manual_seed(42)
    random.seed(42)

    known_facts = [
        ("m5 pro bandwidth", "307 gbs"),
        ("lazarus ram ceiling", "16 gb"),
        ("apple silicon framework", "mlx"),
        ("kivi cache bits", "2 bit"),
    ]
    novel_raw_sentences = [
        "europa moon is icy ocean",
        "olympus mons is mars volcano",
        "voyager probe is interstellar",
        "graphene sheet is carbon lattice",
    ]
    novel_eval_pairs = [
        ("what is europa moon", "icy ocean"),
        ("what is olympus mons", "mars volcano"),
        ("what is voyager probe", "interstellar"),
        ("what is graphene sheet", "carbon lattice"),
    ]

    corpus = (
        [f"Q: {q} A: {a}" for q, a in known_facts]
        + novel_raw_sentences
        + [f"Q: {q} A: {a}" for q, a in novel_eval_pairs]
        + ["Q: corrupted noise A: xyz zzz qqq"]
    )
    tokenizer = SimpleWordTokenizer().fit(corpus)

    # Pre-train base model on known_facts
    model = LazarusNanoLM(
        NanoLMConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=80,
            n_heads=4,
            n_layers=2,
            max_seq_len=64,
            olora=OLoRAConfig(rank=8, alpha=16.0, lambda_orth=0.5),
            fast_memory=FastMemoryConfig(enabled=True, hidden_dim=80, surprise_threshold=1.2),
        )
    )
    model.set_mode_base_pretrain()
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    known_texts = [f"Q: {q} A: {a}" for q, a in known_facts]
    for _ in range(200):
        batch = _collate_texts(known_texts, tokenizer, 64, torch.device("cpu"))
        opt.zero_grad()
        loss = _lm_ce_loss(model(batch[:, :-1]), batch[:, 1:], tokenizer.pad_id)
        loss.backward()
        opt.step()
    model.eval()

    cfg = LazarusCLConfig(
        fast_memory=FastMemoryConfig(enabled=True, hidden_dim=80, surprise_threshold=1.2),
        olora=OLoRAConfig(rank=8, alpha=16.0, lambda_orth=0.5),
        sleep=SleepConfig(
            steps=100,
            batch_size=8,
            lr=6e-3,
            replay_ratio=0.45,
            sdft_lambda=0.25,
            canary_max_degradation=0.5,
        ),
        auto_sleep_episode_threshold=99,
    )
    learner = LazarusContinualLearner(
        model=model,
        tokenizer=tokenizer,
        config=cfg,
        canary_texts=known_texts,
    )
    # Seed episodic buffer with consolidated known facts for replay
    for q, a in known_facts:
        ep = learner.episodic.add(prompt=q, response=a, raw_fact=f"{q} is {a}", task_id="known", surprise=1.0)
        ep.consolidated = True

    # Step 1: Surprise detection (known vs novel)
    known_surprises = [
        learner.observe(f"Q: {q} A: {a}", task_id="known", force_store=False, auto_sleep=False).surprise
        for q, a in known_facts
    ]
    novel_results = [
        learner.observe(sent, task_id="novel_science", force_store=False, auto_sleep=False)
        for sent in novel_raw_sentences
    ]
    novel_surprises_before = [r.surprise for r in novel_results]

    # Step 2: Test hallucination / grounding filter in SEAL SelfEditor
    hallucinating_editor = SelfEditor(
        generator_fn=lambda _: "Q: random unrelated zebra\nA: purple banana helicopter",
        min_grounding_overlap=0.25,
    )
    hallucinated_edit = hallucinating_editor.generate_self_edit("europa moon is icy ocean")

    # Step 3: Sleep consolidation
    sleep_report = learner.sleep()

    # Measure surprise & no-context Q&A recall AFTER Sleep
    novel_surprises_after = []
    novel_correct = 0
    for q, expected in novel_eval_pairs:
        ids = tokenizer.encode(f"Q: {q} A: {expected}")
        s_after = model.compute_surprise(torch.tensor([ids], dtype=torch.long), pad_id=tokenizer.pad_id)
        novel_surprises_after.append(round(s_after, 4))
        ans = learner.answer(q, max_new_tokens=5, use_episodic_hint=False)
        if ans == expected:
            novel_correct += 1

    known_correct = 0
    for q, expected in known_facts:
        ans = learner.answer(q, max_new_tokens=5, use_episodic_hint=False)
        if ans == expected:
            known_correct += 1

    # Step 4: Stability Canary Rollback Stress Test (poisoned contradictory batch)
    learner.consolidator.config.canary_max_degradation = 0.02  # strict guard
    learner.consolidator.config.lr = 0.05  # intentionally aggressive
    for _ in range(6):
        learner.episodic.add(
            prompt="m5 pro bandwidth",
            response="corrupted noise xyz",
            raw_fact="corrupted poison",
            task_id="poison",
            surprise=9.0,
        )
    poison_report = learner.sleep(use_olora=False, use_sdft=False, use_replay=False)

    # Verify known facts survived untouched after rollback!
    known_after_poison = sum(
        1 for q, exp in known_facts if learner.answer(q, max_new_tokens=5) == exp
    )

    summary = {
        "mean_surprise_known_facts": round(sum(known_surprises) / len(known_surprises), 4),
        "mean_surprise_novel_before_sleep": round(
            sum(novel_surprises_before) / len(novel_surprises_before), 4
        ),
        "mean_surprise_novel_after_sleep": round(
            sum(novel_surprises_after) / len(novel_surprises_after), 4
        ),
        "novel_stored_by_surprise_gate": sum(1 for r in novel_results if r.stored_in_episodic),
        "hallucinated_self_edit_rejected": not hallucinated_edit.grounded,
        "sleep_accepted": sleep_report.accepted,
        "novel_no_context_recall_acc": round(novel_correct / len(novel_eval_pairs), 4),
        "known_retention_after_sleep": round(known_correct / len(known_facts), 4),
        "poison_sleep_rolled_back": poison_report.rolled_back,
        "known_retention_after_poison_rollback": round(known_after_poison / len(known_facts), 4),
    }

    print(json.dumps(summary, indent=2))
    out_path = Path("benchmarks/results_exp002_self_learning.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
