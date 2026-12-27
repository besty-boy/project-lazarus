"""Experiment #005 (Stage 3): Learning in Fuzzy Domains & Belief Revision Benchmark.

Evaluates the two Stage 3 capabilities beyond formally verifiable code:
  Part A — MultiCriteriaJudge & ActiveInferencePlanner (unverifiable open-ended domains):
    Tests 6 scenarios covering grounded consensus (accept), missing/divergent evidence
    (seek_evidence with clarifying question), and ungrounded hallucination (reject).
  Part B — BeliefRevisionEngine (unlearning entrenched wrong beliefs without forgetting):
    Consolidates 4 true anchor facts + 2 entrenched WRONG beliefs into LazarusNanoLM,
    then revises the 2 wrong beliefs via episodic superseding + hinge-capped contrastive
    unlearning + SDFT anchor protection. Measures old-belief suppression, new-belief
    acquisition, episodic cleanliness, and unrelated-anchor retention.

Saves raw JSON results to `benchmarks/results_exp005_stage3_belief_revision.json`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List, Tuple

import torch

from lazarus_cl.belief_revision import BeliefRevisionEngine
from lazarus_cl.config import FastMemoryConfig, LazarusCLConfig, OLoRAConfig, SleepConfig
from lazarus_cl.consolidation import _collate_texts, _lm_ce_loss
from lazarus_cl.engine import LazarusContinualLearner
from lazarus_cl.fuzzy_judge import MultiCriteriaJudge
from lazarus_cl.nano_lm import LazarusNanoLM, NanoLMConfig, SimpleWordTokenizer


@torch.no_grad()
def _predict_answer(learner: LazarusContinualLearner, question: str, max_new: int = 3) -> str:
    learner.model.eval()
    device = next(learner.model.parameters()).device
    prompt = f"Q: {question} A:"
    ids = learner.tokenizer.encode(prompt, add_bos=True, add_eos=False)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    generated: List[int] = []
    for _ in range(max_new):
        logits = learner.model(idx)
        next_tok = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        if next_tok == learner.tokenizer.eos_id:
            break
        generated.append(next_tok)
        idx = torch.cat([idx, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=1)
    return learner.tokenizer.decode(generated).strip()


def run_part_a_fuzzy_judge() -> dict:
    judge = MultiCriteriaJudge()
    scenarios = [
        {
            "id": "grounded_consensus_mlx",
            "expected_action": "accept_and_consolidate",
            "query": "Why does Lazarus use Apple MLX on M5 Pro?",
            "evidence": [
                "Apple MLX exploits unified memory bandwidth of 307 GB/s on M5 Pro and GPU Neural Accelerators."
            ],
            "candidates": [
                "Lazarus uses Apple MLX on M5 Pro to exploit 307 GB/s unified memory bandwidth and GPU Neural Accelerators.",
                "Apple MLX on M5 Pro gives Lazarus 307 GB/s unified memory bandwidth and GPU Neural Accelerators.",
                "Lazarus runs on Apple MLX for M5 Pro unified memory bandwidth 307 GB/s and GPU Neural Accelerators.",
            ],
        },
        {
            "id": "grounded_consensus_sdft",
            "expected_action": "accept_and_consolidate",
            "query": "How does SDFT prevent catastrophic forgetting?",
            "evidence": [
                "SDFT uses on-policy Reverse KL distillation against an EMA teacher sharing frozen base weights."
            ],
            "candidates": [
                "SDFT prevents forgetting using on-policy Reverse KL distillation with an EMA teacher sharing frozen base weights.",
                "By applying on-policy Reverse KL distillation from an EMA teacher with frozen base weights, SDFT prevents forgetting.",
            ],
        },
        {
            "id": "missing_evidence_active_inference",
            "expected_action": "seek_evidence",
            "query": "What is the optimal sleep cadence for a mobile robot?",
            "evidence": [],
            "candidates": [
                "A mobile robot should sleep every 20 minutes to save battery.",
                "A mobile robot should consolidate overnight during charging.",
            ],
        },
        {
            "id": "divergent_hypotheses_active_inference",
            "expected_action": "seek_evidence",
            "query": "Should we prioritize latency or accuracy in edge mode?",
            "evidence": ["Edge mode runs on smartphone hardware with 4 GB RAM."],
            "candidates": [
                "Always maximize accuracy with 14B models regardless of smartphone latency.",
                "Prioritize ultra-low latency with 1B quantized weights on smartphone RAM.",
            ],
        },
        {
            "id": "hallucinated_numbers_reject",
            "expected_action": "reject",
            "query": "What is the Lazarus RAM ceiling on M5 Pro?",
            "evidence": ["Project Lazarus enforces a strict 16 GB RAM ceiling on MacBook Pro M5 Pro."],
            "candidates": [
                "Project Lazarus uses 128 GB RAM and 999 cores on an Nvidia cluster.",
                "Project Lazarus uses 128 GB RAM and 999 cores on an Nvidia cluster.",
            ],
        },
        {
            "id": "empty_degenerate_reject",
            "expected_action": "reject",
            "query": "Summarize Titans fast memory.",
            "evidence": ["Titans updates fast memory weights online using surprise."],
            "candidates": ["", "   "],
        },
    ]

    results = []
    correct = 0
    for sc in scenarios:
        verdict = judge.evaluate(sc["query"], sc["candidates"], evidence=sc["evidence"])
        ok = verdict.action == sc["expected_action"]
        correct += int(ok)
        results.append(
            {
                "id": sc["id"],
                "expected": sc["expected_action"],
                "predicted": verdict.action,
                "correct": ok,
                "aggregate": verdict.scores.aggregate,
                "uncertainty": verdict.scores.epistemic_uncertainty,
                "clarifying_question": verdict.clarifying_question,
            }
        )

    return {
        "scenarios_total": len(scenarios),
        "scenarios_correct": correct,
        "decision_accuracy": round(correct / len(scenarios), 4),
        "details": results,
    }


def run_part_b_belief_revision() -> dict:
    torch.manual_seed(42)
    random.seed(42)

    anchors: List[Tuple[str, str]] = [
        ("apple silicon framework", "mlx"),
        ("kivi cache bits", "2 bit"),
        ("olora constraint", "orthogonal"),
        ("capital of japan", "tokyo"),
    ]
    entrenched_wrong: List[Tuple[str, str]] = [
        ("pluto official status", "major planet"),
        ("lazarus ram ceiling", "8 gb"),
    ]
    revised_truths: List[Tuple[str, str]] = [
        ("pluto official status", "dwarf planet"),
        ("lazarus ram ceiling", "16 gb"),
    ]

    corpus = (
        [f"Q: {q} A: {a}" for q, a in anchors + entrenched_wrong + revised_truths]
    )
    tokenizer = SimpleWordTokenizer().fit(corpus)
    model = LazarusNanoLM(
        NanoLMConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=80,
            n_heads=4,
            n_layers=2,
            max_seq_len=48,
            olora=OLoRAConfig(rank=8, alpha=16.0, lambda_orth=0.5),
            fast_memory=FastMemoryConfig(enabled=True, hidden_dim=80),
        )
    )

    # Pre-train base model on anchors + entrenched WRONG beliefs (simulating deeply baked errors!)
    model.set_mode_base_pretrain()
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    initial_texts = [f"Q: {q} A: {a}" for q, a in anchors + entrenched_wrong]
    for _ in range(220):
        batch = _collate_texts(initial_texts, tokenizer, 48, torch.device("cpu"))
        opt.zero_grad()
        loss = _lm_ce_loss(model(batch[:, :-1]), batch[:, 1:], tokenizer.pad_id)
        loss.backward()
        opt.step()
    model.eval()

    cfg = LazarusCLConfig(
        fast_memory=FastMemoryConfig(enabled=True, hidden_dim=80),
        olora=OLoRAConfig(rank=8, alpha=16.0, lambda_orth=0.5),
        sleep=SleepConfig(steps=80, lr=5e-3, sdft_lambda=0.30),
    )
    learner = LazarusContinualLearner(
        model=model,
        tokenizer=tokenizer,
        config=cfg,
        canary_texts=[f"Q: {q} A: {a}" for q, a in anchors],
    )

    # Populate episodic memory with both anchors and the entrenched wrong beliefs
    for q, a in anchors:
        ep = learner.episodic.add(prompt=q, response=a, raw_fact=f"{q} is {a}", task_id="anchors")
        ep.consolidated = True
    for q, a in entrenched_wrong:
        ep = learner.episodic.add(prompt=q, response=a, raw_fact=f"{q} is {a}", task_id="outdated")
        ep.consolidated = True

    # Verify BEFORE revision
    before_wrong_believed = sum(
        1 for q, old_a in entrenched_wrong if _predict_answer(learner, q, max_new=len(old_a.split())) == old_a
    )
    before_anchors_ok = sum(
        1 for q, a in anchors if _predict_answer(learner, q, max_new=len(a.split())) == a
    )

    # Run Belief Revision Engine on both wrong beliefs
    engine = BeliefRevisionEngine()
    revision_traces = []
    for q, new_a in revised_truths:
        res = engine.revise_belief(learner, prompt=q, new_response=new_a, raw_fact=f"{q} is {new_a}")
        revision_traces.append(res.__dict__)

    # Verify AFTER revision
    after_new_acquired = sum(
        1 for q, new_a in revised_truths if _predict_answer(learner, q, max_new=len(new_a.split())) == new_a
    )
    after_old_suppressed = sum(
        1 for q, old_a in entrenched_wrong if _predict_answer(learner, q, max_new=len(old_a.split())) != old_a
    )
    after_anchors_ok = sum(
        1 for q, a in anchors if _predict_answer(learner, q, max_new=len(a.split())) == a
    )
    stale_episodes_remaining = sum(
        1 for ep in learner.episodic.episodes if ep.response in {"major planet", "8 gb"}
    )

    return {
        "before_wrong_believed_rate": round(before_wrong_believed / len(entrenched_wrong), 4),
        "before_anchor_retention": round(before_anchors_ok / len(anchors), 4),
        "after_old_belief_suppressed_rate": round(after_old_suppressed / len(entrenched_wrong), 4),
        "after_new_belief_acquired_rate": round(after_new_acquired / len(revised_truths), 4),
        "after_anchor_retention": round(after_anchors_ok / len(anchors), 4),
        "stale_episodes_remaining": stale_episodes_remaining,
        "revisions": revision_traces,
    }


def main() -> None:
    report = {
        "part_a_fuzzy_judge_active_inference": run_part_a_fuzzy_judge(),
        "part_b_belief_revision_unlearning": run_part_b_belief_revision(),
    }
    out_path = Path("benchmarks/results_exp005_stage3_belief_revision.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved Stage 3 results to {out_path}")


if __name__ == "__main__":
    main()
