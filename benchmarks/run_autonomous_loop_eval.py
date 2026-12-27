"""Experiment #003: Autonomous Cognitive Loop Benchmark (Q9 & Q10).

Evaluates the complete human-like loop:
    Un problème -> Identification -> Apprentissage -> Solution

Across 4 completely unseen symbolic rule families (5 held-out test instances each = 20 problems)
plus a retroactive retention check on Family 1 after learning Families 2, 3, and 4:
  - Baseline Static SLM (System 1 only, no autonomous learning)
  - LazarusMind (MetacognitiveMonitor + AZR Self-Play + Sleep S2->S1 + SkillLibrary S2->S0)

Saves raw JSON results to `benchmarks/results_exp003_autonomous_loop.json`.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from lazarus_cl.autonomous_mind import LazarusMind, Problem
from lazarus_cl.config import FastMemoryConfig, LazarusCLConfig, OLoRAConfig, SleepConfig
from lazarus_cl.consolidation import _collate_texts, _lm_ce_loss
from lazarus_cl.engine import LazarusContinualLearner
from lazarus_cl.metacognition import MetacognitiveMonitor
from lazarus_cl.nano_lm import LazarusNanoLM, NanoLMConfig, SimpleWordTokenizer
from lazarus_cl.skill_library import safe_eval_expr

# 4 completely unseen rule families (true hidden formulas never given to the model!)
RULE_FAMILIES: List[Dict[str, object]] = [
    {
        "domain": "op_alpha",
        "prefix": "alpha",
        "hidden_rule": "2 * a + b",
        "clues": [([1, 2], 4), ([3, 1], 7), ([2, 5], 9)],
        "test_pairs": [(4, 3), (6, 2), (5, 7), (8, 1), (9, 4)],
    },
    {
        "domain": "op_beta",
        "prefix": "beta",
        "hidden_rule": "a * a - b",
        "clues": [([3, 2], 7), ([4, 1], 15), ([5, 4], 21)],
        "test_pairs": [(6, 5), (7, 3), (8, 4), (5, 2), (9, 6)],
    },
    {
        "domain": "op_gamma",
        "prefix": "gamma",
        "hidden_rule": "a * b + a",
        "clues": [([2, 3], 8), ([4, 2], 12), ([3, 5], 18)],
        "test_pairs": [(5, 4), (6, 3), (7, 2), (4, 6), (8, 5)],
    },
    {
        "domain": "op_delta",
        "prefix": "delta",
        "hidden_rule": "(a + b) * 2",
        "clues": [([1, 3], 8), ([2, 4], 12), ([5, 2], 14)],
        "test_pairs": [(6, 4), (3, 7), (8, 1), (5, 5), (9, 3)],
    },
]


def build_base_learner(seed: int = 42) -> LazarusContinualLearner:
    torch.manual_seed(seed)
    random.seed(seed)

    # Pre-build vocabulary covering numbers -20..200 and rule prefixes
    vocab_seed = [
        "Q: anchor apple framework A: mlx",
        "Q: anchor m5 bandwidth A: 307",
        "alpha beta gamma delta",
    ] + [str(n) for n in range(-20, 200)]
    tokenizer = SimpleWordTokenizer().fit(vocab_seed)

    model = LazarusNanoLM(
        NanoLMConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=64,
            n_heads=4,
            n_layers=2,
            max_seq_len=48,
            olora=OLoRAConfig(rank=8, alpha=16.0, lambda_orth=0.5),
            fast_memory=FastMemoryConfig(enabled=True, hidden_dim=64),
        )
    )
    # Pre-train on 2 anchor facts only (knows NOTHING about alpha/beta/gamma/delta!)
    anchor_texts = [
        "Q: anchor apple framework A: mlx",
        "Q: anchor m5 bandwidth A: 307",
    ]
    model.set_mode_base_pretrain()
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    for _ in range(140):
        batch = _collate_texts(anchor_texts, tokenizer, 48, torch.device("cpu"))
        opt.zero_grad()
        loss = _lm_ce_loss(model(batch[:, :-1]), batch[:, 1:], tokenizer.pad_id)
        loss.backward()
        opt.step()
    model.eval()

    cfg = LazarusCLConfig(
        olora=OLoRAConfig(rank=8, alpha=16.0, lambda_orth=0.5),
        sleep=SleepConfig(
            steps=45,
            batch_size=8,
            lr=6e-3,
            replay_ratio=0.4,
            sdft_lambda=0.25,
            canary_max_degradation=1.0,
        ),
        auto_sleep_episode_threshold=999,
        seed=seed,
    )
    learner = LazarusContinualLearner(
        model=model,
        tokenizer=tokenizer,
        config=cfg,
        canary_texts=anchor_texts,
    )
    for t_q, t_a in [("anchor apple framework", "mlx"), ("anchor m5 bandwidth", "307")]:
        ep = learner.episodic.add(prompt=t_q, response=t_a, raw_fact=f"{t_q} is {t_a}", task_id="anchor", surprise=1.0)
        ep.consolidated = True
    return learner


def main() -> None:
    learner = build_base_learner(seed=42)

    # 1. Baseline: Static SLM (System 1 only) before any autonomous learning
    static_correct = 0
    total_problems = 0
    for fam in RULE_FAMILIES:
        prefix = str(fam["prefix"])
        rule = str(fam["hidden_rule"])
        for a, b in fam["test_pairs"]:  # type: ignore[union-attr]
            total_problems += 1
            expected = str(safe_eval_expr(rule, {"a": a, "b": b}))
            pred = learner.answer(f"{prefix} {a} {b}", max_new_tokens=4)
            if pred.strip() == expected:
                static_correct += 1
    static_acc = static_correct / max(total_problems, 1)

    # 2. LazarusMind: Full 4-Stage Autonomous Cognitive Loop
    mind = LazarusMind(
        learner=learner,
        monitor=MetacognitiveMonitor(entropy_threshold=1.0, consistency_threshold=0.75, n_rollouts=3),
        enable_system0=True,
    )

    first_encounter_ms: List[float] = []
    subsequent_ms: List[float] = []
    per_family_summary: List[Dict[str, object]] = []

    for fam in RULE_FAMILIES:
        domain = str(fam["domain"])
        prefix = str(fam["prefix"])
        rule = str(fam["hidden_rule"])
        clues: List[Tuple[List[int], int]] = fam["clues"]  # type: ignore[assignment]
        fam_solved = 0
        fam_s2_calls = 0
        fam_s0_calls = 0
        discovered = None

        for idx, (a, b) in enumerate(fam["test_pairs"]):  # type: ignore[arg-type]
            expected = str(safe_eval_expr(rule, {"a": a, "b": b}))
            prob = Problem(
                problem_id=f"{domain}_{idx}",
                domain=domain,
                query=f"{prefix} {a} {b}",
                pattern_prefix=prefix,
                examples=clues,
                verifier=lambda cand, exp=expected: cand.strip() == exp,
            )
            tr = mind.solve_autonomously(prob, curriculum_size=12, consolidate_s1=True)
            if tr.stage4_verified:
                fam_solved += 1
            if tr.system_used == "system2_autonomous_learning":
                fam_s2_calls += 1
                discovered = tr.stage3_discovered_rule
                first_encounter_ms.append(tr.elapsed_ms)
            elif tr.system_used == "system0_skill":
                fam_s0_calls += 1
                subsequent_ms.append(tr.elapsed_ms)

        per_family_summary.append(
            {
                "domain": domain,
                "hidden_rule": rule,
                "discovered_rule": discovered,
                "solved": f"{fam_solved}/5",
                "system2_calls": fam_s2_calls,
                "system0_instant_calls": fam_s0_calls,
            }
        )

    # 3. Retroactive Retention Check: re-test Family 0 (op_alpha) on brand-new inputs (10, 7)
    # AFTER learning Families 1, 2, and 3!
    retro_expected = str(safe_eval_expr("2 * a + b", {"a": 10, "b": 7}))
    retro_trace = mind.solve_autonomously(
        Problem(
            problem_id="retro_alpha_unseen",
            domain="op_alpha",
            query="alpha 10 7",
            pattern_prefix="alpha",
            examples=[],  # ZERO clues provided now — must rely solely on crystallized knowledge!
            verifier=lambda cand: cand.strip() == retro_expected,
        )
    )

    # 4. Anchor retention check (verify original base facts weren't forgotten!)
    anchor_ok = (
        learner.answer("anchor apple framework", max_new_tokens=4) == "mlx"
        and learner.answer("anchor m5 bandwidth", max_new_tokens=4) == "307"
    )

    stats = mind.cognitive_stats()
    avg_first_ms = sum(first_encounter_ms) / max(len(first_encounter_ms), 1)
    avg_sub_ms = sum(subsequent_ms) / max(len(subsequent_ms), 1)

    report = {
        "baseline_static_slm_acc": round(static_acc, 4),
        "lazarus_mind_solve_rate": stats["solve_rate"],
        "total_problems_evaluated": stats["total_problems"],
        "by_system": stats["by_system"],
        "system2_escalation_rate": stats["system2_escalation_rate"],
        "crystallized_skills_count": stats["crystallized_skills_count"],
        "avg_first_encounter_learning_ms": round(avg_first_ms, 2),
        "avg_subsequent_instant_ms": round(avg_sub_ms, 4),
        "speedup_factor_think_once_act_fast": round(avg_first_ms / max(avg_sub_ms, 1e-4), 1),
        "retroactive_unseen_alpha_10_7_solved": retro_trace.stage4_verified,
        "retroactive_system_used": retro_trace.system_used,
        "anchor_facts_retained": anchor_ok,
        "per_family": per_family_summary,
    }

    print(json.dumps(report, indent=2))
    out_path = Path("benchmarks/results_exp003_autonomous_loop.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
