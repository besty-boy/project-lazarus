"""Experiment #001: Continual Learning Ablation Benchmark (Q7).

Compares 5 sequential learning strategies starting from the EXACT same pre-trained
LazarusNanoLM checkpoint across 4 sequential knowledge domains (Task 0 -> 1 -> 2 -> 3):
  1. Naive Full Fine-Tuning (baseline showing catastrophic forgetting)
  2. Standard LoRA (sequential LoRA without CL regularization)
  3. O-LoRA Only (orthogonal subspace regularization, no replay)
  4. LoRA + Episodic Replay
  5. Lazarus-CL Full (TitansFastMemory + O-LoRA + SDFT EMA Reverse-KL + Replay + REM + Canary)

Saves raw JSON and CSV results to `benchmarks/results_exp001_ablation.{json,csv}`.
"""

from __future__ import annotations

import copy
import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from lazarus_cl.config import (
    FastMemoryConfig,
    LazarusCLConfig,
    MemoryBudgetConfig,
    MemoryGuard,
    OLoRAConfig,
    SleepConfig,
)
from lazarus_cl.consolidation import SleepConsolidator, _collate_texts, _lm_ce_loss
from lazarus_cl.episodic_memory import EpisodicMemoryBuffer
from lazarus_cl.nano_lm import LazarusNanoLM, NanoLMConfig, SimpleWordTokenizer

# 4 distinct knowledge domains (8 factual QA pairs each = 32 facts total)
DOMAINS: Dict[str, List[Tuple[str, str]]] = {
    "task0_hardware": [
        ("m5 pro bandwidth", "307 gbs"),
        ("lazarus ram ceiling", "16 gb"),
        ("m5 pro total ram", "24 gb"),
        ("apple silicon framework", "mlx"),
        ("m5 gpu feature", "neural accelerators"),
        ("decode bottleneck", "memory bandwidth"),
        ("prefill bottleneck", "compute bound"),
        ("local user batch", "batch 1"),
    ],
    "task1_quantization": [
        ("bitnet weight set", "ternary"),
        ("kivi cache bits", "2 bit"),
        ("awq protected weights", "1 percent"),
        ("qlora base precision", "4 bit"),
        ("fp16 byte size", "2 bytes"),
        ("int4 byte size", "half byte"),
        ("kv cache issue", "outliers"),
        ("perplexity metric", "lower better"),
    ],
    "task2_continual": [
        ("titans update signal", "surprise"),
        ("olora constraint", "orthogonal"),
        ("sdft divergence", "reverse kl"),
        ("sdft teacher type", "ema"),
        ("seal output type", "self edit"),
        ("sleep consolidation", "nrem"),
        ("sleep rehearsal", "dreaming"),
        ("collapse safeguard", "canary"),
    ],
    "task3_science": [
        ("nearest star", "proxima"),
        ("capital of japan", "tokyo"),
        ("water formula", "h2o"),
        ("speed of light", "300000 kms"),
        ("planet with rings", "saturn"),
        ("python creator", "guido"),
        ("dna shape", "double helix"),
        ("largest ocean", "pacific"),
    ],
}

TASK_NAMES = list(DOMAINS.keys())


def format_qa(q: str, a: str) -> str:
    return f"Q: {q} A: {a}"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate_task(
    model: LazarusNanoLM,
    tokenizer: SimpleWordTokenizer,
    pairs: List[Tuple[str, str]],
) -> Tuple[float, float]:
    """Return (exact_match_accuracy, mean_loss) on a task's QA pairs."""
    model.eval()
    correct = 0
    losses: List[float] = []
    device = model.tok_emb.weight.device

    for q, expected in pairs:
        prompt = f"Q: {q} A:"
        prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        gen_ids = model.generate(
            prompt_ids,
            max_new_tokens=6,
            eos_id=tokenizer.eos_id,
            update_fast_memory=False,
        )
        pred = tokenizer.decode(gen_ids[len(prompt_ids) :], skip_special=True).strip()
        if pred == expected.strip().lower():
            correct += 1

        full_ids = tokenizer.encode(format_qa(q, expected))
        batch = torch.tensor([full_ids], dtype=torch.long, device=device)
        logits = model(batch[:, :-1], update_fast_memory=False)
        loss = _lm_ce_loss(logits, batch[:, 1:], tokenizer.pad_id)
        losses.append(float(loss.item()))

    acc = correct / max(len(pairs), 1)
    mean_loss = sum(losses) / max(len(losses), 1)
    return acc, mean_loss


def pretrain_base_model(
    tokenizer: SimpleWordTokenizer,
    seed: int = 42,
    steps: int = 240,
) -> LazarusNanoLM:
    """Pre-train the shared base model on Task 0 (initial knowledge)."""
    set_seed(seed)
    cfg = NanoLMConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=96,
        n_heads=4,
        n_layers=2,
        max_seq_len=64,
        olora=OLoRAConfig(rank=8, alpha=16.0, lambda_orth=0.5),
        fast_memory=FastMemoryConfig(enabled=True, hidden_dim=96),
    )
    model = LazarusNanoLM(cfg)
    model.set_mode_base_pretrain()
    # Keep LoRA inactive during base pre-training so base weights absorb Task 0
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad = False

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=4e-3,
        weight_decay=1e-4,
    )
    texts = [format_qa(q, a) for q, a in DOMAINS["task0_hardware"]]
    rng = random.Random(seed)

    model.train()
    for _ in range(steps):
        batch_texts = rng.choices(texts, k=len(texts))
        batch = _collate_texts(batch_texts, tokenizer, cfg.max_seq_len, torch.device("cpu"))
        optimizer.zero_grad()
        logits = model(batch[:, :-1], update_fast_memory=False)
        loss = _lm_ce_loss(logits, batch[:, 1:], tokenizer.pad_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    model.eval()
    return model


def run_naive_full_ft(
    base_model: LazarusNanoLM,
    tokenizer: SimpleWordTokenizer,
    steps_per_task: int = 100,
    seed: int = 42,
) -> Dict[str, object]:
    """Strategy 1: Naive sequential full-model fine-tuning."""
    set_seed(seed)
    model = copy.deepcopy(base_model)
    model.set_mode_base_pretrain()
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad = False

    t0 = time.perf_counter()
    acc_matrix: List[List[float]] = []

    # Row 0: after Task 0 pre-training
    acc_matrix.append([evaluate_task(model, tokenizer, DOMAINS[t])[0] for t in TASK_NAMES])

    rng = random.Random(seed)
    for task_idx in range(1, len(TASK_NAMES)):
        tname = TASK_NAMES[task_idx]
        texts = [format_qa(q, a) for q, a in DOMAINS[tname]]
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=3e-3,
            weight_decay=1e-4,
        )
        model.train()
        for _ in range(steps_per_task):
            batch_texts = rng.choices(texts, k=len(texts))
            batch = _collate_texts(batch_texts, tokenizer, model.cfg.max_seq_len, torch.device("cpu"))
            optimizer.zero_grad()
            logits = model(batch[:, :-1], update_fast_memory=False)
            loss = _lm_ce_loss(logits, batch[:, 1:], tokenizer.pad_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        acc_matrix.append([evaluate_task(model, tokenizer, DOMAINS[t])[0] for t in TASK_NAMES])

    elapsed = time.perf_counter() - t0
    return summarize_strategy("Naive Full FT", acc_matrix, elapsed)


def run_cl_strategy(
    name: str,
    base_model: LazarusNanoLM,
    tokenizer: SimpleWordTokenizer,
    use_olora: bool,
    use_sdft: bool,
    use_replay: bool,
    enable_dreaming: bool,
    use_fast_memory: bool,
    steps_per_task: int = 120,
    seed: int = 42,
) -> Dict[str, object]:
    """Run any LoRA / Lazarus-CL ablation variant across Task 1 -> Task 2 -> Task 3."""
    set_seed(seed)
    model = copy.deepcopy(base_model)
    for fm in model.fast_memory_modules():
        fm.config.enabled = use_fast_memory
        fm.reset_fast_memory()

    guard = MemoryGuard(MemoryBudgetConfig(max_ram_gb=16.0))
    buf = EpisodicMemoryBuffer(capacity=500)
    # Seed episodic buffer with Task 0 anchor memories (representing prior experience)
    for q, a in DOMAINS["task0_hardware"]:
        ep = buf.add(prompt=q, response=a, raw_fact=f"{q} is {a}", task_id="task0_hardware", surprise=2.0)
        ep.consolidated = True

    sleep_cfg = SleepConfig(
        steps=steps_per_task,
        batch_size=8,
        lr=6e-3,
        replay_ratio=0.45,
        sdft_lambda=0.30 if use_sdft else 0.0,
        sdft_temperature=1.5,
        ema_decay=0.90,
        enable_dreaming=enable_dreaming,
        dream_samples=8,
        canary_max_degradation=1.5,  # allow normal learning; tested strictly in Exp #002
        soft_reset_fast_memory=0.5,
    )
    consolidator = SleepConsolidator(
        model=model,
        tokenizer=tokenizer,
        config=sleep_cfg,
        memory_guard=guard,
        lambda_orth=0.5 if use_olora else 0.0,
        seed=seed,
    )

    t0 = time.perf_counter()
    acc_matrix: List[List[float]] = []
    acc_matrix.append([evaluate_task(model, tokenizer, DOMAINS[t])[0] for t in TASK_NAMES])

    canary_texts = [format_qa(q, a) for q, a in DOMAINS["task0_hardware"][:4]]

    for task_idx in range(1, len(TASK_NAMES)):
        tname = TASK_NAMES[task_idx]
        for q, a in DOMAINS[tname]:
            # Wake phase: update fast memory if enabled & capture episode
            if use_fast_memory:
                ids = tokenizer.encode(format_qa(q, a))
                x = torch.tensor([ids], dtype=torch.long)
                with torch.no_grad():
                    model(x, update_fast_memory=True)
            buf.add(prompt=q, response=a, raw_fact=f"{q} is {a}", task_id=tname, surprise=3.0)

        consolidator.consolidate(
            episodic_buffer=buf,
            canary_texts=canary_texts if (use_olora and use_sdft) else (),
            use_olora=use_olora,
            use_sdft=use_sdft,
            use_replay=use_replay,
        )
        acc_matrix.append([evaluate_task(model, tokenizer, DOMAINS[t])[0] for t in TASK_NAMES])

    elapsed = time.perf_counter() - t0
    return summarize_strategy(name, acc_matrix, elapsed)


def summarize_strategy(
    name: str,
    acc_matrix: List[List[float]],
    elapsed_s: float,
) -> Dict[str, object]:
    """Compute Final Avg Acc, Plasticity, Backward Transfer (BWT), and Old-Task Retention."""
    n_tasks = len(TASK_NAMES)
    final_row = acc_matrix[-1]
    final_avg = sum(final_row) / n_tasks
    plasticity = sum(acc_matrix[i][i] for i in range(1, n_tasks)) / (n_tasks - 1)
    bwt = sum(acc_matrix[-1][i] - acc_matrix[i][i] for i in range(n_tasks - 1)) / (n_tasks - 1)
    old_retention = sum(final_row[:-1]) / (n_tasks - 1)
    rss_gb = MemoryGuard().current_rss_gb()

    return {
        "strategy": name,
        "final_avg_acc": round(final_avg, 4),
        "plasticity_new_tasks": round(plasticity, 4),
        "old_tasks_retention": round(old_retention, 4),
        "backward_transfer_bwt": round(bwt, 4),
        "final_per_task_acc": {TASK_NAMES[i]: round(final_row[i], 4) for i in range(n_tasks)},
        "accuracy_matrix": [[round(v, 4) for v in row] for row in acc_matrix],
        "elapsed_sec": round(elapsed_s, 2),
        "rss_gb": round(rss_gb, 4),
    }


def main() -> None:
    all_texts = [format_qa(q, a) for pairs in DOMAINS.values() for q, a in pairs]
    tokenizer = SimpleWordTokenizer().fit(all_texts)

    print("Pre-training shared LazarusNanoLM base checkpoint on Task 0 (Hardware)...")
    base_model = pretrain_base_model(tokenizer, seed=42, steps=240)
    t0_acc, t0_loss = evaluate_task(base_model, tokenizer, DOMAINS["task0_hardware"])
    print(f"  Base Task 0 Accuracy = {t0_acc * 100:.1f}% | Loss = {t0_loss:.4f}\n")

    results: List[Dict[str, object]] = [
        run_naive_full_ft(base_model, tokenizer, steps_per_task=100, seed=42),
        run_cl_strategy(
            "Standard LoRA",
            base_model,
            tokenizer,
            use_olora=False,
            use_sdft=False,
            use_replay=False,
            enable_dreaming=False,
            use_fast_memory=False,
        ),
        run_cl_strategy(
            "O-LoRA Only",
            base_model,
            tokenizer,
            use_olora=True,
            use_sdft=False,
            use_replay=False,
            enable_dreaming=False,
            use_fast_memory=False,
        ),
        run_cl_strategy(
            "LoRA + Replay",
            base_model,
            tokenizer,
            use_olora=False,
            use_sdft=False,
            use_replay=True,
            enable_dreaming=False,
            use_fast_memory=False,
        ),
        run_cl_strategy(
            "Lazarus-CL (Full)",
            base_model,
            tokenizer,
            use_olora=True,
            use_sdft=True,
            use_replay=True,
            enable_dreaming=True,
            use_fast_memory=True,
        ),
    ]

    # Print formatted summary table
    header = f"{'Strategy':<22} | {'Avg Acc':>8} | {'Plasticity':>10} | {'Old Ret.':>8} | {'BWT':>8} | {'Time(s)':>7}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['strategy']:<22} | "
            f"{r['final_avg_acc'] * 100:7.1f}% | "
            f"{r['plasticity_new_tasks'] * 100:9.1f}% | "
            f"{r['old_tasks_retention'] * 100:7.1f}% | "
            f"{r['backward_transfer_bwt'] * 100:+7.1f}% | "
            f"{r['elapsed_sec']:7.2f}"
        )

    out_dir = Path("benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "results_exp001_ablation.json"
    csv_path = out_dir / "results_exp001_ablation.csv"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "strategy",
                "final_avg_acc",
                "plasticity_new_tasks",
                "old_tasks_retention",
                "backward_transfer_bwt",
                "elapsed_sec",
                "rss_gb",
            ],
        )
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    print(f"\nSaved raw results to {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
