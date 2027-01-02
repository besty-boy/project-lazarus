"""Experiment #012: External Standard LLM Continual Learning Benchmark on Apple Silicon M5 Pro (MLX).

Directly tests Hypotheses H1–H4 of `THESIS.md` on 4 published, external Hugging Face datasets
from the Standard LLM Continual Learning Benchmark (O-LoRA, EMNLP 2023; SLAO, ICLR 2026;
CoDe-LoRA, EMNLP 2026; SOAR, Oct. 2026), plus an external unseen OOD Canary (`google/boolq`):

  Tasks (standard 4-task CL benchmark, stratified & strictly disjoint train/probe/test):
    1. `dbpedia_14`           — 14-class Wikipedia ontology classification
    2. `yelp_polarity`        — Binary review sentiment classification
    3. `yahoo_answers_topics` — 10-class Q&A topic classification
    4. `ag_news`              — 4-class news topic classification
  Unseen OOD Canary (never trained on):
    5. `boolq` (`google/boolq`) — Yes/No reading comprehension (tests H2 Zero-Delta Anchor)

Supports 3 standard task orders (`--order 1|2|3`) and large held-out test sets (`--n-test 100`
per task = 400 test queries + 80 Canary queries per method) to eliminate small-sample noise.

Head-to-head comparison on the EXACT same 4-bit model, task order, seed, and data splits:
  1. `Zero-Shot Base`         — Frozen 4-bit 7B/8B with standard task instructions (strong baseline)
  2. `SeqLoRA`                — Sequential LoRA-FA across tasks 1->4 (measures forgetting `BWT` & Canary drift)
  3. `Lazarus LoRASkillBank`  — Orthonormal Stiefel LoRA-FA (`A^T A = I_r`) + FP16 Skill Bank
                                + Forward-Only Surprise Recall (no task ID!) + Zero-Delta Anchor
                                + `Pure-Recall Lock` (`0` steps when `selected_loss < 0.25`)

Usage on MacBook Pro M5 Pro (requires `datasets`: `pip install datasets`):
    .venv/bin/python3 benchmarks/run_exp012_external_standard_cl_mlx.py --order 1
    .venv/bin/python3 benchmarks/run_exp012_external_standard_cl_mlx.py --order 2 --seed 102
    .venv/bin/python3 benchmarks/run_exp012_external_standard_cl_mlx.py --order 1 --model mlx-community/Qwen3-8B-4bit
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlx.core as mx

from lazarus_cl.config import LazarusCLConfig
from lazarus_cl.mlx_backend import MLXLazarusAgent

Pair = Tuple[str, str]

TASK_ORDERS: Dict[int, Tuple[str, ...]] = {
    1: ("dbpedia_14", "yelp_polarity", "yahoo_answers_topics", "ag_news"),
    2: ("ag_news", "dbpedia_14", "yelp_polarity", "yahoo_answers_topics"),
    3: ("yahoo_answers_topics", "ag_news", "dbpedia_14", "yelp_polarity"),
}

MODULE_PRESETS: Dict[str, Tuple[str, ...]] = {
    "qv": ("q_proj", "v_proj"),
    "qvo": ("q_proj", "v_proj", "o_proj"),
    "qvod": ("q_proj", "v_proj", "o_proj", "down_proj"),
}

# Canonical external label vocabularies (official HF dataset label spaces)
TASK_METADATA: Dict[str, Dict[str, Any]] = {
    "ag_news": {
        "hf_name": "fancyzhx/ag_news",
        "train_split": "train",
        "test_split": "test",
        "labels": ["World", "Sports", "Business", "Sci/Tech"],
        "instruction": (
            "Classify the news article into exactly one category: "
            "World, Sports, Business, or Sci/Tech."
        ),
    },
    "yelp_polarity": {
        "hf_name": "fancyzhx/yelp_polarity",
        "train_split": "train",
        "test_split": "test",
        "labels": ["Negative", "Positive"],
        "instruction": (
            "Classify the review sentiment into exactly one category: Negative or Positive."
        ),
    },
    "dbpedia_14": {
        "hf_name": "fancyzhx/dbpedia_14",
        "train_split": "train",
        "test_split": "test",
        "labels": [
            "Company",
            "School",
            "Artist",
            "Athlete",
            "OfficeHolder",
            "Transport",
            "Building",
            "NaturalPlace",
            "Village",
            "Animal",
            "Plant",
            "Album",
            "Film",
            "WrittenWork",
        ],
        "instruction": (
            "Classify the entity description into exactly one category: "
            "Company, School, Artist, Athlete, OfficeHolder, Transport, Building, "
            "NaturalPlace, Village, Animal, Plant, Album, Film, or WrittenWork."
        ),
    },
    "yahoo_answers_topics": {
        "hf_name": "community-datasets/yahoo_answers_topics",
        "train_split": "train",
        "test_split": "test",
        "labels": [
            "Society",
            "Science",
            "Health",
            "Education",
            "Computers",
            "Sports",
            "Business",
            "Entertainment",
            "Family",
            "Politics",
        ],
        "instruction": (
            "Classify the question into exactly one topic: "
            "Society, Science, Health, Education, Computers, Sports, "
            "Business, Entertainment, Family, or Politics."
        ),
    },
    "boolq": {
        "hf_name": "google/boolq",
        "train_split": "train",
        "test_split": "validation",
        "labels": ["No", "Yes"],
        "instruction": "Read the passage and answer the question with exactly one word: Yes or No.",
    },
}


def _clean_text(text: str, max_chars: int = 320) -> str:
    compact = " ".join(str(text).split())
    return compact[:max_chars]


def _extract_pair(task_name: str, row: Dict[str, Any]) -> Tuple[int, Pair]:
    meta = TASK_METADATA[task_name]
    instr = meta["instruction"]
    labels: List[str] = meta["labels"]

    if task_name == "ag_news":
        lbl_idx = int(row["label"])
        body = _clean_text(row["text"])
        prompt = f"{instr}\nText: {body}\nAnswer:"
    elif task_name == "yelp_polarity":
        lbl_idx = int(row["label"])
        body = _clean_text(row["text"])
        prompt = f"{instr}\nText: {body}\nAnswer:"
    elif task_name == "dbpedia_14":
        lbl_idx = int(row["label"])
        title = _clean_text(row.get("title", ""), max_chars=80)
        content = _clean_text(row.get("content", ""), max_chars=260)
        prompt = f"{instr}\nTitle: {title}\nText: {content}\nAnswer:"
    elif task_name == "yahoo_answers_topics":
        lbl_idx = int(row["topic"])
        q_title = _clean_text(row.get("question_title", ""), max_chars=120)
        q_content = _clean_text(row.get("question_content", ""), max_chars=200)
        body = f"{q_title} {q_content}".strip()
        prompt = f"{instr}\nText: {body}\nAnswer:"
    elif task_name == "boolq":
        lbl_idx = 1 if bool(row["answer"]) else 0
        passage = _clean_text(row.get("passage", ""), max_chars=280)
        question = _clean_text(row.get("question", ""), max_chars=120)
        prompt = f"{instr}\nPassage: {passage}\nQuestion: {question}?\nAnswer:"
    else:
        raise ValueError(f"Unsupported task: {task_name}")

    # Pure semantic label completion (no trailing '\n') to avoid format-vs-semantic NLL confounding
    completion = f" {labels[lbl_idx]}"
    return lbl_idx, (prompt, completion)


def _stratified_sample(
    ds_split: Any,
    task_name: str,
    n_total: int,
    rng: random.Random,
    scan_cap: int = 8000,
) -> List[Pair]:
    """Deterministically sample class-balanced (prompt, completion) pairs across the full split."""
    n_avail = len(ds_split)
    # Sample uniformly across the ENTIRE split so class-sorted datasets (e.g. dbpedia_14) cover all classes
    if n_avail <= scan_cap:
        indices = list(range(n_avail))
        rng.shuffle(indices)
    else:
        indices = rng.sample(range(n_avail), scan_cap)

    buckets: Dict[int, List[Pair]] = defaultdict(list)
    n_classes = len(TASK_METADATA[task_name]["labels"])
    per_class_target = max(1, (n_total + n_classes - 1) // n_classes)

    for idx in indices:
        lbl_idx, pair = _extract_pair(task_name, ds_split[idx])
        if len(buckets[lbl_idx]) < per_class_target:
            buckets[lbl_idx].append(pair)
        if len(buckets) == n_classes and all(len(buckets[c]) >= per_class_target for c in range(n_classes)):
            break

    selected: List[Pair] = []
    # Round-robin across classes for exact balance
    for k in range(per_class_target):
        for c in range(n_classes):
            if k < len(buckets[c]):
                selected.append(buckets[c][k])
    rng.shuffle(selected)
    if len(selected) < n_total:
        raise RuntimeError(
            f"Stratified sampling for `{task_name}` yielded only {len(selected)}/{n_total} examples "
            f"(found {len(buckets)}/{n_classes} classes)."
        )
    return selected[:n_total]


def load_external_task_splits(
    task_names: Sequence[str],
    n_train: int,
    n_probe: int,
    n_test: int,
    seed: int,
) -> Dict[str, Dict[str, List[Pair]]]:
    """Load official Hugging Face datasets with strictly disjoint train/probe/test splits."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Le package `datasets` (Hugging Face) est requis pour Exp #012.\n"
            "Installez-le sur votre Mac avec : `.venv/bin/pip install datasets`"
        ) from exc

    splits: Dict[str, Dict[str, List[Pair]]] = {}
    for offset, name in enumerate(task_names):
        meta = TASK_METADATA[name]
        print(f"  [HF Dataset] Loading `{meta['hf_name']}` ({name})...")
        ds = load_dataset(meta["hf_name"])
        rng_tr = random.Random(seed + offset * 31)
        rng_te = random.Random(seed + 1000 + offset * 31)

        tr_and_probe = _stratified_sample(
            ds[meta["train_split"]], name, n_total=n_train + n_probe, rng=rng_tr
        )
        train_pairs = tr_and_probe[:n_train]
        probe_pairs = tr_and_probe[n_train : n_train + n_probe]
        test_pairs = _stratified_sample(ds[meta["test_split"]], name, n_total=n_test, rng=rng_te)
        splits[name] = {"train": train_pairs, "probe": probe_pairs, "test": test_pairs}
    return splits


def _match_label(pred_raw: str, expected_label: str, valid_labels: Sequence[str]) -> bool:
    """Strict, unambiguous label match on the first generated line/token."""
    stripped = pred_raw.strip()
    first_line = stripped.splitlines()[0].strip() if stripped else ""
    first_clean = first_line.rstrip(".,;:!\"'").strip().lower()
    exp_low = expected_label.strip().lower()

    if first_clean == exp_low or first_clean.startswith(exp_low):
        # Ensure we didn't match a shorter prefix of a different valid label
        for other in valid_labels:
            o_low = other.lower()
            if o_low != exp_low and first_clean.startswith(o_low) and len(o_low) > len(exp_low):
                return False
        return True
    return False


def evaluate_task(
    agent: MLXLazarusAgent,
    pairs: Sequence[Pair],
    task_name: str,
) -> Dict[str, Any]:
    """Evaluate generative accuracy and conditional label NLL on held-out external examples."""
    valid_labels: List[str] = TASK_METADATA[task_name]["labels"]
    nlls: List[float] = []
    hits = 0
    samples: List[Dict[str, str]] = []

    for i, (prompt, expected_comp) in enumerate(pairs):
        nlls.append(agent.compute_completion_surprise(prompt, expected_comp))
        raw_gen = agent._raw_generate(prompt, max_tokens=8, use_chat_template=False)
        exp_lbl = expected_comp.strip()
        ok = _match_label(raw_gen, exp_lbl, valid_labels)
        hits += int(ok)
        if i < 5:
            first_line = raw_gen.strip().splitlines()[0].strip() if raw_gen.strip() else ""
            samples.append({"expected": exp_lbl, "predicted": first_line, "correct": str(ok)})

    n = max(len(pairs), 1)
    return {
        "accuracy": round(hits / n, 4),
        "mean_nll": round(sum(nlls) / n, 4),
        "n_eval": len(pairs),
        "samples": samples,
    }


def compute_cl_metrics(acc_matrix: List[List[float]]) -> Dict[str, float]:
    """Compute standard Continual Learning metrics: Average Accuracy (AA), BWT, Forgetting."""
    t_count = len(acc_matrix)
    final_row = acc_matrix[-1]
    aa = sum(final_row) / max(t_count, 1)
    if t_count <= 1:
        return {"average_accuracy": round(aa, 4), "bwt": 0.0, "forgetting": 0.0}

    bwt_vals = [acc_matrix[-1][j] - acc_matrix[j][j] for j in range(t_count - 1)]
    forgetting_vals = [
        max(acc_matrix[i][j] for i in range(j, t_count - 1)) - acc_matrix[-1][j]
        for j in range(t_count - 1)
    ]
    return {
        "average_accuracy": round(aa, 4),
        "bwt": round(sum(bwt_vals) / len(bwt_vals), 4),
        "forgetting": round(sum(forgetting_vals) / len(forgetting_vals), 4),
    }


def run_benchmark(
    model_id: str,
    order_id: int,
    seed: int,
    n_train: int,
    n_probe: int,
    n_test: int,
    n_canary: int,
    epochs: int,
    lr: float,
    target_layers: int,
    target_modules: Tuple[str, ...],
    rank: int,
    basis: str,
    output_path: Path,
) -> Dict[str, Any]:
    task_order = TASK_ORDERS[order_id]
    slug = model_id.split("/")[-1].lower().replace(".", "_").replace("-", "_")
    storage_dir = Path(f"models/exp012_order{order_id}_{basis}_{slug}")
    if storage_dir.exists():
        shutil.rmtree(storage_dir)

    print(f"\n=== [Exp #012 External Few-Shot Standard CL] {model_id} | Order {order_id}: {task_order} ===")
    print(
        f"    Regime: Few-Shot Online CL (train={n_train}, probe={n_probe}, test={n_test}/task = {n_test*4}) + "
        f"Unseen Canary `boolq`={n_canary} | seed={seed}"
    )
    print(
        f"    LoRA-FA (basis={basis}): layers={target_layers}, modules={target_modules}, "
        f"rank={rank}, epochs={epochs}, lr={lr}, max_ram=16.0 Go"
    )

    # Load all external HF splits once so all 3 methods see the EXACT same examples
    all_splits = load_external_task_splits(
        list(task_order) + ["boolq"],
        n_train=n_train,
        n_probe=n_probe,
        n_test=n_test,
        seed=seed,
    )
    canary_probe = all_splits["boolq"]["probe"]
    canary_test = all_splits["boolq"]["test"][:n_canary]

    mx.reset_peak_memory()
    cfg = LazarusCLConfig()
    cfg.memory_budget.max_ram_gb = 16.0
    cfg.seed = seed
    cfg.olora.rank = rank
    cfg.olora.alpha = float(rank * 2)

    t0 = time.perf_counter()
    agent = MLXLazarusAgent(
        model_id=model_id,
        config=cfg,
        storage_dir=storage_dir,
        target_layers=target_layers,
        target_modules=target_modules,
    )
    if basis == "stiefel":
        # Deterministic Stiefel orthonormal shared A basis (A^T A = I_r, SOAR-inspired)
        agent.init_orthonormal_lora_a(seed=seed)
    else:
        mx.random.seed(seed)
        agent.reset_active_lora(keep_a_basis=False)
    agent.lora_skill_bank.max_loss_to_crystallize = 2.50
    agent.lora_skill_bank.min_obs_to_crystallize = 4
    agent.lora_skill_bank.min_zero_anchor_gain = 0.35
    agent.lora_skill_bank.boltzmann_beta = 1.8

    load_s = round(time.perf_counter() - t0, 2)
    mem_load = agent.memory_guard.check(phase="exp012_load")
    print(
        f"\n[Phase 0] Model loaded in {load_s}s ({len(agent.olora_layers)} {basis.capitalize()} LoRA-FA adapters) | "
        f"RAM active={mem_load['active_gb']} Go, peak={mem_load['peak_gb']} Go"
    )

    # ------------------------------------------------------------------
    # Baseline 1: Zero-Shot Base Model (B = 0)
    # ------------------------------------------------------------------
    print("\n[Baseline 1] Zero-Shot Base Model (frozen 4-bit)...")
    agent.reset_active_lora(keep_a_basis=True)
    zero_shot_results: Dict[str, Any] = {}
    for t_name in task_order:
        ev = evaluate_task(agent, all_splits[t_name]["test"], t_name)
        zero_shot_results[t_name] = ev
        print(f"  Zero-Shot [{t_name:20s}]: Acc={ev['accuracy']*100:5.1f}% | NLL={ev['mean_nll']}")
    zs_canary = evaluate_task(agent, canary_test, "boolq")
    zs_aa = round(sum(zero_shot_results[t]["accuracy"] for t in task_order) / len(task_order), 4)
    print(
        f"  Zero-Shot SUMMARY: AA={zs_aa*100:.1f}% | Unseen Canary `boolq` Acc={zs_canary['accuracy']*100:.1f}% (NLL={zs_canary['mean_nll']})"
    )

    # ------------------------------------------------------------------
    # Baseline 2: SeqLoRA (Sequential LoRA-FA without SkillBank)
    # ------------------------------------------------------------------
    print("\n[Baseline 2] SeqLoRA (Sequential LoRA-FA without SkillBank — measures real forgetting)...")
    agent.reset_active_lora(keep_a_basis=True)
    seq_acc_matrix: List[List[float]] = []
    seq_train_logs: List[Dict[str, Any]] = []
    seq_eval_history: List[Dict[str, Any]] = []

    for i, t_name in enumerate(task_order):
        ttt = agent.fast_ttt_adapt(
            all_splits[t_name]["train"],
            steps=epochs,
            lr=lr,
            freeze_lora_a=True,
            accumulate_batch=True,
            cosine_decay=True,
            early_stop_loss=0.05,
        )
        seq_train_logs.append({"task": t_name, "ttt": ttt})
        row_acc: List[float] = []
        row_detail: Dict[str, Any] = {}
        for j in range(i + 1):
            prev_t = task_order[j]
            ev = evaluate_task(agent, all_splits[prev_t]["test"], prev_t)
            row_acc.append(ev["accuracy"])
            row_detail[prev_t] = ev
        # Pad future tasks with 0.0 for square matrix shape
        seq_acc_matrix.append(row_acc + [0.0] * (len(task_order) - len(row_acc)))
        seq_eval_history.append({"after_task": t_name, "evals": row_detail})
        print(
            f"  After T{i+1} ({t_name:20s}) [{ttt['elapsed_s']}s]: "
            + " | ".join(f"{task_order[j]}={row_acc[j]*100:.1f}%" for j in range(i + 1))
        )

    seq_metrics = compute_cl_metrics(seq_acc_matrix)
    seq_canary = evaluate_task(agent, canary_test, "boolq")
    print(
        f"  SeqLoRA SUMMARY: AA={seq_metrics['average_accuracy']*100:.1f}% | "
        f"BWT={seq_metrics['bwt']*100:+.1f} pts | Forgetting={seq_metrics['forgetting']*100:.1f} pts | "
        f"Canary `boolq` Acc={seq_canary['accuracy']*100:.1f}% (NLL={seq_canary['mean_nll']})"
    )

    # ------------------------------------------------------------------
    # Method 3: Lazarus LoRASkillBank (Stiefel LoRA-FA + 1-Shot Recall + Zero-Anchor + Pure-Recall Lock)
    # ------------------------------------------------------------------
    print("\n[Method 3] Lazarus LoRASkillBank (Orthonormal LoRA-FA + Surprise Recall + Zero-Anchor + Pure-Recall Lock)...")
    agent.lora_skill_bank.clear()
    skill_train_logs: List[Dict[str, Any]] = []
    diag_after_train: List[float] = []

    for i, t_name in enumerate(task_order):
        agent.reset_active_lora(keep_a_basis=True)
        ttt = agent.fast_ttt_adapt(
            all_splits[t_name]["train"],
            steps=epochs,
            lr=lr,
            freeze_lora_a=True,
            accumulate_batch=True,
            cosine_decay=True,
            early_stop_loss=0.05,
        )
        ev_diag = evaluate_task(agent, all_splits[t_name]["test"], t_name)
        diag_after_train.append(ev_diag["accuracy"])
        sid = agent.crystallize_lora_skill(
            name=t_name,
            trailing_loss=ev_diag["mean_nll"],
            n_obs=len(all_splits[t_name]["train"]),
            tags=[f"order_{order_id}", f"task_{i+1}", f"{basis}_lora_fa"],
            only_b=True,
            prototype_prompts=all_splits[t_name]["train"],
        )
        sk_mb = (
            round(agent.lora_skill_bank.skills[-1].memory_bytes / (1024.0 * 1024.0), 4)
            if agent.lora_skill_bank.skills
            else 0.0
        )
        skill_train_logs.append(
            {
                "task": t_name,
                "ttt": ttt,
                "immediate_eval": ev_diag,
                "skill_id": sid,
                "skill_fp16_mb": sk_mb,
            }
        )
        print(
            f"  Trained & Archived T{i+1} ({t_name:20s}) [{ttt['elapsed_s']}s]: "
            f"Acc={ev_diag['accuracy']*100:5.1f}% | NLL={ev_diag['mean_nll']} | Skill #{sid} ({sk_mb} MB FP16)"
        )

    # Final blind evaluation (NO task IDs given!): pure Step-0 Factorized Bayesian Dual-Gate Recall (0 grad steps!)
    print("\n  [Blind Final Evaluation — Zero Task IDs, Pure Step-0 Factorized Bayesian Recall (0 grad steps)]")
    sb_final_evals: Dict[str, Any] = {}
    nll_only_routing_ablation: Dict[str, Any] = {}
    routing_hits = 0
    nll_only_routing_hits = 0
    final_row_sb: List[float] = []

    for expected_sid, t_name in enumerate(task_order):
        # Side-by-side ablation: NLL-Only routing (no domain prototype) on the EXACT same skills & probes
        agent.reset_active_lora(keep_a_basis=True)
        ret_nll = agent.recall_lora_skill(
            all_splits[t_name]["probe"],
            apply_if_adopted=False,
            shift_detected=True,
            only_b=True,
            reset_on_zero_anchor=True,
            base_steps=4,
            use_domain_prototype=False,
        )
        nll_ok = bool(ret_nll.adopted and ret_nll.best_skill_id == expected_sid)
        nll_only_routing_hits += int(nll_ok)
        nll_only_routing_ablation[t_name] = {
            "expected_skill_id": expected_sid,
            "routed_correctly": nll_ok,
            "adopted": ret_nll.adopted,
            "mode": ret_nll.mode,
            "best_skill_id": ret_nll.best_skill_id,
            "zero_loss": ret_nll.zero_loss,
            "selected_loss": ret_nll.selected_loss,
            "probe_latency_ms": ret_nll.probe_latency_ms,
        }

        # Unified Factorized Bayesian Dual-Gate (vMF domain manifold + completion NLL)
        agent.reset_active_lora(keep_a_basis=True)
        ret = agent.recall_lora_skill(
            all_splits[t_name]["probe"],
            apply_if_adopted=True,
            shift_detected=True,
            only_b=True,
            reset_on_zero_anchor=True,
            base_steps=4,
            use_domain_prototype=True,
        )
        # Pure Step-0 Blind Recall: 0 gradient steps on the 4 probes (fair comparison vs SeqLoRA, no 4-shot overfit)
        ev_final = evaluate_task(agent, all_splits[t_name]["test"], t_name)
        routed_ok = bool(ret.adopted and ret.best_skill_id == expected_sid)
        routing_hits += int(routed_ok)
        final_row_sb.append(ev_final["accuracy"])

        sb_final_evals[t_name] = {
            "expected_skill_id": expected_sid,
            "routed_correctly": routed_ok,
            "retrieval": {
                "adopted": ret.adopted,
                "mode": ret.mode,
                "best_skill_id": ret.best_skill_id,
                "zero_loss": ret.zero_loss,
                "selected_loss": ret.selected_loss,
                "weights": ret.weights,
                "probe_latency_ms": ret.probe_latency_ms,
                "recommended_steps": ret.recommended_steps,
                "recommended_lr_scale": ret.recommended_lr_scale,
                "domain_z_score": ret.domain_z_score,
                "domain_cosine": ret.domain_cosine,
                "ood_rejected_by_domain": ret.ood_rejected_by_domain,
            },
            "post_recall_steps_executed": 0,
            "eval": ev_final,
        }
        print(
            f"  Recall [{t_name:20s}]: routed={routed_ok} (id={ret.best_skill_id}, mode={ret.mode}, "
            f"z={ret.domain_z_score}, cos={ret.domain_cosine}, {ret.probe_latency_ms}ms, "
            f"zero={ret.zero_loss} -> sel={ret.selected_loss}) [nll_only={nll_ok}] | "
            f"Acc={ev_final['accuracy']*100:5.1f}% | NLL={ev_final['mean_nll']}"
        )

    # Unseen External OOD Canary (`boolq`): verify Zero-Delta Anchor rejects all 4 skills!
    agent.reset_active_lora(keep_a_basis=True)
    ret_canary_nll = agent.recall_lora_skill(
        canary_probe,
        apply_if_adopted=False,
        shift_detected=True,
        only_b=True,
        reset_on_zero_anchor=True,
        base_steps=4,
        use_domain_prototype=False,
    )
    agent.reset_active_lora(keep_a_basis=True)
    ret_canary = agent.recall_lora_skill(
        canary_probe,
        apply_if_adopted=True,
        shift_detected=True,
        only_b=True,
        reset_on_zero_anchor=True,
        base_steps=4,
        use_domain_prototype=True,
    )
    sb_canary = evaluate_task(agent, canary_test, "boolq")
    print(
        f"  Canary [`boolq` unseen     ]: adopted={ret_canary.adopted} (mode={ret_canary.mode}, "
        f"ood_domain={ret_canary.ood_rejected_by_domain}, z={ret_canary.domain_z_score}, cos={ret_canary.domain_cosine}, "
        f"zero={ret_canary.zero_loss} vs best={ret_canary.best_skill_loss}, {ret_canary.probe_latency_ms}ms) "
        f"[nll_only_adopted={ret_canary_nll.adopted}] | "
        f"Acc={sb_canary['accuracy']*100:5.1f}% (NLL={sb_canary['mean_nll']})"
    )

    # Cartridge geometry diagnostics (pairwise cosine & L2 norms of archived B_m skills)
    import numpy as np

    sk_list = agent.lora_skill_bank.skills
    pairwise_cos: Dict[str, float] = {}
    skill_norms: Dict[str, float] = {}
    for idx_a, sa in enumerate(sk_list):
        skill_norms[sa.name] = round(
            float(np.sqrt(sum(float(np.sum(v * v)) for v in sa.weights.values()))), 4
        )
        for idx_b in range(idx_a + 1, len(sk_list)):
            sb = sk_list[idx_b]
            pairwise_cos[f"{sa.name}__vs__{sb.name}"] = round(float(np.dot(sa.unit_vec, sb.unit_vec)), 4)

    # Build SkillBank CL metrics (diagonal = immediate_eval, final row = blind recall eval)
    sb_bwt_vals = [final_row_sb[j] - diag_after_train[j] for j in range(len(task_order) - 1)]
    sb_aa = round(sum(final_row_sb) / len(final_row_sb), 4)
    sb_bwt = round(sum(sb_bwt_vals) / max(len(sb_bwt_vals), 1), 4)
    routing_acc = round(routing_hits / len(task_order), 4)
    nll_only_routing_acc = round(nll_only_routing_hits / len(task_order), 4)
    mem_end = agent.memory_guard.check(phase="exp012_end")

    print("\n=== SUMMARY TABLE (Exp #012 External Standard CL) ===")
    print(f"  Zero-Shot Base  : AA={zs_aa*100:5.1f}% | Canary boolq={zs_canary['accuracy']*100:5.1f}% (NLL={zs_canary['mean_nll']})")
    print(
        f"  SeqLoRA         : AA={seq_metrics['average_accuracy']*100:5.1f}% | "
        f"BWT={seq_metrics['bwt']*100:+5.1f} pts | Canary boolq={seq_canary['accuracy']*100:5.1f}% (NLL={seq_canary['mean_nll']})"
    )
    print(
        f"  LoRASkillBank   : AA={sb_aa*100:5.1f}% | BWT={sb_bwt*100:+5.1f} pts | "
        f"Routing={routing_acc*100:5.1f}% (NLL-only={nll_only_routing_acc*100:5.1f}%) | "
        f"Bank={agent.lora_skill_bank.total_memory_mb()} MB FP16 | "
        f"Canary boolq={sb_canary['accuracy']*100:5.1f}% (NLL={sb_canary['mean_nll']}) | "
        f"Peak RAM={mem_end['peak_gb']} Go (<=16 Go)"
    )

    report = {
        "experiment": "Exp #012 — External Standard LLM Continual Learning Benchmark (M5 Pro MLX)",
        "hardware": "Apple MacBook Pro M5 Pro (24 Go RAM unifiée, plafond <= 16 Go)",
        "backend": "Apple MLX",
        "model_id": model_id,
        "order_id": order_id,
        "task_order": list(task_order),
        "canary_task": "google/boolq",
        "config": {
            "seed": seed,
            "n_train": n_train,
            "n_probe": n_probe,
            "n_test": n_test,
            "n_canary": n_canary,
            "epochs": epochs,
            "lr": lr,
            "target_layers": target_layers,
            "target_modules": list(target_modules),
            "n_adapters": len(agent.olora_layers),
            "rank": rank,
            "alpha": cfg.olora.alpha,
            "basis": basis,
            "stiefel_orthonormal_a": basis == "stiefel",
            "boltzmann_beta": agent.lora_skill_bank.boltzmann_beta,
            "min_zero_anchor_gain": agent.lora_skill_bank.min_zero_anchor_gain,
            "max_ram_gb": cfg.memory_budget.max_ram_gb,
        },
        "load_time_s": load_s,
        "memory_after_load": mem_load,
        "memory_end": mem_end,
        "zero_shot": {
            "average_accuracy": zs_aa,
            "per_task": zero_shot_results,
            "canary_boolq": zs_canary,
        },
        "seq_lora": {
            "metrics": seq_metrics,
            "acc_matrix": seq_acc_matrix,
            "train_logs": seq_train_logs,
            "eval_history": seq_eval_history,
            "canary_boolq": seq_canary,
        },
        "lora_skill_bank": {
            "average_accuracy": sb_aa,
            "bwt": sb_bwt,
            "routing_accuracy": routing_acc,
            "nll_only_routing_accuracy": nll_only_routing_acc,
            "bank_fp16_mb": agent.lora_skill_bank.total_memory_mb(),
            "n_skills": len(agent.lora_skill_bank),
            "train_logs": skill_train_logs,
            "blind_final_evals": sb_final_evals,
            "nll_only_routing_ablation": nll_only_routing_ablation,
            "cartridge_geometry": {
                "l2_norms": skill_norms,
                "pairwise_cosine": pairwise_cos,
            },
            "canary_retrieval": {
                "adopted": ret_canary.adopted,
                "mode": ret_canary.mode,
                "ood_rejected_by_domain": ret_canary.ood_rejected_by_domain,
                "domain_z_score": ret_canary.domain_z_score,
                "domain_cosine": ret_canary.domain_cosine,
                "zero_loss": ret_canary.zero_loss,
                "best_skill_loss": ret_canary.best_skill_loss,
                "probe_latency_ms": ret_canary.probe_latency_ms,
                "nll_only_adopted": ret_canary_nll.adopted,
            },
            "canary_boolq": sb_canary,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRésultats sauvegardés dans {output_path}")

    del agent
    gc.collect()
    mx.clear_cache()
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exp #012: External Standard CL Benchmark on Apple Silicon M5 Pro (MLX)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mlx-community/Qwen2.5-7B-Instruct-4bit",
        help="MLX 4-bit model repo (default: mlx-community/Qwen2.5-7B-Instruct-4bit)",
    )
    parser.add_argument(
        "--order",
        type=int,
        choices=(1, 2, 3),
        default=1,
        help="Standard CL task order (1, 2, or 3; default: 1 = dbpedia->yelp->yahoo->ag_news)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--n-train", type=int, default=48, help="Stratified train examples per task (default: 48)")
    parser.add_argument("--n-probe", type=int, default=4, help="Blind probe examples per task (default: 4)")
    parser.add_argument("--n-test", type=int, default=100, help="Held-out test examples per task (default: 100)")
    parser.add_argument("--n-canary", type=int, default=80, help="Unseen boolq Canary test examples (default: 80)")
    parser.add_argument("--epochs", type=int, default=8, help="Full-batch LoRA-FA epochs per task (default: 8)")
    parser.add_argument("--lr", type=float, default=3e-4, help="LoRA-FA learning rate on B (default: 3e-4)")
    parser.add_argument("--target-layers", type=int, default=8, help="Top transformer layers wrapped (default: 8)")
    parser.add_argument(
        "--modules",
        type=str,
        choices=tuple(MODULE_PRESETS.keys()),
        default="qvod",
        help="Target modules preset: qv | qvo | qvod (default: qvod)",
    )
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank (default: 16)")
    parser.add_argument(
        "--basis",
        type=str,
        choices=("stiefel", "kaiming"),
        default="stiefel",
        help="Frozen LoRA-FA A basis for H4 ablation: stiefel (orthonormal) | kaiming (default: stiefel)",
    )
    parser.add_argument("--output", type=str, default="", help="Optional custom output JSON path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output:
        out_path = Path(args.output)
    else:
        slug = args.model.split("/")[-1].lower().replace(".", "_").replace("-", "_")
        suffix = "" if args.basis == "stiefel" else f"_{args.basis}"
        out_path = Path(f"benchmarks/results_exp012_v3_order{args.order}{suffix}_{slug}.json")

    run_benchmark(
        model_id=args.model,
        order_id=args.order,
        seed=args.seed,
        n_train=args.n_train,
        n_probe=args.n_probe,
        n_test=args.n_test,
        n_canary=args.n_canary,
        epochs=args.epochs,
        lr=args.lr,
        target_layers=args.target_layers,
        target_modules=MODULE_PRESETS[args.modules],
        rank=args.rank,
        basis=args.basis,
        output_path=out_path,
    )


if __name__ == "__main__":
    main()
