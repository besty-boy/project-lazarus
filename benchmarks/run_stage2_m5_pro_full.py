"""Experiment #004 (Stage 2 Completion): M5 Pro Apple MLX 7B vs 8B Full Pareto & Multi-Cycle Retention.

Evaluates `mlx-community/Qwen2.5-7B-Instruct-4bit` and `mlx-community/Qwen3-8B-4bit`
natively on Apple Silicon M5 Pro (24 Go unified RAM, strict <= 16 Go ceiling):
  1. Inference Pareto telemetry via `mlx_lm.stream_generate`: TTFT (ms), Prefill TPS, Decode TPS.
  2. Multi-Cycle Continual Retention:
     - Cycle 1 (Factual SEAL `/teach` + Sleep 1): measures surprise drop on 3 novel facts.
     - Cycle 2 (Autonomous Python `/solve` on 4 problems with exact failing-test feedback + Sleep 2):
       measures coding solve rate (with improved sandbox feedback), Cycle 2 consolidation,
       AND retroactive retention of Cycle 1 facts after Cycle 2 Sleep!
  3. Memory profiling: active & peak Metal unified RAM across load, wake, and both sleep cycles.

Saves raw JSON results to `benchmarks/results_exp004_stage2_m5_pro.json`.
"""

from __future__ import annotations

import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
import mlx_lm

from lazarus_cl.autonomous_coder import CodingProblem
from lazarus_cl.config import LazarusCLConfig
from lazarus_cl.mlx_backend import MLXLazarusAgent

MODELS = [
    "mlx-community/Qwen2.5-7B-Instruct-4bit",
    "mlx-community/Qwen3-8B-4bit",
]

CYCLE1_FACTS = [
    "Project Lazarus uses a strict 16 GB RAM ceiling on MacBook Pro M5 Pro with 307 GB/s bandwidth.",
    "O-LoRA isolates sequential tasks in orthogonal low-rank subspaces to prevent catastrophic forgetting.",
    "SDFT distills from an EMA teacher sharing frozen 4-bit base weights with near-zero extra RAM.",
]

CYCLE2_PROBLEMS = [
    CodingProblem(
        problem_id="rle_encode",
        title="Run-Length Encoding",
        description="Compresse une chaîne par plages : ex. 'aaabbc' -> 'a3b2c1', '' -> ''.",
        function_name="rle_encode",
        tests=[
            "assert rle_encode('aaabbc') == 'a3b2c1'",
            "assert rle_encode('') == ''",
            "assert rle_encode('abcd') == 'a1b1c1d1'",
            "assert rle_encode('zzzzz') == 'z5'",
        ],
    ),
    CodingProblem(
        problem_id="merge_intervals",
        title="Fusion d'intervalles",
        description="Fusionne les intervalles qui se chevauchent (liste de paires [debut, fin]) et renvoie la liste triée.",
        function_name="merge_intervals",
        tests=[
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]",
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]",
            "assert merge_intervals([]) == []",
            "assert merge_intervals([[5,7],[1,3],[2,6]]) == [[1,7]]",
        ],
    ),
    CodingProblem(
        problem_id="eval_rpn",
        title="Calculatrice Polonaise Inverse (RPN)",
        description="Évalue une liste de tokens en notation polonaise inverse (+, -, *, // vers zéro) et renvoie l'entier.",
        function_name="eval_rpn",
        tests=[
            "assert eval_rpn(['2','1','+','3','*']) == 9",
            "assert eval_rpn(['4','13','5','/','+']) == 6",
            "assert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22",
        ],
    ),
    CodingProblem(
        problem_id="longest_unique_substr",
        title="Plus longue sous-chaîne sans répétition",
        description="Renvoie la longueur de la plus longue sous-chaîne sans caractère répété.",
        function_name="longest_unique_substr",
        tests=[
            "assert longest_unique_substr('abcabcbb') == 3",
            "assert longest_unique_substr('bbbbb') == 1",
            "assert longest_unique_substr('pwwkew') == 3",
            "assert longest_unique_substr('') == 0",
        ],
    ),
]


def measure_inference_pareto(agent: MLXLazarusAgent) -> Dict[str, Any]:
    """Measure TTFT (ms), prefill tok/s, and decode tok/s via mlx_lm.stream_generate."""
    prompt = (
        "Explain in 4 concise bullet points how orthogonal LoRA and episodic replay "
        "prevent catastrophic forgetting in continual learning for small language models."
    )
    t_start = time.perf_counter()
    ttft_ms = None
    last_resp = None
    n_chunks = 0
    for resp in mlx_lm.stream_generate(agent.model, agent.tokenizer, prompt=prompt, max_tokens=128):
        if ttft_ms is None:
            ttft_ms = (time.perf_counter() - t_start) * 1000.0
        last_resp = resp
        n_chunks += 1
    total_s = time.perf_counter() - t_start
    return {
        "ttft_ms": round(ttft_ms or 0.0, 2),
        "prompt_tokens": int(getattr(last_resp, "prompt_tokens", 0) or 0),
        "prompt_tps": round(float(getattr(last_resp, "prompt_tps", 0.0) or 0.0), 2),
        "generation_tokens": int(getattr(last_resp, "generation_tokens", n_chunks) or n_chunks),
        "generation_tps": round(float(getattr(last_resp, "generation_tps", 0.0) or 0.0), 2),
        "total_time_s": round(total_s, 2),
    }


def benchmark_model(model_id: str) -> Dict[str, Any]:
    slug = model_id.split("/")[-1].lower().replace(".", "_")
    storage_dir = Path(f"models/stage2_bench_{slug}")
    if storage_dir.exists():
        shutil.rmtree(storage_dir)

    mx.reset_peak_memory()
    cfg = LazarusCLConfig()
    cfg.memory_budget.max_ram_gb = 16.0
    cfg.sleep.steps = 25
    cfg.sleep.lr = 2e-4

    print(f"\n==================== {model_id} ====================")
    t0 = time.perf_counter()
    agent = MLXLazarusAgent(model_id=model_id, config=cfg, storage_dir=storage_dir, target_layers=8)
    load_s = round(time.perf_counter() - t0, 2)
    mem_load = agent.memory_guard.check(phase="after_load")
    print(f"[Load] {load_s}s | RAM active={mem_load['active_gb']} Go | pic={mem_load['peak_gb']} Go")

    # 1. Inference Pareto telemetry
    pareto = measure_inference_pareto(agent)
    print(
        f"[Pareto] TTFT={pareto['ttft_ms']} ms | Prefill={pareto['prompt_tps']} tok/s "
        f"| Decode={pareto['generation_tps']} tok/s"
    )

    # Seed consolidated anchors
    for q, a in [
        ("What is the capital of France?", "Paris."),
        ("What is 12 * 12?", "144."),
    ]:
        ep = agent.episodic.add(prompt=q, response=a, raw_fact=f"{q} {a}", task_id="anchor", surprise=1.0)
        ep.consolidated = True

    # 2. Cycle 1: Teach 3 novel facts -> measure surprise before & after Sleep 1
    c1_surprise_before = [agent.compute_surprise(f) for f in CYCLE1_FACTS]
    c1_mean_before = round(sum(c1_surprise_before) / len(c1_surprise_before), 4)
    for fact in CYCLE1_FACTS:
        agent.teach(fact, task_id="cycle1_facts")

    t_s1 = time.perf_counter()
    sleep1 = agent.sleep(steps=25)
    sleep1_s = round(time.perf_counter() - t_s1, 2)

    c1_surprise_after_s1 = [agent.compute_surprise(f) for f in CYCLE1_FACTS]
    c1_mean_after_s1 = round(sum(c1_surprise_after_s1) / len(c1_surprise_after_s1), 4)
    print(
        f"[Cycle 1 Sleep] {sleep1_s}s | accepted={sleep1.accepted} | "
        f"Cycle1 surprise: {c1_mean_before} -> {c1_mean_after_s1} | "
        f"Canary: {sleep1.canary_before} -> {sleep1.canary_after} | peak={sleep1.peak_ram_gb} Go"
    )

    # 3. Cycle 2: Autonomous Python Coding (4 problems) -> Sleep 2 -> Retroactive Cycle 1 Retention
    t_solve = time.perf_counter()
    solve_results: List[Dict[str, Any]] = []
    for prob in CYCLE2_PROBLEMS:
        res = agent.solve_python_problem(prob)
        solve_results.append(
            {
                "problem_id": res["problem_id"],
                "solved": res["solved"],
                "attempts": res["attempts"],
                "system_used": res["system_used"],
                "elapsed_ms": res["elapsed_ms"],
                "attempt_errors": res["attempt_errors"],
            }
        )
        print(
            f"   [Solve {res['problem_id']}] solved={res['solved']} | attempts={res['attempts']} | ms={res['elapsed_ms']}"
        )
    solve_s = round(time.perf_counter() - t_solve, 2)

    t_s2 = time.perf_counter()
    sleep2 = agent.sleep(steps=25)
    sleep2_s = round(time.perf_counter() - t_s2, 2)

    # Retroactive retention of Cycle 1 facts AFTER Cycle 2 Sleep!
    c1_surprise_after_s2 = [agent.compute_surprise(f) for f in CYCLE1_FACTS]
    c1_mean_after_s2 = round(sum(c1_surprise_after_s2) / len(c1_surprise_after_s2), 4)
    print(
        f"[Cycle 2 Sleep] {sleep2_s}s | accepted={sleep2.accepted} | "
        f"Cycle1 retroactive surprise: {c1_mean_after_s1} -> {c1_mean_after_s2} | "
        f"Canary: {sleep2.canary_before} -> {sleep2.canary_after} | peak={sleep2.peak_ram_gb} Go"
    )

    result = {
        "model_id": model_id,
        "load_time_s": load_s,
        "memory_after_load": mem_load,
        "inference_pareto": pareto,
        "cycle1_facts": {
            "surprise_before_sleep1": c1_mean_before,
            "surprise_after_sleep1": c1_mean_after_s1,
            "surprise_after_sleep2_retroactive": c1_mean_after_s2,
            "sleep1_time_s": sleep1_s,
            "sleep1_summary": sleep1.__dict__,
        },
        "cycle2_coding": {
            "solve_total_time_s": solve_s,
            "solved_count": sum(1 for r in solve_results if r["solved"]),
            "total_problems": len(solve_results),
            "solve_results": solve_results,
            "sleep2_time_s": sleep2_s,
            "sleep2_summary": sleep2.__dict__,
        },
    }

    # Release Metal unified memory before loading next model
    del agent
    gc.collect()
    mx.clear_cache()
    return result


def main() -> None:
    all_results = {
        "hardware": "Apple MacBook Pro M5 Pro (24 Go RAM unifiée, plafond 16 Go)",
        "backend": "Apple MLX",
        "models": [],
    }
    for model_id in MODELS:
        all_results["models"].append(benchmark_model(model_id))

    out_path = Path("benchmarks/results_exp004_stage2_m5_pro.json")
    out_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full Stage 2 results to {out_path}")


if __name__ == "__main__":
    main()
