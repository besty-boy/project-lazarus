"""Experiment #004: Native Apple Silicon M5 Pro (MLX) 7B Continual & Autonomous Loop Benchmark.

Mirrors the Google Colab 7B notebook (`notebooks/colab_lazarus_autonomous_7b.ipynb`)
natively on MacBook Pro M5 Pro (24 Go RAM, strict <= 16 Go ceiling) via Apple MLX:
  1. Loads `mlx-community/Qwen2.5-7B-Instruct-4bit` (~4.5 Go) + O-LoRA injection.
  2. Benchmarks Wake inference (surprise + SEAL `/teach` self-editing).
  3. Runs AutonomousCodeLearner (`/solve`) on the same 4 Python problems as Colab.
  4. Runs 30-step Sleep consolidation (`O-LoRA` + `SDFT EMA` + `Replay` + `Stability Canary`).
  5. Records wall-clock times, active/peak Metal RAM (Go), and Canary retention.

Saves raw JSON results to `benchmarks/results_exp004_m5_pro_mlx_7b.json`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from lazarus_cl.autonomous_coder import CodingProblem
from lazarus_cl.config import LazarusCLConfig
from lazarus_cl.mlx_backend import MLXLazarusAgent


PROBLEMS = [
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


def main() -> None:
    model_id = "mlx-community/Qwen2.5-7B-Instruct-4bit"
    storage_dir = Path("models/lazarus_cl_state_m5_exp004")

    cfg = LazarusCLConfig()
    cfg.memory_budget.max_ram_gb = 16.0
    cfg.sleep.steps = 30
    cfg.sleep.lr = 2e-4

    print(f"[1/4] Chargement {model_id} sur Apple M5 Pro (plafond 16 Go)...")
    t0 = time.perf_counter()
    agent = MLXLazarusAgent(model_id=model_id, config=cfg, storage_dir=storage_dir, target_layers=8)
    load_s = round(time.perf_counter() - t0, 2)
    mem_load = agent.memory_guard.check(phase="after_load")
    print(f"      Chargé en {load_s}s | RAM active={mem_load['active_gb']} Go | pic={mem_load['peak_gb']} Go")

    # Seed 2 consolidated anchor facts for replay
    for q, a in [
        ("What is the capital of France?", "Paris."),
        ("What is 12 * 12?", "144."),
    ]:
        ep = agent.episodic.add(prompt=q, response=a, raw_fact=f"{q} {a}", task_id="anchor", surprise=1.0)
        ep.consolidated = True

    print("\n[2/4] Phase d'Éveil — Auto-édition SEAL (/teach)...")
    t_teach = time.perf_counter()
    teach_res = agent.teach(
        "Project Lazarus runs locally on a MacBook Pro M5 Pro with 307 GB/s memory bandwidth and a strict 16 GB RAM ceiling.",
        task_id="hardware_fact",
    )
    teach_s = round(time.perf_counter() - t_teach, 2)
    print(f"      Teach en {teach_s}s -> {json.dumps(teach_res, ensure_ascii=False)}")

    print("\n[3/4] Boucle Autonome Python (/solve sur 4 problèmes)...")
    t_solve = time.perf_counter()
    solve_results = []
    for prob in PROBLEMS:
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
            f"      [{res['problem_id']}] solved={res['solved']} | attempts={res['attempts']} "
            f"| sys={res['system_used']} | ms={res['elapsed_ms']}"
        )
    solve_s = round(time.perf_counter() - t_solve, 2)
    mem_wake = agent.memory_guard.check(phase="after_wake_solve")

    print("\n[4/4] Phase de Sommeil NREM sur M5 Pro (30 pas O-LoRA + SDFT EMA + Replay + Canary)...")
    t_sleep = time.perf_counter()
    sleep_summary = agent.sleep(steps=30)
    sleep_s = round(time.perf_counter() - t_sleep, 2)
    print(f"      Sommeil terminé en {sleep_s}s -> {json.dumps(sleep_summary.__dict__, ensure_ascii=False)}")

    report = {
        "hardware": "Apple MacBook Pro M5 Pro (24 Go RAM unifiée, plafond 16 Go)",
        "backend": "Apple MLX",
        "model_id": model_id,
        "load_time_s": load_s,
        "memory_after_load": mem_load,
        "teach_time_s": teach_s,
        "teach_result": teach_res,
        "solve_total_time_s": solve_s,
        "solved_count": sum(1 for r in solve_results if r["solved"]),
        "total_problems": len(solve_results),
        "solve_results": solve_results,
        "memory_after_wake": mem_wake,
        "sleep_time_s": sleep_s,
        "sleep_summary": sleep_summary.__dict__,
    }

    out_path = Path("benchmarks/results_exp004_m5_pro_mlx_7b.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRésultats sauvegardés dans {out_path}")


if __name__ == "__main__":
    main()
