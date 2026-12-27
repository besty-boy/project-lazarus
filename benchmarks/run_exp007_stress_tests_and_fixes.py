"""Experiment #007: Researcher Stress-Test & Failure-Mode Ablation Suite.

Systematically evaluates the 3 architectural fixes derived from Experiments #004 and #006:
  Axis A — Autonomous Coding + Anti-Fixation + Chat Template (`enable_thinking=False`):
    Re-tests all 4 coding problems (including `eval_rpn` with clarified `/` operator and
    anti-fixation repair) on BOTH `Qwen2.5-7B-Instruct-4bit` AND `Qwen3-8B-4bit` on M5 Pro MLX.
  Axis B — Multi-Cycle Sleep Stability (1:1 Balanced Replay + lr=1e-4 + sdft_lambda=0.35):
    Tests whether `Qwen2.5-7B-Instruct-4bit` now passes BOTH Cycle 1 AND Cycle 2 Sleep
    WITHOUT Canary rollback while preserving Cycle 1 retention!
  Axis C — JEPA Rollout Horizon Ablation (`H=5` vs `H=8`):
    Compares 5-step vs 8-step latent rollout training on Phase 1 cross-wall detours
    and Phase 2 world-shift recovery.

Saves raw JSON results to `benchmarks/results_exp007_stress_tests.json`.
"""

from __future__ import annotations

import gc
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import torch

from lazarus_cl.autonomous_coder import CodingProblem
from lazarus_cl.config import LazarusCLConfig
from lazarus_cl.mlx_backend import MLXLazarusAgent
from lazarus_cl.world_model_jepa import GridWorldEnv, JEPAConfig, LatentWorldModelJEPA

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
        description="Évalue une liste de tokens en notation polonaise inverse (opérateurs '+', '-', '*', '/' avec division entière tronquée vers zéro via int(a / b)) et renvoie l'entier.",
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

CYCLE1_FACTS = [
    "Project Lazarus uses a strict 16 GB RAM ceiling on MacBook Pro M5 Pro with 307 GB/s bandwidth.",
    "O-LoRA isolates sequential tasks in orthogonal low-rank subspaces to prevent catastrophic forgetting.",
    "SDFT distills from an EMA teacher sharing frozen 4-bit base weights with near-zero extra RAM.",
]


def run_axis_a_and_b_mlx(model_id: str) -> Dict[str, Any]:
    slug = model_id.split("/")[-1].lower().replace(".", "_")
    storage_dir = Path(f"models/exp007_{slug}")
    if storage_dir.exists():
        shutil.rmtree(storage_dir)

    mx.reset_peak_memory()
    cfg = LazarusCLConfig()
    cfg.memory_budget.max_ram_gb = 16.0
    cfg.sleep.steps = 25
    cfg.sleep.lr = 1e-4
    cfg.sleep.sdft_lambda = 0.35
    cfg.sleep.replay_ratio = 1.0

    print(f"\n=== [Exp #007 MLX] {model_id} ===")
    agent = MLXLazarusAgent(model_id=model_id, config=cfg, storage_dir=storage_dir, target_layers=8)

    # Seed anchors
    for q, a in [
        ("What is the capital of France?", "Paris."),
        ("What is 12 * 12?", "144."),
        ("What is 2 + 2?", "4."),
    ]:
        ep = agent.episodic.add(prompt=q, response=a, raw_fact=f"{q} {a}", task_id="anchor", surprise=1.0)
        ep.consolidated = True

    # Cycle 1: Teach 3 facts -> Sleep 1
    s_before = round(sum(agent.compute_surprise(f) for f in CYCLE1_FACTS) / len(CYCLE1_FACTS), 4)
    for f in CYCLE1_FACTS:
        agent.teach(f, task_id="cycle1_facts")
    sleep1 = agent.sleep(steps=25)
    s_after_s1 = round(sum(agent.compute_surprise(f) for f in CYCLE1_FACTS) / len(CYCLE1_FACTS), 4)
    print(f"  Cycle 1 Sleep: accepted={sleep1.accepted} | surprise {s_before} -> {s_after_s1} | Canary {sleep1.canary_before} -> {sleep1.canary_after}")

    # Cycle 2: Solve all 4 Python problems with anti-fixation + native chat template
    solve_out = []
    for prob in PROBLEMS:
        r = agent.solve_python_problem(prob)
        solve_out.append(
            {
                "problem_id": r["problem_id"],
                "solved": r["solved"],
                "attempts": r["attempts"],
                "elapsed_ms": r["elapsed_ms"],
                "errors": r["attempt_errors"],
            }
        )
        print(f"    [{r['problem_id']}] solved={r['solved']} attempts={r['attempts']} ms={r['elapsed_ms']}")

    # Cycle 2 Sleep with 1:1 balanced replay + lr=1e-4 + sdft_lambda=0.35
    sleep2 = agent.sleep(steps=25)
    s_after_s2 = round(sum(agent.compute_surprise(f) for f in CYCLE1_FACTS) / len(CYCLE1_FACTS), 4)
    print(
        f"  Cycle 2 Sleep: accepted={sleep2.accepted} | replay={sleep2.n_replay_episodes} | "
        f"Cycle1 retroactive {s_after_s1} -> {s_after_s2} | Canary {sleep2.canary_before} -> {sleep2.canary_after} | peak={sleep2.peak_ram_gb} Go"
    )

    out = {
        "model_id": model_id,
        "solved_count": sum(1 for x in solve_out if x["solved"]),
        "total_problems": len(solve_out),
        "solve_details": solve_out,
        "cycle1_surprise_before": s_before,
        "cycle1_surprise_after_s1": s_after_s1,
        "cycle1_surprise_after_s2": s_after_s2,
        "sleep1": sleep1.__dict__,
        "sleep2": sleep2.__dict__,
    }
    del agent
    gc.collect()
    mx.clear_cache()
    return out


def _eval_jepa_horizon(train_horizon: int) -> Dict[str, Any]:
    torch.manual_seed(42)
    rng = random.Random(42)
    env1 = GridWorldEnv(size=5, obstacles=[(0, 2), (1, 2), (2, 2), (3, 2)])
    wm = LatentWorldModelJEPA(
        JEPAConfig(state_dim=env1.state_dim, latent_dim=32, hidden_dim=128, lr=3e-3)
    )
    t0 = time.perf_counter()
    for _ in range(380):
        s_seq, a_seq = env1.sample_trajectories(64, horizon=train_horizon, rng=rng)
        m = wm.train_rollout_step(s_seq, a_seq)
    train_s = round(time.perf_counter() - t0, 2)

    tasks: List[Tuple[Tuple[int, int], Tuple[int, int]]] = [
        ((0, 0), (0, 4)), ((0, 1), (0, 3)), ((1, 0), (1, 4)), ((1, 1), (1, 3)),
        ((2, 0), (2, 4)), ((2, 1), (2, 3)), ((0, 1), (2, 4)), ((1, 1), (0, 3)),
        ((2, 1), (0, 4)), ((3, 1), (1, 3)), ((0, 4), (0, 0)), ((1, 3), (1, 0)),
    ]
    p1_ok = 0
    for s, g in tasks:
        pos = s
        for _ in range(16):
            if pos == g:
                break
            plan, _ = wm.plan_beam_mpc(env1.encode_state(pos), env1.encode_state(g), horizon=12, beam_width=24)
            pos = env1.step(pos, plan[0] if plan else 0)
        p1_ok += int(pos == g)

    # Phase 2 shift
    env2 = GridWorldEnv(size=5, obstacles=[(1, 2), (2, 2), (3, 2), (4, 2)])
    for _ in range(280):
        s2, a2 = env2.sample_trajectories(64, horizon=train_horizon, rng=rng)
        wm.train_rollout_step(s2, a2)

    shift_tasks = [((4, 1), (4, 3)), ((3, 1), (3, 3)), ((4, 0), (4, 4)), ((2, 1), (2, 3)), ((3, 0), (3, 4)), ((4, 3), (4, 1))]
    p2_ok = 0
    for s, g in shift_tasks:
        pos = s
        for _ in range(16):
            if pos == g:
                break
            plan, _ = wm.plan_beam_mpc(env2.encode_state(pos), env2.encode_state(g), horizon=12, beam_width=24)
            pos = env2.step(pos, plan[0] if plan else 0)
        p2_ok += int(pos == g)

    return {
        "train_horizon": train_horizon,
        "train_time_s": train_s,
        "final_pred_mse": m["pred_mse"],
        "phase1_detour_rate": round(p1_ok / len(tasks), 4),
        "phase2_post_shift_rate": round(p2_ok / len(shift_tasks), 4),
    }


def main() -> None:
    report = {
        "axis_a_b_mlx_models": [
            run_axis_a_and_b_mlx("mlx-community/Qwen2.5-7B-Instruct-4bit"),
            run_axis_a_and_b_mlx("mlx-community/Qwen3-8B-4bit"),
        ],
        "axis_c_jepa_horizon_ablation": [
            _eval_jepa_horizon(5),
            _eval_jepa_horizon(8),
        ],
    }
    out_path = Path("benchmarks/results_exp007_stress_tests.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Exp #007 results to {out_path}")


if __name__ == "__main__":
    main()
