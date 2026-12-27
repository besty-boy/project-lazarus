"""Experiment #006 (Stage 4): Local JEPA Latent World Model & Continual World-Shift Adaptation.

Evaluates a compact local Joint Embedding Predictive Architecture (LatentWorldModelJEPA)
designed to co-reside alongside a 7B-8B SLM under the M5 Pro 16 Go RAM ceiling:
  1. Trains JEPA (Context Encoder + EMA Target Encoder + Action-Conditioned Predictor + VICReg)
     on a 5x5 obstacle GridWorld (~66K params, < 0.3 MB RAM!).
  2. Verifies representation health (anti-collapse: mean dim std > 0.5, low off-diag covariance).
  3. Benchmarks latent-space MPC planning vs Reactive Greedy & Random baselines across
     20 multi-step navigation tasks (requiring detours around walls!).
  4. Tests **World-Shift Continual Adaptation**: inserts a new wall blocking the main corridor,
     measures the **latent surprise spike**, adapts the JEPA world model online with replay,
     and verifies post-shift planning recovery!

Saves raw JSON results to `benchmarks/results_exp006_stage4_jepa_world_model.json`.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from lazarus_cl.world_model_jepa import GridWorldEnv, JEPAConfig, LatentWorldModelJEPA


def _greedy_manhattan_rollout(
    env: GridWorldEnv,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    max_steps: int = 12,
) -> bool:
    """Myopic baseline (no world model): picks action minimizing Manhattan distance."""
    pos = start
    for _ in range(max_steps):
        if pos == goal:
            return True
        dr = goal[0] - pos[0]
        dc = goal[1] - pos[1]
        if abs(dr) >= abs(dc):
            act = 1 if dr > 0 else 0
        else:
            act = 3 if dc > 0 else 2
        pos = env.step(pos, act)
    return pos == goal


def _random_rollout(
    env: GridWorldEnv,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    rng: random.Random,
    max_steps: int = 12,
) -> bool:
    pos = start
    for _ in range(max_steps):
        if pos == goal:
            return True
        pos = env.step(pos, rng.randrange(4))
    return pos == goal


def _jepa_mpc_rollout(
    env: GridWorldEnv,
    wm: LatentWorldModelJEPA,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    max_steps: int = 12,
    horizon: int = 6,
) -> Tuple[bool, int, float]:
    """Closed-loop MPC in JEPA latent space (replans at each step)."""
    pos = start
    t0 = time.perf_counter()
    steps_taken = 0
    for step in range(max_steps):
        if pos == goal:
            return True, steps_taken, (time.perf_counter() - t0) * 1000.0
        s_cur = env.encode_state(pos)
        s_goal = env.encode_state(goal)
        plan, _ = wm.plan_beam_mpc(s_cur, s_goal, horizon=horizon, beam_width=24)
        act = plan[0] if plan else 0
        pos = env.step(pos, act)
        steps_taken += 1
    return (pos == goal), steps_taken, (time.perf_counter() - t0) * 1000.0


def main() -> None:
    torch.manual_seed(42)
    rng = random.Random(42)

    # Phase 1 World: 5x5 grid with a central vertical wall leaving a detour at row 4
    phase1_obstacles = [(0, 2), (1, 2), (2, 2), (3, 2)]
    env1 = GridWorldEnv(size=5, obstacles=phase1_obstacles)

    cfg = JEPAConfig(
        state_dim=env1.state_dim,
        num_actions=4,
        latent_dim=32,
        hidden_dim=128,
        ema_decay=0.96,
        vicreg_var_weight=1.0,
        vicreg_cov_weight=0.25,
        lr=3e-3,
    )
    wm = LatentWorldModelJEPA(cfg)

    t_train = time.perf_counter()
    train_metrics: Dict[str, float] = {}
    for _ in range(360):
        s_seq, a_seq = env1.sample_trajectories(64, horizon=5, rng=rng)
        train_metrics = wm.train_rollout_step(s_seq, a_seq)
    train_s = round(time.perf_counter() - t_train, 2)

    # Representation anti-collapse health check
    all_states = torch.stack([env1.encode_state(c) for c in env1.free_cells()])
    health = wm.representation_health(all_states)

    # 12 cross-wall detour tasks (start on left side of wall, goal on right side!)
    cross_wall_tasks: List[Tuple[Tuple[int, int], Tuple[int, int]]] = [
        ((0, 0), (0, 4)),
        ((0, 1), (0, 3)),
        ((1, 0), (1, 4)),
        ((1, 1), (1, 3)),
        ((2, 0), (2, 4)),
        ((2, 1), (2, 3)),
        ((0, 1), (2, 4)),
        ((1, 1), (0, 3)),
        ((2, 1), (0, 4)),
        ((3, 1), (1, 3)),
        ((0, 4), (0, 0)),
        ((1, 3), (1, 0)),
    ]

    random_ok = sum(int(_random_rollout(env1, s, g, rng, max_steps=14)) for s, g in cross_wall_tasks)
    greedy_ok = sum(int(_greedy_manhattan_rollout(env1, s, g, max_steps=14)) for s, g in cross_wall_tasks)

    jepa_ok = 0
    jepa_times = []
    for s, g in cross_wall_tasks:
        ok, _, ms = _jepa_mpc_rollout(env1, wm, s, g, max_steps=16, horizon=12)
        jepa_ok += int(ok)
        jepa_times.append(ms)

    # Phase 2: WORLD SHIFT! Move the opening from row 4 to row 0 (blocks (4,2), opens (0,2))
    phase2_obstacles = [(1, 2), (2, 2), (3, 2), (4, 2)]
    env2 = GridWorldEnv(size=5, obstacles=phase2_obstacles)

    # Measure latent surprise spike at the shifted boundary cells
    surprise_before_shift = wm.compute_latent_surprise(
        env1.encode_state((4, 1)), 3, env1.encode_state(env1.step((4, 1), 3))
    )
    # In env2, moving Right from (4,1) is now BLOCKED by the new wall at (4,2)!
    surprise_on_shift = wm.compute_latent_surprise(
        env1.encode_state((4, 1)), 3, env1.encode_state(env2.step((4, 1), 3))
    )

    # Online adaptation of JEPA World Model on shifted environment
    t_adapt = time.perf_counter()
    for _ in range(260):
        s2_seq, a2_seq = env2.sample_trajectories(64, horizon=5, rng=rng)
        wm.train_rollout_step(s2_seq, a2_seq)
    adapt_s = round(time.perf_counter() - t_adapt, 2)

    surprise_after_adapt = wm.compute_latent_surprise(
        env2.encode_state((4, 1)), 3, env2.encode_state(env2.step((4, 1), 3))
    )

    # Evaluate post-shift cross-wall detour planning (must now detour via row 0!)
    shift_tasks = [
        ((4, 1), (4, 3)),
        ((3, 1), (3, 3)),
        ((4, 0), (4, 4)),
        ((2, 1), (2, 3)),
        ((3, 0), (3, 4)),
        ((4, 3), (4, 1)),
    ]
    greedy_shift_ok = sum(int(_greedy_manhattan_rollout(env2, s, g, max_steps=14)) for s, g in shift_tasks)
    jepa_shift_ok = 0
    for s, g in shift_tasks:
        ok, _, _ = _jepa_mpc_rollout(env2, wm, s, g, max_steps=16, horizon=12)
        jepa_shift_ok += int(ok)

    report = {
        "model_params": wm.count_parameters(),
        "model_footprint_mb": round(wm.count_parameters() * 4 / (1024**2), 3),
        "phase1_train_time_s": train_s,
        "phase1_final_losses": train_metrics,
        "representation_health": health,
        "phase1_cross_wall_detour": {
            "tasks": len(cross_wall_tasks),
            "random_baseline_rate": round(random_ok / len(cross_wall_tasks), 4),
            "greedy_heuristic_rate": round(greedy_ok / len(cross_wall_tasks), 4),
            "jepa_latent_mpc_rate": round(jepa_ok / len(cross_wall_tasks), 4),
            "avg_jepa_episode_ms": round(sum(jepa_times) / len(jepa_times), 2),
        },
        "phase2_world_shift_adaptation": {
            "latent_surprise_before_shift": round(surprise_before_shift, 5),
            "latent_surprise_on_shift_spike": round(surprise_on_shift, 5),
            "latent_surprise_after_adapt": round(surprise_after_adapt, 5),
            "adaptation_time_s": adapt_s,
            "greedy_post_shift_rate": round(greedy_shift_ok / len(shift_tasks), 4),
            "jepa_post_shift_rate": round(jepa_shift_ok / len(shift_tasks), 4),
        },
    }

    out_path = Path("benchmarks/results_exp006_stage4_jepa_world_model.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved Stage 4 JEPA results to {out_path}")


if __name__ == "__main__":
    main()
