"""Stage 4: Local Latent World Model (JEPA) & Latent-Space Planner for Project Lazarus.

Implements a compact Joint Embedding Predictive Architecture (inspired by I-JEPA /
V-JEPA / LeWorldModel) designed to co-reside alongside a 7B-8B 4-bit SLM well inside
the MacBook Pro M5 Pro's 16 Go unified RAM ceiling:

  1. Context Encoder E_theta(s_t) -> z_t       (trainable)
  2. Target Encoder  E_ema(s_{t+1}) -> z_{t+1} (EMA copy, stop-gradient -> no collapse)
  3. Action-Conditioned Predictor P_phi(z_t, a_t) -> z_hat_{t+1} (residual latent dynamics)
  4. VICReg Anti-Collapse Regularization       (variance hinge + covariance decorrelation)
  5. Latent-Space MPC / Beam Planner           (simulates action rollouts purely in z-space)
  6. Latent Surprise Detector                  (flags physics/layout shifts -> online adaptation)
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class JEPAConfig:
    """Hyperparameters for the compact local JEPA World Model."""

    state_dim: int = 16
    num_actions: int = 4
    latent_dim: int = 32
    hidden_dim: int = 128
    ema_decay: float = 0.96
    vicreg_var_weight: float = 1.0
    vicreg_cov_weight: float = 0.25
    vicreg_gamma: float = 1.0
    lr: float = 3e-3


class _StateEncoder(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


class _LatentPredictor(nn.Module):
    """Residual action-conditioned predictor: z_hat_{t+1} = z_t + f(z_t, a_t)."""

    def __init__(self, latent_dim: int, num_actions: int, hidden_dim: int) -> None:
        super().__init__()
        self.action_emb = nn.Embedding(num_actions, latent_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_t: torch.Tensor, action_ids: torch.Tensor) -> torch.Tensor:
        a_vec = self.action_emb(action_ids)
        delta = self.net(torch.cat([z_t, a_vec], dim=-1))
        return z_t + delta


def vicreg_regularization(z: torch.Tensor, gamma: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute VICReg variance hinge and off-diagonal covariance penalty to prevent collapse."""
    # z: (B, D)
    if z.shape[0] < 2:
        zero = torch.tensor(0.0, device=z.device)
        return zero, zero

    z_centered = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(gamma - std).mean()

    cov = (z_centered.T @ z_centered) / max(z.shape[0] - 1, 1)
    diag = torch.eye(cov.shape[0], device=z.device, dtype=torch.bool)
    off_diag = cov.masked_select(~diag)
    cov_loss = (off_diag**2).mean()
    return var_loss, cov_loss


class LatentWorldModelJEPA(nn.Module):
    """Compact local JEPA World Model with EMA target encoder, VICReg, and latent MPC."""

    def __init__(self, cfg: JEPAConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or JEPAConfig()
        self.context_encoder = _StateEncoder(self.cfg.state_dim, self.cfg.hidden_dim, self.cfg.latent_dim)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.predictor = _LatentPredictor(self.cfg.latent_dim, self.cfg.num_actions, self.cfg.hidden_dim)
        self.optimizer = torch.optim.AdamW(
            list(self.context_encoder.parameters()) + list(self.predictor.parameters()),
            lr=self.cfg.lr,
            weight_decay=1e-4,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def _update_target_ema(self) -> None:
        d = self.cfg.ema_decay
        for p_ctx, p_tgt in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            p_tgt.data.mul_(d).add_(p_ctx.data, alpha=1.0 - d)

    def encode(self, s: torch.Tensor, use_target: bool = False) -> torch.Tensor:
        enc = self.target_encoder if use_target else self.context_encoder
        return enc(s)

    def predict_next_latent(self, z_t: torch.Tensor, action_ids: torch.Tensor) -> torch.Tensor:
        return self.predictor(z_t, action_ids)

    def train_step(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        next_states: torch.Tensor,
    ) -> Dict[str, float]:
        """One JEPA + VICReg optimization step followed by EMA target encoder update."""
        self.train()
        self.optimizer.zero_grad()

        z_t = self.context_encoder(states)
        z_pred = self.predictor(z_t, actions)
        with torch.no_grad():
            z_next_target = self.target_encoder(next_states)

        pred_loss = F.mse_loss(z_pred, z_next_target)
        var_loss, cov_loss = vicreg_regularization(z_t, gamma=self.cfg.vicreg_gamma)
        total_loss = (
            pred_loss
            + self.cfg.vicreg_var_weight * var_loss
            + self.cfg.vicreg_cov_weight * cov_loss
        )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.optimizer.step()
        self._update_target_ema()

        return {
            "total_loss": round(float(total_loss.item()), 5),
            "pred_mse": round(float(pred_loss.item()), 5),
            "var_loss": round(float(var_loss.item()), 5),
            "cov_loss": round(float(cov_loss.item()), 5),
        }

    def train_rollout_step(
        self,
        states_seq: torch.Tensor,
        actions_seq: torch.Tensor,
    ) -> Dict[str, float]:
        """Multi-step JEPA rollout training (prevents off-manifold compounding error).

        Args:
            states_seq: (B, K+1, state_dim) trajectory of observed states.
            actions_seq: (B, K) trajectory of actions taken between states.
        """
        self.train()
        self.optimizer.zero_grad()

        k_steps = actions_seq.shape[1]
        z_cur = self.context_encoder(states_seq[:, 0])
        var_loss, cov_loss = vicreg_regularization(z_cur, gamma=self.cfg.vicreg_gamma)

        pred_loss = torch.tensor(0.0, device=states_seq.device)
        for t in range(k_steps):
            z_cur = self.predictor(z_cur, actions_seq[:, t])
            with torch.no_grad():
                z_tgt = self.target_encoder(states_seq[:, t + 1])
            pred_loss = pred_loss + F.mse_loss(z_cur, z_tgt)
        pred_loss = pred_loss / max(k_steps, 1)

        total_loss = (
            pred_loss
            + self.cfg.vicreg_var_weight * var_loss
            + self.cfg.vicreg_cov_weight * cov_loss
        )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.optimizer.step()
        self._update_target_ema()

        return {
            "total_loss": round(float(total_loss.item()), 5),
            "pred_mse": round(float(pred_loss.item()), 5),
            "var_loss": round(float(var_loss.item()), 5),
            "cov_loss": round(float(cov_loss.item()), 5),
        }

    @torch.no_grad()
    def compute_latent_surprise(
        self,
        state: torch.Tensor,
        action: int,
        next_state: torch.Tensor,
    ) -> float:
        """Measure latent prediction error ||P(E(s_t), a_t) - E_ema(s_{t+1})||^2."""
        self.eval()
        s = state.unsqueeze(0) if state.ndim == 1 else state
        ns = next_state.unsqueeze(0) if next_state.ndim == 1 else next_state
        a = torch.tensor([action], dtype=torch.long, device=s.device)
        z_pred = self.predictor(self.context_encoder(s), a)
        z_true = self.target_encoder(ns)
        return float(F.mse_loss(z_pred, z_true).item())

    @torch.no_grad()
    def imagine_rollout(self, start_state: torch.Tensor, actions: Sequence[int]) -> torch.Tensor:
        """Simulate a multi-step action sequence purely in latent space."""
        self.eval()
        s = start_state.unsqueeze(0) if start_state.ndim == 1 else start_state
        z = self.context_encoder(s)
        for act in actions:
            a = torch.tensor([act], dtype=torch.long, device=z.device)
            z = self.predictor(z, a)
        return z.squeeze(0)

    @torch.no_grad()
    def plan_beam_mpc(
        self,
        start_state: torch.Tensor,
        goal_state: torch.Tensor,
        horizon: int = 6,
        beam_width: int = 24,
    ) -> Tuple[List[int], float]:
        """Beam-search MPC planner operating 100% in JEPA latent space.

        Returns:
            (best_action_sequence, min_latent_distance_to_goal)
        """
        self.eval()
        device = next(self.parameters()).device
        s0 = start_state.to(device).unsqueeze(0) if start_state.ndim == 1 else start_state.to(device)
        sg = goal_state.to(device).unsqueeze(0) if goal_state.ndim == 1 else goal_state.to(device)

        z0 = self.context_encoder(s0)
        z_goal = self.target_encoder(sg)

        # Beam entries: (latent_vec [1, D], action_seq, min_dist_so_far, best_prefix_seq)
        init_dist = float(F.mse_loss(z0, z_goal).item())
        beam: List[Tuple[torch.Tensor, List[int], float, List[int]]] = [(z0, [], init_dist, [])]

        best_overall_dist = init_dist
        best_overall_seq: List[int] = []
        visited_vecs: List[torch.Tensor] = [z0]

        for _ in range(horizon):
            z_batch = torch.cat([item[0] for item in beam], dim=0)  # (B, D)
            n_beam = z_batch.shape[0]
            # Expand every beam item by all num_actions in parallel
            z_rep = z_batch.repeat_interleave(self.cfg.num_actions, dim=0)
            a_rep = torch.arange(self.cfg.num_actions, device=device).repeat(n_beam)
            z_next_all = self.predictor(z_rep, a_rep)  # (B * A, D)
            dists = ((z_next_all - z_goal) ** 2).mean(dim=-1).tolist()

            candidates: List[Tuple[float, torch.Tensor, List[int], float, List[int]]] = []
            for b_idx, (_, seq, prev_best_d, prev_best_seq) in enumerate(beam):
                for a in range(self.cfg.num_actions):
                    flat_i = b_idx * self.cfg.num_actions + a
                    d = dists[flat_i]
                    new_seq = seq + [a]
                    if d < best_overall_dist:
                        best_overall_dist = d
                        best_overall_seq = new_seq
                    if d < prev_best_d:
                        cur_best_d, cur_best_seq = d, new_seq
                    else:
                        cur_best_d, cur_best_seq = prev_best_d, prev_best_seq
                    candidates.append((d, z_next_all[flat_i : flat_i + 1], new_seq, cur_best_d, cur_best_seq))

            candidates.sort(key=lambda x: x[0])
            # Latent closed-set deduplication (prevents revisiting wall-bumping or parent states)
            next_beam: List[Tuple[torch.Tensor, List[int], float, List[int]]] = []
            visited_stack = torch.cat(visited_vecs, dim=0)
            for cand in candidates:
                z_cand = cand[1]
                min_sep = float(((visited_stack - z_cand) ** 2).mean(dim=-1).min().item())
                if min_sep < 0.04:
                    continue
                visited_vecs.append(z_cand)
                visited_stack = torch.cat([visited_stack, z_cand], dim=0)
                next_beam.append((cand[1], cand[2], cand[3], cand[4]))
                if len(next_beam) >= beam_width:
                    break
            if not next_beam:
                break
            beam = next_beam

        return best_overall_seq, round(best_overall_dist, 5)

    @torch.no_grad()
    def representation_health(self, states: torch.Tensor) -> Dict[str, float]:
        """Diagnose representation collapse: std per latent dim & off-diagonal covariance."""
        self.eval()
        z = self.context_encoder(states)
        std = z.std(dim=0)
        z_c = z - z.mean(dim=0, keepdim=True)
        cov = (z_c.T @ z_c) / max(z.shape[0] - 1, 1)
        diag = torch.eye(cov.shape[0], device=z.device, dtype=torch.bool)
        off_diag_abs = cov.masked_select(~diag).abs().mean()
        return {
            "mean_dim_std": round(float(std.mean().item()), 4),
            "min_dim_std": round(float(std.min().item()), 4),
            "mean_off_diag_cov": round(float(off_diag_abs.item()), 4),
            "collapsed": bool(float(std.mean().item()) < 0.15),
        }


class GridWorldEnv:
    """Deterministic 2D GridWorld with obstacles and dynamic world-shift support.

    Actions: 0=Up (-1, 0), 1=Down (+1, 0), 2=Left (0, -1), 3=Right (0, +1).
    State vector encodes normalized (r, c), local 4-neighbor obstacle sensors,
    and one-hot row/col coordinates so JEPA learns true spatial transition physics.
    """

    ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    def __init__(
        self,
        size: int = 5,
        obstacles: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> None:
        self.size = size
        self.obstacles: Set[Tuple[int, int]] = set(obstacles or [])

    @property
    def state_dim(self) -> int:
        # 2 normalized coords + 2*size one-hot coords + 4 directional wall sensors
        return 2 + 2 * self.size + 4

    def encode_state(self, pos: Tuple[int, int]) -> torch.Tensor:
        r, c = pos
        vec = [r / max(self.size - 1, 1), c / max(self.size - 1, 1)]
        row_oh = [1.0 if i == r else 0.0 for i in range(self.size)]
        col_oh = [1.0 if j == c else 0.0 for j in range(self.size)]
        sensors = []
        for dr, dc in self.ACTIONS:
            nr, nc = r + dr, c + dc
            blocked = 1.0 if (not (0 <= nr < self.size and 0 <= nc < self.size) or (nr, nc) in self.obstacles) else 0.0
            sensors.append(blocked)
        return torch.tensor(vec + row_oh + col_oh + sensors, dtype=torch.float32)

    def step(self, pos: Tuple[int, int], action: int) -> Tuple[int, int]:
        dr, dc = self.ACTIONS[action]
        nr, nc = pos[0] + dr, pos[1] + dc
        if 0 <= nr < self.size and 0 <= nc < self.size and (nr, nc) not in self.obstacles:
            return (nr, nc)
        return pos

    def free_cells(self) -> List[Tuple[int, int]]:
        return [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if (r, c) not in self.obstacles
        ]

    def sample_transitions(
        self, n_samples: int, rng: random.Random
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        free = self.free_cells()
        s_list, a_list, ns_list = [], [], []
        for _ in range(n_samples):
            pos = rng.choice(free)
            act = rng.randrange(4)
            nxt = self.step(pos, act)
            s_list.append(self.encode_state(pos))
            a_list.append(act)
            ns_list.append(self.encode_state(nxt))
        return (
            torch.stack(s_list),
            torch.tensor(a_list, dtype=torch.long),
            torch.stack(ns_list),
        )

    def sample_trajectories(
        self, batch_size: int, horizon: int, rng: random.Random
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample (B, H+1, state_dim) and (B, H) multi-step trajectories."""
        free = self.free_cells()
        s_trajs, a_trajs = [], []
        for _ in range(batch_size):
            pos = rng.choice(free)
            states = [self.encode_state(pos)]
            acts = []
            for _ in range(horizon):
                act = rng.randrange(4)
                pos = self.step(pos, act)
                acts.append(act)
                states.append(self.encode_state(pos))
            s_trajs.append(torch.stack(states))
            a_trajs.append(torch.tensor(acts, dtype=torch.long))
        return torch.stack(s_trajs), torch.stack(a_trajs)
