"""Frozen Mean-Anchored GRU Behavior-Cloning Base Policy for S1 Residual PPO (100% public obs).

Anchors predictions around the empirical mean trajectory `u_nom[t]` computed strictly from the
public O6 S1 demonstrations (`traj.npz`), plus a bounded recurrent tactile+proprioceptive delta.
This guarantees:
  1. Zero autoregressive drift in closed-loop rollouts.
  2. Exact workspace centering at nominal `(can_dx=0, can_dy=0)` and exact `t=0` match to `q_init`.
  3. Stable, non-echoing base manifold for Residual PPO.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from features import BC_OBS_DIM, MAX_EP_STEPS, RIGHT_LOWER_NP, RIGHT_UPPER_NP

BC_MAX_DELTA_LIST = [0.14] * 7 + [0.35] * 6


class BCBasePolicy(nn.Module):
    """Mean-anchored recurrent BC policy: (N, 57) public proprio+tactile -> (N, 13) right arm+hand target."""

    def __init__(
        self,
        obs_dim: int = BC_OBS_DIM,
        hidden_dim: int = 192,
        act_dim: int = 13,
        nom_len: int = MAX_EP_STEPS,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.act_dim = int(act_dim)
        self.nom_len = int(nom_len)

        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.register_buffer("u_nom", torch.zeros(nom_len, act_dim))
        self.register_buffer("max_delta", torch.tensor(BC_MAX_DELTA_LIST, dtype=torch.float32))
        self.register_buffer("q_lower", torch.tensor(RIGHT_LOWER_NP, dtype=torch.float32))
        self.register_buffer("q_upper", torch.tensor(RIGHT_UPPER_NP, dtype=torch.float32))

        self.in_proj = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, act_dim),
        )

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden_dim, device=device, dtype=torch.float32)

    def forward_seq(self, obs_seq: torch.Tensor, q_r_seq: torch.Tensor | None = None) -> torch.Tensor:
        """Full sequence forward for BC training: (B, T, obs_dim) -> (B, T, 13) absolute u_cmd."""
        T = obs_seq.shape[1]
        t_idx = torch.clamp(torch.arange(T, device=obs_seq.device), 0, self.nom_len - 1)
        nom = self.u_nom[t_idx].unsqueeze(0)  # (1, T, 13)
        x = (obs_seq - self.obs_mean) / (self.obs_std + 1e-5)
        h = self.in_proj(x)
        out, _ = self.gru(h)
        delta = self.max_delta * torch.tanh(self.head(out))
        return nom + delta

    @torch.no_grad()
    def step(
        self,
        obs: torch.Tensor,
        q_r: torch.Tensor,
        hidden: torch.Tensor,
        step_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step batched inference: (N, 57), (N, 13), (1, N, H), (N,) -> (u_base (N, 13), next_h)."""
        return self.step_interp(obs, q_r, hidden, step_idx.float())

    @torch.no_grad()
    def step_interp(
        self,
        obs: torch.Tensor,
        q_r: torch.Tensor,
        hidden: torch.Tensor,
        phase_f: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Continuous-phase batched inference linearly interpolating u_nom (eliminates staircase spikes at 100/200 Hz)."""
        pf = torch.clamp(phase_f.float(), 0.0, float(self.nom_len - 1))
        t0 = pf.long()
        t1 = torch.clamp(t0 + 1, max=self.nom_len - 1)
        frac = (pf - t0.float()).unsqueeze(-1)
        nom = (1.0 - frac) * self.u_nom[t0] + frac * self.u_nom[t1]  # (N, 13)
        x = (obs - self.obs_mean) / (self.obs_std + 1e-5)
        h_in = self.in_proj(x).unsqueeze(1)
        out, next_h = self.gru(h_in, hidden)
        delta = self.max_delta * torch.tanh(self.head(out.squeeze(1)))
        u_base = torch.clamp(nom + delta, self.q_lower, self.q_upper)
        return u_base, next_h
