"""Self-contained Asymmetric Actor-Critic + RunningMeanStd for L20 Residual PPO."""
from __future__ import annotations

import math
import torch
import torch.nn as nn


class RunningMeanStd(nn.Module):
    """GPU-native Welford running observation normalizer."""

    def __init__(self, shape: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x_flat = x.reshape(-1, x.shape[-1]).float()
        if not torch.isfinite(x_flat).all():
            return
        batch_count = float(x_flat.shape[0])
        if batch_count < 1.0:
            return
        batch_mean = x_flat.mean(dim=0)
        batch_var = x_flat.var(dim=0, unbiased=False)
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m2 = self.var * self.count + batch_var * batch_count + delta.pow(2) * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot_count, min=1e-6))
        self.count.copy_(tot_count)

    @property
    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps)

    def normalize(self, x: torch.Tensor, clip: float = 5.0) -> torch.Tensor:
        return torch.clamp((x - self.mean) / (self.std + self.eps), -clip, clip)


def _ortho_init(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)


class L20ResidualActorCritic(nn.Module):
    """Asymmetric Residual PPO Actor-Critic (Recurrent GRU Actor + Privileged MLP Critic)."""

    def __init__(
        self,
        actor_dim: int,
        critic_dim: int,
        act_dim: int = 23,
        arm_dim: int = 7,
        hidden_dim: int = 320,
        init_log_std_arm: float = -3.2,
        init_log_std_hand: float = -2.5,
        use_gru: bool = True,
        gru_hidden: int = 256,
    ) -> None:
        super().__init__()
        self.actor_dim = int(actor_dim)
        self.critic_dim = int(critic_dim)
        self.act_dim = int(act_dim)
        self.arm_dim = int(arm_dim)
        self.hidden_dim = int(hidden_dim)
        self.use_gru = bool(use_gru)
        self.gru_hidden = int(gru_hidden)

        h2 = hidden_dim // 2
        if self.use_gru:
            self.actor_net = nn.Sequential(
                nn.Linear(actor_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, self.gru_hidden),
                nn.LayerNorm(self.gru_hidden),
                nn.SiLU(),
            )
            self.actor_gru = nn.GRU(self.gru_hidden, self.gru_hidden, num_layers=1, batch_first=False)
            self.actor_mean = nn.Linear(self.gru_hidden, act_dim)
        else:
            self.actor_net = nn.Sequential(
                nn.Linear(actor_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, h2),
                nn.SiLU(),
            )
            self.actor_gru = None
            self.actor_mean = nn.Linear(h2, act_dim)

        init_ls = torch.tensor(
            [float(init_log_std_arm)] * self.arm_dim + [float(init_log_std_hand)] * (self.act_dim - self.arm_dim),
            dtype=torch.float32,
        )
        self.actor_log_std = nn.Parameter(init_ls)

        self.critic_net = nn.Sequential(
            nn.Linear(critic_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, h2),
            nn.SiLU(),
        )
        self.critic_val = nn.Linear(h2, 1)

        for m in self.actor_net:
            if isinstance(m, nn.Linear):
                _ortho_init(m, math.sqrt(2.0))
        if self.actor_gru is not None:
            for name, param in self.actor_gru.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(param)
                elif "bias" in name:
                    nn.init.zeros_(param)
        _ortho_init(self.actor_mean, 0.01)
        for m in self.critic_net:
            if isinstance(m, nn.Linear):
                _ortho_init(m, math.sqrt(2.0))
        _ortho_init(self.critic_val, 1.0)

    def init_actor_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        h_dim = self.gru_hidden if self.use_gru else 1
        return torch.zeros(1, int(batch_size), h_dim, device=device, dtype=torch.float32)

    def _dist_from_mean(self, mean: torch.Tensor) -> torch.distributions.Normal:
        mean = torch.clamp(mean, -4.0, 4.0)
        log_std = torch.clamp(self.actor_log_std, -4.2, -0.5)
        return torch.distributions.Normal(mean, torch.exp(log_std).expand_as(mean))

    def _actor_mean_step(
        self, actor_obs: torch.Tensor, h: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.actor_net(actor_obs)
        if self.use_gru:
            assert self.actor_gru is not None and h is not None
            out, next_h = self.actor_gru(feat.unsqueeze(0), h)
            return torch.clamp(self.actor_mean(out.squeeze(0)), -4.0, 4.0), next_h
        next_h = h if h is not None else self.init_actor_hidden(actor_obs.shape[0], actor_obs.device)
        return torch.clamp(self.actor_mean(feat), -4.0, 4.0), next_h

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic_val(self.critic_net(critic_obs)).squeeze(-1)

    @torch.no_grad()
    def act_step(
        self, actor_obs: torch.Tensor, critic_obs: torch.Tensor, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, next_h = self._actor_mean_step(actor_obs, h)
        dist = self._dist_from_mean(mean)
        raw_act = dist.sample()
        return raw_act, dist.log_prob(raw_act).sum(dim=-1), self.value(critic_obs), dist.mean, next_h

    @torch.no_grad()
    def act_deterministic_step(
        self, actor_obs: torch.Tensor, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._actor_mean_step(actor_obs, h)

    def evaluate_sequences(
        self,
        aobs_seq: torch.Tensor,
        cobs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        h0: torch.Tensor,
        done_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T, B, _ = aobs_seq.shape
        enc = self.actor_net(aobs_seq.reshape(T * B, -1)).reshape(T, B, -1)
        if self.use_gru:
            assert self.actor_gru is not None
            h = h0
            outs: list[torch.Tensor] = []
            for t in range(T):
                if t > 0:
                    h = h * (1.0 - done_seq[t - 1]).view(1, B, 1)
                o_t, h = self.actor_gru(enc[t : t + 1], h)
                outs.append(o_t)
            mean_seq = self.actor_mean(torch.cat(outs, dim=0).reshape(T * B, -1)).reshape(T, B, -1)
        else:
            mean_seq = self.actor_mean(enc.reshape(T * B, -1)).reshape(T, B, -1)
        dist = self._dist_from_mean(mean_seq)
        val = self.value(cobs_seq.reshape(T * B, -1)).reshape(T, B)
        return dist.log_prob(act_seq).sum(dim=-1), dist.entropy().sum(dim=-1), val, dist.mean
