"""Asymmetric Actor-Critic + RunningMeanStd for S1 Residual PPO.

Actor observes ONLY 100% public evolabs.vtla.policy.v1 features (stacked history).
Critic observes Actor obs + privileged simulation physics state (training only).
"""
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
        batch_count = float(x_flat.shape[0])
        if batch_count < 1.0:
            return
        batch_mean = x_flat.mean(dim=0)
        batch_var = x_flat.var(dim=0, unbiased=False)
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * (self.count * batch_count / tot_count)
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


class ResidualActorCritic(nn.Module):
    """Asymmetric Residual PPO Actor-Critic (Feedforward or Recurrent GRU Actor + Privileged MLP Critic)."""

    def __init__(
        self,
        actor_dim: int,
        critic_dim: int,
        act_dim: int = 13,
        hidden_dim: int = 256,
        init_log_std: float = -1.2,
        init_log_std_arm: float | None = None,
        init_log_std_hand: float | None = None,
        use_gru: bool = False,
        gru_hidden: int = 192,
    ) -> None:
        super().__init__()
        self.actor_dim = int(actor_dim)
        self.critic_dim = int(critic_dim)
        self.act_dim = int(act_dim)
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

        ls_arm = float(init_log_std if init_log_std_arm is None else init_log_std_arm)
        ls_hand = float(init_log_std if init_log_std_hand is None else init_log_std_hand)
        init_ls = torch.tensor([ls_arm] * 7 + [ls_hand] * (act_dim - 7), dtype=torch.float32)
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

        # Orthogonal init; near-zero actor_mean so iter=0 stays faithfully on BCBasePolicy manifold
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
        std = torch.exp(log_std).expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def _dist(self, actor_obs: torch.Tensor) -> torch.distributions.Normal:
        assert not self.use_gru, "Use _dist_step / evaluate_sequences when use_gru=True"
        mean = self.actor_mean(self.actor_net(actor_obs))
        return self._dist_from_mean(mean)

    def _actor_mean_step(
        self, actor_obs: torch.Tensor, h: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.actor_net(actor_obs)
        if self.use_gru:
            assert self.actor_gru is not None and h is not None
            out, next_h = self.actor_gru(feat.unsqueeze(0), h)
            mean = self.actor_mean(out.squeeze(0))
            return torch.clamp(mean, -4.0, 4.0), next_h
        next_h = h if h is not None else self.init_actor_hidden(actor_obs.shape[0], actor_obs.device)
        return torch.clamp(self.actor_mean(feat), -4.0, 4.0), next_h

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic_val(self.critic_net(critic_obs)).squeeze(-1)

    @torch.no_grad()
    def act(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self._dist(actor_obs)
        raw_act = dist.sample()
        log_prob = dist.log_prob(raw_act).sum(dim=-1)
        val = self.value(critic_obs)
        return raw_act, log_prob, val, dist.mean

    @torch.no_grad()
    def act_step(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, next_h = self._actor_mean_step(actor_obs, h)
        dist = self._dist_from_mean(mean)
        raw_act = dist.sample()
        log_prob = dist.log_prob(raw_act).sum(dim=-1)
        val = self.value(critic_obs)
        return raw_act, log_prob, val, dist.mean, next_h

    @torch.no_grad()
    def act_deterministic(self, actor_obs: torch.Tensor) -> torch.Tensor:
        assert not self.use_gru, "Use act_deterministic_step when use_gru=True"
        return torch.clamp(self.actor_mean(self.actor_net(actor_obs)), -4.0, 4.0)

    @torch.no_grad()
    def act_deterministic_step(
        self, actor_obs: torch.Tensor, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._actor_mean_step(actor_obs, h)

    def evaluate_actions(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        raw_act: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self._dist(actor_obs)
        log_prob = dist.log_prob(raw_act).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        val = self.value(critic_obs)
        return log_prob, entropy, val, dist.mean

    def evaluate_sequences(
        self,
        aobs_seq: torch.Tensor,
        cobs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        h0: torch.Tensor,
        done_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """BPTT sequence evaluation for Recurrent GRU Actor + Markovian Privileged Critic.

        Args:
            aobs_seq: (T, B, actor_dim)
            cobs_seq: (T, B, critic_dim)
            act_seq: (T, B, act_dim)
            h0: (1, B, gru_hidden) hidden state entering step t=0 (already reset if prev iter ended).
            done_seq: (T, B) float 1.0 where step t terminated/truncated (resets hidden state entering t+1).
        """
        T, B, _ = aobs_seq.shape
        enc = self.actor_net(aobs_seq.reshape(T * B, -1)).reshape(T, B, -1)
        if self.use_gru:
            assert self.actor_gru is not None
            h = h0
            outs: list[torch.Tensor] = []
            for t in range(T):
                if t > 0:
                    mask = (1.0 - done_seq[t - 1]).view(1, B, 1)
                    h = h * mask
                o_t, h = self.actor_gru(enc[t : t + 1], h)
                outs.append(o_t)
            gru_out = torch.cat(outs, dim=0)  # (T, B, gru_hidden)
            mean_seq = self.actor_mean(gru_out.reshape(T * B, -1)).reshape(T, B, -1)
        else:
            mean_seq = self.actor_mean(enc.reshape(T * B, -1)).reshape(T, B, -1)

        dist = self._dist_from_mean(mean_seq)
        log_prob = dist.log_prob(act_seq).sum(dim=-1)  # (T, B)
        entropy = dist.entropy().sum(dim=-1)           # (T, B)
        val = self.value(cobs_seq.reshape(T * B, -1)).reshape(T, B)
        return log_prob, entropy, val, dist.mean
