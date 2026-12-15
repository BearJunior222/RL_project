"""
CS100709 Reinforcement Learning Project: BipedalWalkerHardcore-v3
Single-file Pure PyTorch implementation of TQC (Truncated Quantile Critics).

References:
- Haarnoja et al. (2018), "Soft Actor-Critic: Off-Policy Maximum Entropy Deep
  Reinforcement Learning with a Stochastic Actor" (ICML 2018).
- Kuznetsov et al. (2020), "Controlling Overestimation Bias with Truncated
  Mixture of Continuous Distributional Quantile Critics" (ICML 2020).

Evaluation compatibility:
    from train import *
    agent = torch.load('tqc.model')
    action = agent.select_action(state, eval=True)
"""

import argparse
from collections import deque
import copy
import json
import math
import os
import random
import time
from typing import List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None


LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0
LOG_2PI = math.log(2.0 * math.pi)
LOG_2 = math.log(2.0)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Actor(nn.Module):
    """Squashed Gaussian Policy network for continuous control."""

    def __init__(self, state_dim: int, n_actions: int, hidden_dim: int = 256):
        super().__init__()
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_layer = nn.Linear(hidden_dim, n_actions)
        self.log_std_layer = nn.Linear(hidden_dim, n_actions)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.net(state)
        mean = self.mean_layer(feat)
        log_std = torch.clamp(self.log_std_layer(feat), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reparameterized squashed Gaussian sample without CPU/GPU sync overhead."""
        mean, log_std = self.forward(state)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        x_t = mean + std * eps
        action = torch.tanh(x_t)
        # Exact Gaussian log-prob + numerically stable tanh Jacobian correction
        log_prob = -0.5 * (eps.pow(2) + 2.0 * log_std + LOG_2PI)
        log_prob = log_prob - 2.0 * (LOG_2 - x_t - F.softplus(-2.0 * x_t))
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        mean_action = torch.tanh(mean)
        return action, log_prob, mean_action

    def deterministic_action(self, state: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(state)
        return torch.tanh(mean)


class Agent:
    """
    Lightweight inference & evaluation Agent class required by the course evaluator.

    Saved checkpoints contain a CPU-resident Agent holding only the trained Actor
    and action bounds, ensuring tiny file size (<350KB) and zero CUDA dependency on
    any evaluation machine (macOS / Linux / Windows).
    """

    def __init__(
        self,
        state_dim: int = 24,
        n_actions: int = 4,
        hidden_dim: int = 256,
        action_space_min: float = -1.0,
        action_space_max: float = 1.0,
        device: str = "cpu",
    ):
        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)
        self.action_space_min = float(action_space_min)
        self.action_space_max = float(action_space_max)
        self.device = torch.device(device)
        self.actor = Actor(self.state_dim, self.n_actions, self.hidden_dim).to(self.device)

    def _rescale_action(self, tanh_action: np.ndarray) -> np.ndarray:
        low = self.action_space_min
        high = self.action_space_max
        scaled = low + 0.5 * (tanh_action + 1.0) * (high - low)
        return np.clip(scaled, low, high).astype(np.float32)

    def select_action(self, state, eval: bool = False) -> np.ndarray:
        """Select action in [action_space_min, action_space_max] for a single state or batch."""
        param_device = next(self.actor.parameters()).device
        state_arr = np.asarray(state, dtype=np.float32)
        single = state_arr.ndim == 1
        if single:
            state_arr = state_arr[None, :]
        state_tensor = torch.from_numpy(state_arr).to(param_device)

        with torch.no_grad():
            if eval:
                tanh_action = self.actor.deterministic_action(state_tensor)
            else:
                tanh_action, _, _ = self.actor.sample(state_tensor)
            action_np = tanh_action.cpu().numpy()

        action_np = self._rescale_action(action_np)
        return action_np[0] if single else action_np


class VectorizedLinear(nn.Module):
    """Batched parallel Linear layer for an ensemble of N critic networks."""

    def __init__(self, in_features: int, out_features: int, ensemble_size: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.ensemble_size = ensemble_size
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(ensemble_size, 1, out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for i in range(self.ensemble_size):
            nn.init.xavier_uniform_(self.weight[i])
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias


class VectorizedLayerNorm(nn.Module):
    """Independent LayerNorm per ensemble member for critic stability."""

    def __init__(self, features: int, ensemble_size: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(ensemble_size, 1, features))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, 1, features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class QuantileCriticEnsemble(nn.Module):
    """Ensemble of N distributional quantile critics, each predicting M quantiles."""

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden_dim: int = 256,
        n_critics: int = 5,
        n_quantiles: int = 25,
    ):
        super().__init__()
        self.n_critics = n_critics
        self.n_quantiles = n_quantiles

        in_dim = state_dim + n_actions
        self.fc1 = VectorizedLinear(in_dim, hidden_dim, n_critics)
        self.ln1 = VectorizedLayerNorm(hidden_dim, n_critics)
        self.fc2 = VectorizedLinear(hidden_dim, hidden_dim, n_critics)
        self.ln2 = VectorizedLayerNorm(hidden_dim, n_critics)
        self.fc3 = VectorizedLinear(hidden_dim, n_quantiles, n_critics)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        sa = torch.cat([state, action], dim=-1)
        x = sa.unsqueeze(0).expand(self.n_critics, -1, -1)
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        q = self.fc3(x)  # (N, B, M)
        return q.transpose(0, 1)  # (B, N, M)


# ---------------------------------------------------------------------------
# Phase A & B Extensions: RunningNorm, SimBa, Smooth Quantile Critics,
# 3-MLP Factorized Probabilistic World Model, CVaR Ensemble & UAG-FORK Agents
# ---------------------------------------------------------------------------

KIN_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12]
CNT_IDX = [8, 13]
LIDAR_IDX = [14, 15, 16, 17, 18, 19, 20, 21, 22, 23]


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.clamp(x.abs(), max=12.0))


def compute_cvar_and_trunc_q(
    quantiles: torch.Tensor,
    cvar_alpha: float = 0.25,
    drop_top: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Given quantiles of shape (B, N, M), return:
      - q_trunc: mean of lowest (N*M - drop_top) quantiles, shape (B, 1)
      - q_cvar:  mean of lowest ceil(cvar_alpha * N*M) quantiles, shape (B, 1)
    """
    flat = quantiles.reshape(quantiles.shape[0], -1)
    sorted_q, _ = torch.sort(flat, dim=-1)
    total = sorted_q.shape[-1]
    keep = max(1, total - int(drop_top))
    k_cvar = max(1, int(math.ceil(float(cvar_alpha) * total)))
    q_trunc = sorted_q[:, :keep].mean(dim=-1, keepdim=True)
    q_cvar = sorted_q[:, :k_cvar].mean(dim=-1, keepdim=True)
    return q_trunc, q_cvar


class RunningNorm(nn.Module):
    """Online running mean/variance normalizer stored cleanly as module buffers."""

    def __init__(self, dim: int, eps: float = 1e-5, clip: float = 10.0):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.clip = float(clip)
        self.register_buffer("mean", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        x_flat = x.detach().reshape(-1, self.dim).to(self.mean.device, dtype=torch.float32)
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
        self.var.copy_(torch.clamp(m2 / tot_count, min=1e-4))
        self.count.copy_(tot_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = (x - self.mean) / torch.sqrt(self.var + self.eps)
        return torch.clamp(normed, -self.clip, self.clip)


class SimBaResidualBlock(nn.Module):
    """SimBa-style pre-LayerNorm residual feedforward block with SiLU activation."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.ln = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        h = F.silu(self.fc1(h))
        h = self.fc2(h)
        return x + h


class SimBaActor(nn.Module):
    """SimBa-Lite Squashed Gaussian Actor (ObsNorm + Residual LayerNorm + SiLU)."""

    def __init__(
        self,
        state_dim: int = 24,
        n_actions: int = 4,
        hidden_dim: int = 384,
        n_blocks: int = 2,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)
        self.n_blocks = int(n_blocks)

        self.obs_norm = RunningNorm(self.state_dim)
        self.in_proj = nn.Linear(self.state_dim, self.hidden_dim)
        self.blocks = nn.ModuleList(
            [SimBaResidualBlock(self.hidden_dim) for _ in range(self.n_blocks)]
        )
        self.out_ln = nn.LayerNorm(self.hidden_dim)
        self.mean_layer = nn.Linear(self.hidden_dim, self.n_actions)
        self.log_std_layer = nn.Linear(self.hidden_dim, self.n_actions)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.mean_layer.weight, gain=0.01)
        nn.init.zeros_(self.mean_layer.bias)
        nn.init.orthogonal_(self.log_std_layer.weight, gain=0.01)
        nn.init.zeros_(self.log_std_layer.bias)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(self.obs_norm(state))
        for blk in self.blocks:
            h = blk(h)
        feat = self.out_ln(h)
        mean = self.mean_layer(feat)
        log_std = torch.clamp(self.log_std_layer(feat), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(state)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        x_t = mean + std * eps
        action = torch.tanh(x_t)
        log_prob = -0.5 * (eps.pow(2) + 2.0 * log_std + LOG_2PI)
        log_prob = log_prob - 2.0 * (LOG_2 - x_t - F.softplus(-2.0 * x_t))
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        mean_action = torch.tanh(mean)
        return action, log_prob, mean_action

    def deterministic_action(self, state: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(state)
        return torch.tanh(mean)


class SmoothQuantileCriticEnsemble(nn.Module):
    """
    Smooth (SiLU + LayerNorm + ObsNorm) Vectorized Distributional Critic Ensemble.
    Using C^inf SiLU ensures clean second-order gradients through 1-step & 2-step FORK lookahead
    while keeping model footprint compact (~1.6 MB for 5x25 at hidden_dim=256).
    """

    def __init__(
        self,
        state_dim: int = 24,
        n_actions: int = 4,
        hidden_dim: int = 256,
        n_critics: int = 5,
        n_quantiles: int = 25,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)
        self.n_critics = int(n_critics)
        self.n_quantiles = int(n_quantiles)

        self.obs_norm = RunningNorm(self.state_dim)
        in_dim = self.state_dim + self.n_actions
        self.fc1 = VectorizedLinear(in_dim, self.hidden_dim, self.n_critics)
        self.ln1 = VectorizedLayerNorm(self.hidden_dim, self.n_critics)
        self.fc2 = VectorizedLinear(self.hidden_dim, self.hidden_dim, self.n_critics)
        self.ln2 = VectorizedLayerNorm(self.hidden_dim, self.n_critics)
        self.fc_out = VectorizedLinear(self.hidden_dim, self.n_quantiles, self.n_critics)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        s_norm = self.obs_norm(state)
        sa = torch.cat([s_norm, action], dim=-1)
        x = sa.unsqueeze(0).expand(self.n_critics, -1, -1)
        h = F.silu(self.ln1(self.fc1(x)))
        h = h + F.silu(self.ln2(self.fc2(h)))
        q = self.fc_out(h)  # (N, B, M)
        return q.transpose(0, 1)  # (B, N, M)


class FactorizedDynamicsEnsemble(nn.Module):
    """
    3-MLP Physics-Factorized Probabilistic World Model Ensemble (UAG-MBPO-FORK).

    Separates BipedalWalker 24-D state into:
      - Proprioceptive continuous kinematics s[KIN_IDX] (12-D): Heteroscedastic Gaussian residual NLL
      - Leg ground-contact flags s[CNT_IDX] (2-D): Sigmoid probability + BCE
      - Exteroceptive terrain LiDAR s[LIDAR_IDX] (10-D): Step-discontinuity robust Huber residual
      - Single-step reward r_t: DreamerV3 Symlog Huber regression
      - Dual-horizon risk heads:
          * Instant termination d_t (weighted BCE)
          * 10-step Embodied Failure Affordance c_t (Where2Act/ART inspired dense pre-fall risk)

    Computes PETS-style epistemic disagreement u_epi and ART-style reliability gate:
      w_rel(s, a) = exp(-stopgrad(u_epi) / tau_u), tau_u = 1.5 * EMA(u_epi)
    """

    def __init__(
        self,
        state_dim: int = 24,
        n_actions: int = 4,
        hidden_dim: int = 192,
        ensemble_size: int = 3,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)
        self.ensemble_size = int(ensemble_size)

        self.obs_norm = RunningNorm(self.state_dim)
        self.register_buffer("kin_idx", torch.tensor(KIN_IDX, dtype=torch.long))
        self.register_buffer("cnt_idx", torch.tensor(CNT_IDX, dtype=torch.long))
        self.register_buffer("lidar_idx", torch.tensor(LIDAR_IDX, dtype=torch.long))
        self.register_buffer("u_epi_ema", torch.tensor(0.05, dtype=torch.float32))
        self.register_buffer("ema_initialized", torch.tensor(0, dtype=torch.int64))
        self.register_buffer("min_logvar", torch.full((12,), -8.0, dtype=torch.float32))
        self.register_buffer("max_logvar", torch.full((12,), 2.0, dtype=torch.float32))

        in_dim = self.state_dim + self.n_actions
        out_dim = 12 * 2 + 2 + 10 + 1 + 1 + 1  # 39
        self.fc1 = VectorizedLinear(in_dim, self.hidden_dim, self.ensemble_size)
        self.ln1 = VectorizedLayerNorm(self.hidden_dim, self.ensemble_size)
        self.fc2 = VectorizedLinear(self.hidden_dim, self.hidden_dim, self.ensemble_size)
        self.ln2 = VectorizedLayerNorm(self.hidden_dim, self.ensemble_size)
        self.fc_out = VectorizedLinear(self.hidden_dim, out_dim, self.ensemble_size)

    def _assemble_next_state(
        self,
        state: torch.Tensor,
        delta_kin: torch.Tensor,
        cnt_prob: torch.Tensor,
        delta_lidar: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble (E, B, 24) next_state cleanly in original channel order."""
        e_size = delta_kin.shape[0]
        s_exp = state.unsqueeze(0).expand(e_size, -1, -1)
        next_kin = s_exp[..., self.kin_idx] + delta_kin
        next_lidar = torch.clamp(s_exp[..., self.lidar_idx] + delta_lidar, 0.0, 1.0)
        # Reconstruct exact 24-dim order: [0:8]=kin[0:8], [8]=cnt[0], [9:13]=kin[8:12], [13]=cnt[1], [14:24]=lidar
        return torch.cat(
            [
                next_kin[..., :8],
                cnt_prob[..., 0:1],
                next_kin[..., 8:12],
                cnt_prob[..., 1:2],
                next_lidar,
            ],
            dim=-1,
        )

    def forward_all(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        update_ema: bool = False,
    ) -> dict:
        s_norm = self.obs_norm(state)
        sa = torch.cat([s_norm, action], dim=-1)
        x = sa.unsqueeze(0).expand(self.ensemble_size, -1, -1)
        h = F.silu(self.ln1(self.fc1(x)))
        h = h + F.silu(self.ln2(self.fc2(h)))
        raw = self.fc_out(h)  # (E, B, 39)

        delta_kin = raw[..., 0:12]
        raw_logvar = raw[..., 12:24]
        kin_logvar = self.max_logvar - F.softplus(self.max_logvar - raw_logvar)
        kin_logvar = self.min_logvar + F.softplus(kin_logvar - self.min_logvar)
        cnt_logits = raw[..., 24:26]
        cnt_prob = torch.sigmoid(cnt_logits)
        delta_lidar = raw[..., 26:36]
        rew_symlog = raw[..., 36:37]
        done_logit = raw[..., 37:38]
        hazard_logit = raw[..., 38:39]

        next_state = self._assemble_next_state(state, delta_kin, cnt_prob, delta_lidar)
        reward = symexp(rew_symlog)
        done_prob = torch.sigmoid(done_logit)
        hazard_prob = torch.sigmoid(hazard_logit)

        # PETS-style Epistemic Disagreement across the E=3 ensemble members
        mean_dkin = delta_kin.mean(dim=0, keepdim=True)
        kin_disagree = (delta_kin - mean_dkin).pow(2).sum(dim=-1, keepdim=True).mean(dim=0)  # (B, 1)
        rew_var = rew_symlog.var(dim=0, unbiased=False)  # (B, 1)
        haz_var = hazard_prob.var(dim=0, unbiased=False)  # (B, 1)
        u_epi = kin_disagree + 0.5 * rew_var + 2.0 * haz_var  # (B, 1)

        if update_ema and self.training:
            with torch.no_grad():
                batch_u = torch.clamp(u_epi.detach().mean(), min=1e-4, max=10.0)
                if int(self.ema_initialized.item()) == 0:
                    self.u_epi_ema.copy_(batch_u)
                    self.ema_initialized.fill_(1)
                else:
                    self.u_epi_ema.mul_(0.99).add_(0.01 * batch_u)

        tau_u = torch.clamp(1.5 * self.u_epi_ema.detach(), min=1e-3)
        w_rel = torch.exp(-u_epi.detach() / tau_u)  # (B, 1) in (0, 1]

        return {
            "delta_kin": delta_kin,
            "kin_logvar": kin_logvar,
            "cnt_logits": cnt_logits,
            "cnt_prob": cnt_prob,
            "delta_lidar": delta_lidar,
            "rew_symlog": rew_symlog,
            "reward": reward,
            "done_logit": done_logit,
            "done_prob": done_prob,
            "hazard_logit": hazard_logit,
            "hazard_prob": hazard_prob,
            "next_state": next_state,
            "u_epi": u_epi,
            "w_rel": w_rel,
        }

    def compute_loss(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_state: torch.Tensor,
        done: torch.Tensor,
        hazard_target: torch.Tensor,
        bootstrap_p: float = 0.8,
    ) -> Tuple[torch.Tensor, dict]:
        out = self.forward_all(state, action, update_ema=True)
        bs = state.shape[0]
        device = state.device

        if bootstrap_p < 1.0 and self.training:
            mask = (torch.rand(self.ensemble_size, bs, 1, device=device) < bootstrap_p).float()
            # Ensure every sample trains at least one member
            zero_cols = mask.sum(dim=0, keepdim=True) < 0.5
            mask = torch.where(zero_cols, torch.ones_like(mask), mask)
            norm_denom = mask.mean().clamp(min=1e-4)
        else:
            mask = torch.ones(self.ensemble_size, bs, 1, device=device)
            norm_denom = torch.tensor(1.0, device=device)

        # Targets
        target_dkin = (next_state[:, self.kin_idx] - state[:, self.kin_idx]).unsqueeze(0)
        target_cnt = torch.clamp(next_state[:, self.cnt_idx], 0.0, 1.0).unsqueeze(0)
        target_dlidar = (next_state[:, self.lidar_idx] - state[:, self.lidar_idx]).unsqueeze(0)
        target_rsym = symlog(reward).unsqueeze(0)
        target_done = torch.clamp(done, 0.0, 1.0).unsqueeze(0)
        target_haz = torch.clamp(hazard_target, 0.0, 1.0).unsqueeze(0)

        # 1. Kinematics Gaussian NLL
        inv_var = torch.exp(-out["kin_logvar"])
        nll = 0.5 * ((target_dkin - out["delta_kin"]).pow(2) * inv_var + out["kin_logvar"])
        loss_kin = (nll.mean(dim=-1, keepdim=True) * mask).mean() / norm_denom

        # 2. Contact BCE
        bce_cnt = F.binary_cross_entropy_with_logits(
            out["cnt_logits"], target_cnt.expand_as(out["cnt_logits"]), reduction="none"
        ).mean(dim=-1, keepdim=True)
        loss_cnt = (bce_cnt * mask).mean() / norm_denom

        # 3. LiDAR Huber (robust to pit/stump step discontinuities)
        huber_lidar = F.smooth_l1_loss(
            out["delta_lidar"],
            target_dlidar.expand_as(out["delta_lidar"]),
            beta=0.1,
            reduction="none",
        ).mean(dim=-1, keepdim=True)
        loss_lidar = (huber_lidar * mask).mean() / norm_denom

        # 4. Symlog Reward Huber
        huber_rew = F.smooth_l1_loss(
            out["rew_symlog"],
            target_rsym.expand_as(out["rew_symlog"]),
            beta=0.2,
            reduction="none",
        )
        loss_rew = (huber_rew * mask).mean() / norm_denom

        # 5. Instant Termination weighted BCE (pos_weight=15 for rare fall frames)
        pos_w_done = torch.tensor(15.0, device=device)
        bce_done = F.binary_cross_entropy_with_logits(
            out["done_logit"],
            target_done.expand_as(out["done_logit"]),
            pos_weight=pos_w_done,
            reduction="none",
        )
        loss_done = (bce_done * mask).mean() / norm_denom

        # 6. 10-Step Embodied Hazard Affordance weighted BCE (pos_weight=6)
        pos_w_haz = torch.tensor(6.0, device=device)
        bce_haz = F.binary_cross_entropy_with_logits(
            out["hazard_logit"],
            target_haz.expand_as(out["hazard_logit"]),
            pos_weight=pos_w_haz,
            reduction="none",
        )
        loss_haz = (bce_haz * mask).mean() / norm_denom

        total_loss = (
            1.0 * loss_kin
            + 0.5 * loss_cnt
            + 1.5 * loss_lidar
            + 1.0 * loss_rew
            + 0.5 * loss_done
            + 0.8 * loss_haz
        )

        with torch.no_grad():
            kin_mse = (out["delta_kin"].mean(dim=0) - target_dkin.squeeze(0)).pow(2).mean().item()
            lidar_mae = (out["delta_lidar"].mean(dim=0) - target_dlidar.squeeze(0)).abs().mean().item()
            metrics = {
                "wm_total": float(total_loss.item()),
                "wm_kin_nll": float(loss_kin.item()),
                "wm_kin_mse": float(kin_mse),
                "wm_lidar_mae": float(lidar_mae),
                "wm_rew_loss": float(loss_rew.item()),
                "wm_done_loss": float(loss_done.item()),
                "wm_haz_loss": float(loss_haz.item()),
                "u_epi_mean": float(out["u_epi"].mean().item()),
                "w_rel_mean": float(out["w_rel"].mean().item()),
            }
        return total_loss, metrics


class CriticGatedEnsembleAgent:
    """
    Phase A (Route 1) & Phase C (Cross-Basin Fusion) Stateless CVaR Risk-Gated Ensemble Agent.

    Holds K complementary Actors (supports mixing classic Actor and SimBaActor!) and a
    real-unclipped (-100 fall) calibrated 5x25 Quantile Critic Ensemble.
    Fully stateless, CPU-resident, zero-arg torch.load() compatible.
    """

    def __init__(
        self,
        actors: List[nn.Module],
        critics: nn.Module,
        actor_names: Optional[List[str]] = None,
        primary_idx: int = 0,
        cvar_alpha: float = 0.25,
        gate_margin: float = 3.0,
        action_space_min: float = -1.0,
        action_space_max: float = 1.0,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.actors = nn.ModuleList([copy.deepcopy(a).to(self.device).eval() for a in actors])
        self.critics = copy.deepcopy(critics).to(self.device).eval()
        self.actor_names = list(actor_names) if actor_names else [f"actor_{i}" for i in range(len(actors))]
        self.primary_idx = int(primary_idx)
        self.cvar_alpha = float(cvar_alpha)
        self.gate_margin = float(gate_margin)
        self.action_space_min = float(action_space_min)
        self.action_space_max = float(action_space_max)
        self.state_dim = int(getattr(self.actors[0], "state_dim", 24))
        self.n_actions = int(getattr(self.actors[0], "n_actions", 4))
        # Alias for any external inspector checking agent.actor
        self.actor = self.actors[self.primary_idx]

    def _rescale_action(self, tanh_action: np.ndarray) -> np.ndarray:
        low = self.action_space_min
        high = self.action_space_max
        scaled = low + 0.5 * (tanh_action + 1.0) * (high - low)
        return np.clip(scaled, low, high).astype(np.float32)

    def inspect_step(self, state) -> Tuple[np.ndarray, dict]:
        param_device = next(self.critics.parameters()).device
        s_arr = np.asarray(state, dtype=np.float32)
        if s_arr.ndim == 2:
            s_arr = s_arr[0]
        s_t = torch.from_numpy(s_arr[None, :]).to(param_device)
        k_num = len(self.actors)

        with torch.no_grad():
            cand_actions = torch.cat(
                [act.deterministic_action(s_t) for act in self.actors], dim=0
            )  # (K, 4)
            s_rep = s_t.expand(k_num, -1)
            q_all = self.critics(s_rep, cand_actions)  # (K, N, M)
            _, q_cvar = compute_cvar_and_trunc_q(q_all, cvar_alpha=self.cvar_alpha)
            scores = q_cvar.squeeze(-1)  # (K,)

            primary_score = float(scores[self.primary_idx].item())
            best_idx = int(torch.argmax(scores).item())
            best_score = float(scores[best_idx].item())
            switched = (best_idx != self.primary_idx) and (best_score - primary_score > self.gate_margin)
            chosen_idx = best_idx if switched else self.primary_idx
            chosen_tanh = cand_actions[chosen_idx].cpu().numpy()

        action_np = self._rescale_action(chosen_tanh)
        info = {
            "chosen_idx": chosen_idx,
            "chosen_name": self.actor_names[chosen_idx],
            "switched": bool(switched),
            "cvar_primary": primary_score,
            "cvar_chosen": best_score if switched else primary_score,
            "all_cvars": [round(float(v), 3) for v in scores.cpu().tolist()],
        }
        return action_np, info

    def select_action(self, state, eval: bool = False) -> np.ndarray:
        state_arr = np.asarray(state, dtype=np.float32)
        if state_arr.ndim == 1:
            action, _ = self.inspect_step(state_arr)
            return action
        # Batched fallback
        out = [self.inspect_step(row)[0] for row in state_arr]
        return np.stack(out, axis=0)


def _make_deterministic_perturb_dirs(n_dirs: int = 12, n_actions: int = 4) -> np.ndarray:
    """Fixed deterministic unit perturbation directions on S^3 for stateless reproducible probing."""
    rng = np.random.default_rng(20261210)
    dirs = []
    # First 8: structured axis-aligned positive/negative nudges per joint
    for j in range(n_actions):
        v_pos = np.zeros(n_actions, dtype=np.float32)
        v_pos[j] = 1.0
        v_neg = np.zeros(n_actions, dtype=np.float32)
        v_neg[j] = -1.0
        dirs.append(v_pos)
        dirs.append(v_neg)
    # Remaining: normalized coupled hip-knee recovery vectors
    while len(dirs) < n_dirs:
        v = rng.normal(0.0, 1.0, size=(n_actions,)).astype(np.float32)
        v /= max(float(np.linalg.norm(v)), 1e-6)
        dirs.append(v)
    return np.stack(dirs[:n_dirs], axis=0)


class UAGForkAgent:
    """
    Phase B (Route 4) Stateless UAG-MBPO-FORK Inference Agent.

    Bundles:
      - SimBaActor (or Actor)
      - 3-MLP FactorizedDynamicsEnsemble (predicting s_{t+1}, r_t, d_t, 10-step hazard c_t, u_epi, w_rel)
      - SmoothQuantileCriticEnsemble (for CVaR_0.25 terminal value at horizon H=2)

    Test-Time Event-Triggered 2-Step Mental Probing Shield (AdaAfford-inspired):
      - >90% safe frames (hazard_prob < hazard_threshold and |hull_angle| < angle_trigger):
        returns actor deterministic action directly (~0.25 ms CPU).
      - <10% dangerous frames: evaluates K=16 deterministic candidate actions via batched
        2-step rollout through all 3 world-model members, picking worst-of-3 pessimistic
        CVaR return minus epistemic penalty, switching iff gain > shield_margin.
      - Set `agent.shield_enabled = False` for instant pure-Actor ablation.
    """

    def __init__(
        self,
        actor: nn.Module,
        dynamics: FactorizedDynamicsEnsemble,
        critics: nn.Module,
        shield_enabled: bool = True,
        hazard_threshold: float = 0.15,
        angle_trigger: float = 0.32,
        shield_margin: float = 2.0,
        hazard_weight: float = 5.0,
        beta_epi: float = 5.0,
        perturb_scale: float = 0.16,
        cvar_alpha: float = 0.25,
        gamma: float = 0.99,
        action_space_min: float = -1.0,
        action_space_max: float = 1.0,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.actor = copy.deepcopy(actor).to(self.device).eval()
        self.dynamics = copy.deepcopy(dynamics).to(self.device).eval()
        self.critics = copy.deepcopy(critics).to(self.device).eval()
        self.shield_enabled = bool(shield_enabled)
        self.hazard_threshold = float(hazard_threshold)
        self.angle_trigger = float(angle_trigger)
        self.shield_margin = float(shield_margin)
        self.hazard_weight = float(hazard_weight)
        self.beta_epi = float(beta_epi)
        self.perturb_scale = float(perturb_scale)
        self.cvar_alpha = float(cvar_alpha)
        self.gamma = float(gamma)
        self.action_space_min = float(action_space_min)
        self.action_space_max = float(action_space_max)
        self.state_dim = int(getattr(self.actor, "state_dim", 24))
        self.n_actions = int(getattr(self.actor, "n_actions", 4))
        self.perturb_dirs = torch.from_numpy(
            _make_deterministic_perturb_dirs(12, self.n_actions)
        ).to(self.device)

    def _rescale_action(self, tanh_action: np.ndarray) -> np.ndarray:
        low = self.action_space_min
        high = self.action_space_max
        scaled = low + 0.5 * (tanh_action + 1.0) * (high - low)
        return np.clip(scaled, low, high).astype(np.float32)

    def _score_candidates_2step(
        self, s_t: torch.Tensor, cand_actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batched 2-step worst-of-3 ensemble pessimistic CVaR evaluation for K candidates."""
        k_num = cand_actions.shape[0]
        e_size = self.dynamics.ensemble_size
        s_rep = s_t.expand(k_num, -1)

        # Step 1 across all E=3 ensemble members: shapes (E, K, ...)
        out1 = self.dynamics.forward_all(s_rep, cand_actions, update_ema=False)
        s1 = out1["next_state"]  # (E, K, 24)
        r1 = out1["reward"].squeeze(-1)  # (E, K)
        d1 = out1["done_prob"].squeeze(-1)  # (E, K)
        c1 = out1["hazard_prob"].squeeze(-1)  # (E, K)
        u1 = out1["u_epi"].squeeze(-1)  # (K,)

        # Step 2: flatten (E*K, 24), apply actor, propagate each branch by its own member index
        s1_flat = s1.reshape(e_size * k_num, -1)
        a1_flat = self.actor.deterministic_action(s1_flat)
        out2_all = self.dynamics.forward_all(s1_flat, a1_flat, update_ema=False)
        # Take diagonal member m for branch originating from member m (particle consistency)
        idx_m = torch.arange(e_size, device=s_t.device).repeat_interleave(k_num)
        idx_b = torch.arange(e_size * k_num, device=s_t.device)
        s2_flat = out2_all["next_state"][idx_m, idx_b]  # (E*K, 24)
        r2 = out2_all["reward"][idx_m, idx_b, 0].reshape(e_size, k_num)
        d2 = out2_all["done_prob"][idx_m, idx_b, 0].reshape(e_size, k_num)
        c2 = out2_all["hazard_prob"][idx_m, idx_b, 0].reshape(e_size, k_num)

        # Terminal CVaR_0.25 at s2
        a2_flat = self.actor.deterministic_action(s2_flat)
        q2 = self.critics(s2_flat, a2_flat)  # (E*K, N, M)
        _, q2_cvar = compute_cvar_and_trunc_q(q2, cvar_alpha=self.cvar_alpha)
        v2 = q2_cvar.reshape(e_size, k_num)

        # 2-step discounted value per member, then worst-of-3 pessimism
        ret_m = (
            (r1 - self.hazard_weight * c1)
            + self.gamma * (1.0 - d1) * (
                (r2 - self.hazard_weight * c2)
                + self.gamma * (1.0 - d2) * v2
            )
        )  # (E, K)
        worst_ret = ret_m.min(dim=0).values  # (K,)
        total_score = worst_ret - self.beta_epi * u1
        return total_score, u1

    def inspect_step(self, state, eval: bool = True) -> Tuple[np.ndarray, dict]:
        param_device = next(self.actor.parameters()).device
        s_arr = np.asarray(state, dtype=np.float32)
        if s_arr.ndim == 2:
            s_arr = s_arr[0]
        s_t = torch.from_numpy(s_arr[None, :]).to(param_device)

        with torch.no_grad():
            if eval:
                a0 = self.actor.deterministic_action(s_t)  # (1, 4)
            else:
                a0, _, _ = self.actor.sample(s_t)
            out0 = self.dynamics.forward_all(s_t, a0, update_ema=False)
            haz0 = float(out0["hazard_prob"].mean().item())
            done0 = float(out0["done_prob"].mean().item())
            u_epi0 = float(out0["u_epi"].item())
            w_rel0 = float(out0["w_rel"].item())

            hull_angle = float(s_arr[0])
            need_probe = (
                self.shield_enabled
                and eval
                and (haz0 >= self.hazard_threshold or abs(hull_angle) >= self.angle_trigger)
            )

            chosen = a0[0]
            shield_triggered = False
            score0 = 0.0
            score_chosen = 0.0

            if need_probe:
                pdirs = self.perturb_dirs.to(param_device)
                cands = torch.cat(
                    [
                        a0,
                        torch.clamp(0.70 * a0, -1.0, 1.0),
                        torch.clamp(0.85 * a0, -1.0, 1.0),
                        torch.clamp(1.10 * a0, -1.0, 1.0),
                        torch.clamp(a0 + self.perturb_scale * pdirs, -1.0, 1.0),
                    ],
                    dim=0,
                )  # (16, 4)
                scores, _ = self._score_candidates_2step(s_t, cands)
                score0 = float(scores[0].item())
                best_idx = int(torch.argmax(scores).item())
                best_score = float(scores[best_idx].item())
                if best_idx != 0 and (best_score - score0 > self.shield_margin):
                    chosen = cands[best_idx]
                    shield_triggered = True
                    score_chosen = best_score
                else:
                    score_chosen = score0

            action_np = self._rescale_action(chosen.cpu().numpy())

        telemetry = {
            "hazard_prob": round(haz0, 4),
            "done_prob": round(done0, 4),
            "u_epi": round(u_epi0, 5),
            "w_rel": round(w_rel0, 4),
            "probed": bool(need_probe),
            "shield_triggered": bool(shield_triggered),
            "score_base": round(score0, 3),
            "score_chosen": round(score_chosen, 3),
        }
        return action_np, telemetry

    def select_action(self, state, eval: bool = False) -> np.ndarray:
        state_arr = np.asarray(state, dtype=np.float32)
        if state_arr.ndim == 1:
            if (not self.shield_enabled) or (not eval):
                param_device = next(self.actor.parameters()).device
                s_t = torch.from_numpy(state_arr[None, :]).to(param_device)
                with torch.no_grad():
                    a = (
                        self.actor.deterministic_action(s_t)
                        if eval
                        else self.actor.sample(s_t)[0]
                    )
                    return self._rescale_action(a[0].cpu().numpy())
            # Zero-overhead fast path on completely upright, obstacle-free flat ground
            if (
                abs(float(state_arr[0])) < 0.16
                and abs(float(state_arr[1])) < 0.25
                and float(state_arr[16:22].min()) > 0.60
            ):
                param_device = next(self.actor.parameters()).device
                s_t = torch.from_numpy(state_arr[None, :]).to(param_device)
                with torch.no_grad():
                    a = self.actor.deterministic_action(s_t)
                    return self._rescale_action(a[0].cpu().numpy())
            action, _ = self.inspect_step(state_arr, eval=eval)
            return action
        # Batched path
        if (not self.shield_enabled) or (not eval):
            param_device = next(self.actor.parameters()).device
            s_t = torch.from_numpy(state_arr).to(param_device)
            with torch.no_grad():
                a = self.actor.deterministic_action(s_t) if eval else self.actor.sample(s_t)[0]
                return self._rescale_action(a.cpu().numpy())
        return np.stack([self.inspect_step(row, eval=eval)[0] for row in state_arr], axis=0)


class ReplayBuffer:
    """Device-resident circular replay buffer (eliminates CPU->GPU copy per batch)."""

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        capacity: int = 500_000,
        device: torch.device = torch.device("cpu"),
    ):
        self.capacity = int(capacity)
        self.device = device
        self.ptr = 0
        self.size = 0

        self.states = torch.zeros((self.capacity, state_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((self.capacity, n_actions), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((self.capacity, 1), dtype=torch.float32, device=device)
        self.next_states = torch.zeros((self.capacity, state_dim), dtype=torch.float32, device=device)
        self.dones = torch.zeros((self.capacity, 1), dtype=torch.float32, device=device)

    def add_batch(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        n = len(states)
        if n == 0:
            return
        idx = (np.arange(n) + self.ptr) % self.capacity
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.device)
        self.states[idx_t] = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        self.actions[idx_t] = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        self.rewards[idx_t, 0] = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        self.next_states[idx_t] = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        self.dones[idx_t, 0] = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
        )


class HardSeedCycleWrapper(gym.Wrapper):
    """Cycles an official BipedalWalker environment over mined hard-negative seeds."""

    def __init__(self, env: gym.Env, hard_seeds: List[int], rng_seed: int = 0):
        super().__init__(env)
        self.hard_seeds = [int(s) for s in hard_seeds]
        self._rng = np.random.default_rng(rng_seed)

    def reset(self, *, seed=None, options=None):
        chosen = int(self.hard_seeds[int(self._rng.integers(0, len(self.hard_seeds)))])
        return self.env.reset(seed=chosen, options=options)


def make_bipedal_env(
    seed: int,
    hardcore: bool = True,
    difficulty: Optional[str] = None,
    hard_seeds: Optional[List[int]] = None,
):
    def _thunk():
        if difficulty is not None:
            from terrain_env import make_custom_env
            env = make_custom_env(difficulty=difficulty)
        else:
            env = gym.make("BipedalWalker-v3", hardcore=hardcore)
        if hard_seeds:
            env = HardSeedCycleWrapper(env, hard_seeds, rng_seed=seed)
        env.action_space.seed(seed)
        return env

    return _thunk


MULTI_LANDFORM_SCHEDULE = [
    "hardcore",
    "hardcore",
    "hardcore",
    "stumps",
    "stumps",
    "stumps",
    "stairs",
    "medium",
]


class TQCTrainer:
    """Truncated Quantile Critics trainer for BipedalWalkerHardcore-v3."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

        # Probe env dimensions
        probe_env = gym.make("BipedalWalker-v3", hardcore=args.hardcore)
        self.state_dim = int(probe_env.observation_space.shape[0])
        self.n_actions = int(probe_env.action_space.shape[0])
        self.action_space_min = float(probe_env.action_space.low.min())
        self.action_space_max = float(probe_env.action_space.high.max())
        probe_env.close()

        hard_seed_list: List[int] = []
        if args.hardcore_hard_seeds and os.path.exists(args.hardcore_hard_seeds):
            with open(args.hardcore_hard_seeds, "r", encoding="utf-8") as f:
                hs_data = json.load(f)
            hard_seed_list = [int(s) for s in hs_data.get("hard_seeds", hs_data if isinstance(hs_data, list) else [])]
            print(f"[HardCurriculum] Loaded {len(hard_seed_list)} mined Hardcore failure seeds from {args.hardcore_hard_seeds}", flush=True)

        # SyncVectorEnv is >1500 SPS on Box2D without Windows multiprocessing overhead
        if args.multi_landform:
            self.worker_diffs = [
                MULTI_LANDFORM_SCHEDULE[i % len(MULTI_LANDFORM_SCHEDULE)]
                for i in range(args.num_envs)
            ]
            env_fns = [
                make_bipedal_env(args.seed + i * 100, hardcore=args.hardcore, difficulty=self.worker_diffs[i])
                for i in range(args.num_envs)
            ]
        else:
            self.worker_diffs = ["hardcore" if args.hardcore else "normal"] * args.num_envs
            env_fns = [
                make_bipedal_env(
                    args.seed + i * 100,
                    hardcore=args.hardcore,
                    hard_seeds=(hard_seed_list if (hard_seed_list and (i % 4 == 3)) else None),
                )
                for i in range(args.num_envs)
            ]
        try:
            self.envs = gym.vector.SyncVectorEnv(
                env_fns, autoreset_mode=gym.vector.AutoresetMode.NEXT_STEP
            )
            self.autoreset_mode = "next_step"
        except (AttributeError, TypeError):
            self.envs = gym.vector.SyncVectorEnv(env_fns)
            self.autoreset_mode = "legacy"

        # Unmodified raw environment for true evaluation
        self.eval_env = gym.make("BipedalWalker-v3", hardcore=args.hardcore)
        self.val_seeds = list(range(101, 101 + args.eval_episodes))
        self.extra_eval_envs = {}
        if args.multi_landform:
            from terrain_env import make_custom_env
            for d in ("stumps", "stairs", "pits", "extreme"):
                self.extra_eval_envs[d] = make_custom_env(difficulty=d)

        # Networks
        self.agent = Agent(
            state_dim=self.state_dim,
            n_actions=self.n_actions,
            hidden_dim=args.hidden_dim,
            action_space_min=self.action_space_min,
            action_space_max=self.action_space_max,
            device=str(self.device),
        )
        self.actor = self.agent.actor
        self.critics = QuantileCriticEnsemble(
            state_dim=self.state_dim,
            n_actions=self.n_actions,
            hidden_dim=args.hidden_dim,
            n_critics=args.n_critics,
            n_quantiles=args.n_quantiles,
        ).to(self.device)
        self.target_critics = copy.deepcopy(self.critics).to(self.device)
        for p in self.target_critics.parameters():
            p.requires_grad_(False)

        self.critic_params = list(self.critics.parameters())
        self.target_critic_params = list(self.target_critics.parameters())
        self.actor_params = list(self.actor.parameters())

        # Automatic entropy tuning
        self.target_entropy = -float(self.n_actions)
        self.log_alpha = torch.tensor(
            [math.log(args.init_alpha)], dtype=torch.float32, requires_grad=True, device=self.device
        )

        # Optimizers
        self.actor_optim = torch.optim.Adam(self.actor_params, lr=args.actor_lr)
        self.critic_optim = torch.optim.Adam(self.critic_params, lr=args.critic_lr)
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=args.alpha_lr)

        # Precomputed TQC quantile levels & truncation count
        self.n_quantiles = args.n_quantiles
        self.n_critics = args.n_critics
        self.top_quantiles_to_drop = args.top_quantiles_to_drop_per_net * args.n_critics
        self.n_target_quantiles = args.n_critics * args.n_quantiles - self.top_quantiles_to_drop
        self.cum_prob = (
            (torch.arange(args.n_quantiles, device=self.device, dtype=torch.float32) + 0.5)
            / float(args.n_quantiles)
        ).view(1, 1, args.n_quantiles, 1)

        # GPU-resident replay buffer (+ optional failure-window priority buffer)
        self.buffer = ReplayBuffer(
            state_dim=self.state_dim,
            n_actions=self.n_actions,
            capacity=args.buffer_size,
            device=self.device,
        )
        self.failure_buffer = (
            ReplayBuffer(
                state_dim=self.state_dim,
                n_actions=self.n_actions,
                capacity=60_000,
                device=self.device,
            )
            if args.failure_replay_ratio > 0.0
            else None
        )

        # Tracking
        self.total_steps = 0
        self.total_updates = 0
        self.session_updates = 0
        self.best_eval_reward = -1e9
        self.best_hc_reward = -1e9
        self.history: List[dict] = []

        # Optional frozen anchor Actor to prevent policy drift / catastrophic forgetting
        self.anchor_actor: Optional[nn.Module] = None
        if args.anchor_model and args.anchor_coef > 0.0 and os.path.exists(args.anchor_model):
            anc_agent = torch.load(args.anchor_model, map_location=self.device, weights_only=False)
            self.anchor_actor = copy.deepcopy(anc_agent.actor).to(self.device)
            self.anchor_actor.eval()
            for p in self.anchor_actor.parameters():
                p.requires_grad_(False)
            print(
                f"[Anchor] Loaded frozen anchor policy from {args.anchor_model} (coef={args.anchor_coef})",
                flush=True,
            )

        os.makedirs(args.log_dir, exist_ok=True)
        self.writer = SummaryWriter(args.log_dir) if SummaryWriter is not None else None

        if args.resume and os.path.exists(args.checkpoint_path):
            self.load_checkpoint(args.checkpoint_path)
        elif args.init_actor_from and os.path.exists(args.init_actor_from):
            saved_agent = torch.load(
                args.init_actor_from, map_location=self.device, weights_only=False
            )
            self.actor.load_state_dict(saved_agent.actor.state_dict())
            print(
                f"[WarmStart] Initialized Actor from {args.init_actor_from} "
                f"(fresh critics, critic_warmup_updates={args.critic_warmup_updates})",
                flush=True,
            )

    def shape_reward(
        self,
        raw_reward: float,
        next_state: Optional[np.ndarray] = None,
        action: Optional[np.ndarray] = None,
    ) -> float:
        """
        Training-only conditional reward shaping (diagnosis-driven, non-blanket):
        - On fall (<= -99): clipped fall penalty.
        - When tilting (> 0.18 rad): posture stability penalty, zero energy penalty (full recovery torque).
        - When upright & stable (|angle| < 0.16, |ang_vel| < 0.18): gentle torque-saving incentive.
        """
        if raw_reward <= -99.0:
            shaped = self.args.fall_penalty
        else:
            shaped = raw_reward
            if next_state is not None:
                hull_angle = float(next_state[0])
                hull_ang_vel = float(next_state[1])
                abs_angle = abs(hull_angle)
                if self.args.posture_shaping:
                    excess_angle = max(0.0, abs_angle - 0.18)
                    shaped -= (
                        self.args.posture_angle_coef * (excess_angle * excess_angle)
                        + self.args.posture_vel_coef * (hull_ang_vel * hull_ang_vel)
                    )
                # Diagnosis-driven asymmetric forward-faceplant prevention (targets 93.3% failure mode)
                if self.args.forward_faceplant_coef > 0.0 and hull_angle < -0.15:
                    fwd_excess = -hull_angle - 0.15
                    shaped -= self.args.forward_faceplant_coef * (fwd_excess * fwd_excess)
                if self.args.nosedive_coef > 0.0 and hull_angle < -0.08 and hull_ang_vel < -0.15:
                    nd_excess = -hull_ang_vel - 0.15
                    shaped -= self.args.nosedive_coef * (nd_excess * nd_excess)
                if (
                    self.args.energy_coef > 0.0
                    and action is not None
                    and abs_angle < 0.16
                    and abs(hull_ang_vel) < 0.18
                ):
                    shaped -= self.args.energy_coef * float(np.abs(action).mean())
        return float(shaped * self.args.reward_scale)

    def _sample_mixed_batch(self) -> Tuple[torch.Tensor, ...]:
        bs = self.args.batch_size
        if (
            self.failure_buffer is not None
            and self.args.failure_replay_ratio > 0.0
            and self.failure_buffer.size >= max(512, bs)
        ):
            n_fail = max(1, min(bs - 1, int(round(bs * self.args.failure_replay_ratio))))
            n_main = bs - n_fail
            b1 = self.buffer.sample(n_main)
            b2 = self.failure_buffer.sample(n_fail)
            return tuple(torch.cat([x, y], dim=0) for x, y in zip(b1, b2))
        return self.buffer.sample(bs)

    def update(self, return_metrics: bool = False) -> Optional[Tuple[float, float, float, float]]:
        states, actions, rewards, next_states, dones = self._sample_mixed_batch()
        alpha = self.log_alpha.exp().detach()

        # 1. Truncated distributional Bellman targets
        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_states)
            next_quantiles = self.target_critics(next_states, next_actions)
            next_quantiles = next_quantiles.reshape(self.args.batch_size, -1)
            sorted_quantiles, _ = torch.sort(next_quantiles, dim=-1)
            truncated_quantiles = sorted_quantiles[:, : self.n_target_quantiles]
            target_quantiles = rewards + self.args.gamma * (1.0 - dones) * (
                truncated_quantiles - alpha * next_log_probs
            )

        # 2. Critic update (Pairwise Quantile Huber Loss, kappa=1.0)
        current_quantiles = self.critics(states, actions)  # (B, N, M)
        pairwise_delta = (
            target_quantiles[:, None, None, :] - current_quantiles[:, :, :, None]
        )
        abs_delta = pairwise_delta.abs()
        huber_loss = torch.where(
            abs_delta > 1.0, abs_delta - 0.5, 0.5 * pairwise_delta.pow(2)
        )
        quantile_weight = (
            self.cum_prob - (pairwise_delta.detach() < 0.0).float()
        ).abs()
        critic_loss = (quantile_weight * huber_loss).mean()

        self.critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic_params, self.args.max_grad_norm)
        self.critic_optim.step()

        # 3 & 4. Actor and alpha updates (skipped during critic-only warmup)
        if self.session_updates >= self.args.critic_warmup_updates:
            for p in self.critic_params:
                p.requires_grad_(False)

            pi_actions, log_probs, pi_mean = self.actor.sample(states)
            q_pi = self.critics(states, pi_actions).mean(dim=(1, 2)).unsqueeze(-1)
            actor_loss = (alpha * log_probs - q_pi).mean()
            if self.args.caps_coef > 0.0:
                with torch.no_grad():
                    next_mean = self.actor.deterministic_action(next_states)
                mask = 1.0 - dones
                caps_loss = (
                    (pi_mean - next_mean).pow(2).mean(dim=-1, keepdim=True) * mask
                ).mean()
                actor_loss = actor_loss + self.args.caps_coef * caps_loss
            if self.anchor_actor is not None and self.args.anchor_coef > 0.0:
                with torch.no_grad():
                    anchor_mean = self.anchor_actor.deterministic_action(states)
                anchor_loss = F.mse_loss(pi_mean, anchor_mean)
                actor_loss = actor_loss + self.args.anchor_coef * anchor_loss

            self.actor_optim.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor_params, self.args.max_grad_norm)
            self.actor_optim.step()

            for p in self.critic_params:
                p.requires_grad_(True)

            alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
            self.alpha_optim.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optim.step()
        else:
            actor_loss = torch.zeros(1, device=self.device)
            log_probs = torch.zeros(1, device=self.device)

        # 5. Fused Polyak soft target update
        with torch.no_grad():
            torch._foreach_lerp_(self.target_critic_params, self.critic_params, self.args.tau)

        self.total_updates += 1
        self.session_updates += 1
        if return_metrics:
            return (
                float(critic_loss.item()),
                float(actor_loss.item()),
                float(self.log_alpha.exp().item()),
                float(-log_probs.mean().item()),
            )
        return None

    def evaluate_env(self, env: gym.Env, seeds: List[int], fresh: bool = False) -> Tuple[float, float, List[float]]:
        self.actor.eval()
        ep_rewards = []
        for s in seeds:
            cur_env = gym.make("BipedalWalker-v3", hardcore=self.args.hardcore) if fresh else env
            state, _ = cur_env.reset(seed=int(s))
            total_r = 0.0
            while True:
                action = self.agent.select_action(state, eval=True)
                state, reward, terminated, truncated, _ = cur_env.step(action)
                total_r += float(reward)
                if terminated or truncated:
                    break
            ep_rewards.append(total_r)
            if fresh:
                cur_env.close()
        self.actor.train()
        return float(np.mean(ep_rewards)), float(np.std(ep_rewards)), ep_rewards

    def evaluate(self, seeds: Optional[List[int]] = None) -> Tuple[float, float, List[float]]:
        """Deterministic evaluation on the unmodified raw environment."""
        return self.evaluate_env(self.eval_env, seeds or self.val_seeds, fresh=self.args.fresh_eval)

    def evaluate_multi_landform(self) -> Tuple[float, dict]:
        """Evaluate across official Hardcore + optional multi-landform suites."""
        hc_mean, hc_std, hc_list = self.evaluate()
        hc_pass = float(np.mean([r >= 300.0 for r in hc_list])) * 100.0
        if not self.extra_eval_envs:
            # Prioritize high Hardcore >=300 survival rate + high mean score
            sel_score = hc_mean + 4.0 * hc_pass
            return sel_score, {
                "hc_mean": hc_mean,
                "hc_std": hc_std,
                "hc_list": hc_list,
                "hc_pass": hc_pass,
                "score": hc_mean,
            }

        st_mean, _, st_list = self.evaluate_env(self.extra_eval_envs["stumps"], list(range(201, 216)))
        sr_mean, _, sr_list = self.evaluate_env(self.extra_eval_envs["stairs"], list(range(301, 306)))
        pt_mean, _, pt_list = self.evaluate_env(self.extra_eval_envs["pits"], list(range(401, 406)))
        ex_mean, _, ex_list = self.evaluate_env(self.extra_eval_envs["extreme"], list(range(501, 506)))

        st_pass = float(np.mean([r >= 300.0 for r in st_list])) * 100.0
        sp_mean = float(np.mean(sr_list + pt_list))
        extra_pass = float(np.mean([r >= 300.0 for r in (sr_list + pt_list)])) * 100.0
        # Weighted composite score: Official Hardcore (55%) + Stumps mean (25%) + Stairs/Pits (10%) + Stump >=300 pass bonus
        score = 0.55 * hc_mean + 0.25 * st_mean + 0.10 * sp_mean + 0.40 * st_pass
        return score, {
            "hc_mean": hc_mean,
            "hc_std": hc_std,
            "hc_list": hc_list,
            "hc_pass": hc_pass,
            "stump_mean": st_mean,
            "stump_pass": st_pass,
            "stairs_mean": sr_mean,
            "pits_mean": pt_mean,
            "extreme_mean": ex_mean,
            "extra_pass": extra_pass,
            "score": score,
        }

    def save_eval_model(self, save_path: str) -> None:
        """
        Save a lightweight CPU-only Agent whose pickled class path is `train.Agent`,
        ensuring universal compatibility with `from train import *; torch.load(...)`
        on both GPU and CPU-only (e.g., macOS) machines.
        """
        import train as train_module

        export_agent = train_module.Agent(
            state_dim=self.state_dim,
            n_actions=self.n_actions,
            hidden_dim=self.args.hidden_dim,
            action_space_min=self.action_space_min,
            action_space_max=self.action_space_max,
            device="cpu",
        )
        export_agent.actor.load_state_dict(
            {k: v.detach().cpu() for k, v in self.actor.state_dict().items()}
        )
        export_agent.actor.eval()

        save_dir = os.path.dirname(os.path.abspath(save_path))
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        tmp_path = save_path + ".tmp"
        torch.save(export_agent, tmp_path)
        os.replace(tmp_path, save_path)

    def save_checkpoint(self, path: str) -> None:
        ckpt = {
            "total_steps": self.total_steps,
            "total_updates": self.total_updates,
            "best_eval_reward": self.best_eval_reward,
            "actor": self.actor.state_dict(),
            "critics": self.critics.state_dict(),
            "target_critics": self.target_critics.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_optim": self.actor_optim.state_dict(),
            "critic_optim": self.critic_optim.state_dict(),
            "alpha_optim": self.alpha_optim.state_dict(),
            "history": self.history,
        }
        tmp_path = path + ".tmp"
        torch.save(ckpt, tmp_path)
        os.replace(tmp_path, path)

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.total_steps = int(ckpt["total_steps"])
        self.total_updates = int(ckpt["total_updates"])
        self.best_eval_reward = -1e9 if self.args.reset_best else float(ckpt["best_eval_reward"])
        self.actor.load_state_dict(ckpt["actor"])
        self.critics.load_state_dict(ckpt["critics"])
        self.target_critics.load_state_dict(ckpt["target_critics"])
        with torch.no_grad():
            if self.args.reset_alpha > 0:
                self.log_alpha.fill_(math.log(self.args.reset_alpha))
            else:
                self.log_alpha.copy_(ckpt["log_alpha"].to(self.device))
        if not self.args.reset_optim:
            self.actor_optim.load_state_dict(ckpt["actor_optim"])
            self.critic_optim.load_state_dict(ckpt["critic_optim"])
            self.alpha_optim.load_state_dict(ckpt["alpha_optim"])
        # Apply potentially updated CLI learning rates for fine-tuning stages
        for pg in self.actor_optim.param_groups:
            pg["lr"] = self.args.actor_lr
        for pg in self.critic_optim.param_groups:
            pg["lr"] = self.args.critic_lr
        for pg in self.alpha_optim.param_groups:
            pg["lr"] = self.args.alpha_lr
        self.history = ckpt.get("history", [])
        if self.args.init_actor_from and os.path.exists(self.args.init_actor_from):
            saved_agent = torch.load(
                self.args.init_actor_from, map_location=self.device, weights_only=False
            )
            self.actor.load_state_dict(saved_agent.actor.state_dict())
            print(f"[Resume] Initialized Actor weights from {self.args.init_actor_from}")
        print(
            f"[Resume] Loaded checkpoint from {path} at step={self.total_steps}, "
            f"best_eval={self.best_eval_reward:.2f}, lr={self.args.actor_lr:.2e}"
        )

    def save_history_json(self) -> None:
        history_path = os.path.join(self.args.log_dir, "training_history.json")
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)

    def train(self) -> None:
        print(
            f"Starting TQC training on {self.device} | envs={self.args.num_envs} "
            f"({self.autoreset_mode}) | target_steps={self.args.total_steps:,} | "
            f"batch={self.args.batch_size} | upd/step={self.args.updates_per_step} | "
            f"critics={self.n_critics}x{self.n_quantiles} (drop {self.top_quantiles_to_drop}) | "
            f"fall_penalty={self.args.fall_penalty}",
            flush=True,
        )
        start_time = time.time()
        start_steps = self.total_steps

        states, _ = self.envs.reset(seed=self.args.seed)
        ep_raw_returns = np.zeros(self.args.num_envs, dtype=np.float64)
        ep_lengths = np.zeros(self.args.num_envs, dtype=np.int64)
        prev_dones = np.zeros(self.args.num_envs, dtype=bool)
        recent_train_returns: List[float] = []
        ep_windows = [
            deque(maxlen=max(1, self.args.failure_window)) for _ in range(self.args.num_envs)
        ]

        next_eval_step = (
            (self.total_steps // self.args.eval_freq) + 1
        ) * self.args.eval_freq
        next_log_step = (
            (self.total_steps // self.args.log_freq) + 1
        ) * self.args.log_freq

        last_metrics = (0.0, 0.0, float(self.log_alpha.exp().item()), 0.0)

        try:
            while self.total_steps < self.args.total_steps:
                if (
                    self.total_steps < self.args.learning_starts
                    and not self.args.resume
                    and not self.args.init_actor_from
                ):
                    actions = np.random.uniform(
                        self.action_space_min,
                        self.action_space_max,
                        size=(self.args.num_envs, self.n_actions),
                    ).astype(np.float32)
                else:
                    obs_in = states
                    if self.args.obs_noise > 0.0:
                        noise = np.random.normal(0.0, self.args.obs_noise, size=states.shape).astype(np.float32)
                        noise[:, 8] = 0.0
                        noise[:, 13] = 0.0
                        obs_in = states + noise
                    actions = self.agent.select_action(obs_in, eval=False)

                next_states, rewards, terminateds, truncateds, infos = self.envs.step(actions)
                dones = np.logical_or(terminateds, truncateds)

                b_states, b_actions, b_rewards, b_next, b_dones = [], [], [], [], []
                for i in range(self.args.num_envs):
                    if self.autoreset_mode == "next_step":
                        if prev_dones[i]:
                            continue
                        real_next_state = next_states[i]
                    else:
                        if (
                            dones[i]
                            and "final_observation" in infos
                            and infos["final_observation"][i] is not None
                        ):
                            real_next_state = infos["final_observation"][i]
                        else:
                            real_next_state = next_states[i]

                    raw_r = float(rewards[i])
                    shaped_r = self.shape_reward(raw_r, real_next_state, actions[i])
                    # Bootstrap on time-limit truncation; only zero out on true termination
                    term_done = float(terminateds[i])
                    b_states.append(states[i])
                    b_actions.append(actions[i])
                    b_rewards.append(shaped_r)
                    b_next.append(real_next_state)
                    b_dones.append(term_done)

                    if self.failure_buffer is not None:
                        ep_windows[i].append(
                            (states[i].copy(), actions[i].copy(), shaped_r, real_next_state.copy(), term_done)
                        )

                    self.total_steps += 1
                    ep_raw_returns[i] += raw_r
                    ep_lengths[i] += 1

                    if dones[i]:
                        if self.failure_buffer is not None:
                            if terminateds[i] and len(ep_windows[i]) > 0:
                                fw = list(ep_windows[i])
                                self.failure_buffer.add_batch(
                                    np.asarray([t[0] for t in fw], dtype=np.float32),
                                    np.asarray([t[1] for t in fw], dtype=np.float32),
                                    np.asarray([t[2] for t in fw], dtype=np.float32),
                                    np.asarray([t[3] for t in fw], dtype=np.float32),
                                    np.asarray([t[4] for t in fw], dtype=np.float32),
                                )
                            ep_windows[i].clear()
                        recent_train_returns.append(float(ep_raw_returns[i]))
                        if len(recent_train_returns) > 50:
                            recent_train_returns.pop(0)
                        if self.writer is not None:
                            self.writer.add_scalar(
                                "train/episode_reward", ep_raw_returns[i], self.total_steps
                            )
                            self.writer.add_scalar(
                                "train/episode_length", ep_lengths[i], self.total_steps
                            )
                        ep_raw_returns[i] = 0.0
                        ep_lengths[i] = 0

                if b_states:
                    self.buffer.add_batch(
                        np.asarray(b_states, dtype=np.float32),
                        np.asarray(b_actions, dtype=np.float32),
                        np.asarray(b_rewards, dtype=np.float32),
                        np.asarray(b_next, dtype=np.float32),
                        np.asarray(b_dones, dtype=np.float32),
                    )

                states = next_states
                prev_dones = dones

                # Perform gradient updates (require full learning_starts buffer warmup even on resume)
                ready_to_train = self.buffer.size >= max(
                    self.args.batch_size, self.args.learning_starts
                )
                need_log = self.total_steps >= next_log_step
                if ready_to_train:
                    if self.args.lr_decay:
                        progress = min(
                            1.0,
                            max(0.0, (self.total_steps - start_steps) / max(1, self.args.total_steps - start_steps)),
                        )
                        lr_scale = 1.0 - 0.9 * progress
                        for pg in self.actor_optim.param_groups:
                            pg["lr"] = self.args.actor_lr * lr_scale
                        for pg in self.critic_optim.param_groups:
                            pg["lr"] = self.args.critic_lr * lr_scale
                    for u_idx in range(self.args.updates_per_step):
                        want_metrics = need_log and (u_idx == self.args.updates_per_step - 1)
                        res = self.update(return_metrics=want_metrics)
                        if res is not None:
                            last_metrics = res

                # Periodic console & TensorBoard logging
                if need_log:
                    elapsed = max(time.time() - start_time, 1e-6)
                    sps = (self.total_steps - start_steps) / elapsed
                    avg_train = float(np.mean(recent_train_returns)) if recent_train_returns else 0.0
                    c_loss, a_loss, alpha_val, ent = last_metrics
                    if self.writer is not None:
                        self.writer.add_scalar("losses/critic", c_loss, self.total_steps)
                        self.writer.add_scalar("losses/actor", a_loss, self.total_steps)
                        self.writer.add_scalar("losses/alpha", alpha_val, self.total_steps)
                        self.writer.add_scalar("losses/entropy", ent, self.total_steps)
                        self.writer.add_scalar("perf/sps", sps, self.total_steps)
                    print(
                        f"Step {self.total_steps:>8,}/{self.args.total_steps:,} | "
                        f"TrainAvg50: {avg_train:>7.2f} | BestVal: {self.best_eval_reward:>7.2f} | "
                        f"Alpha: {alpha_val:.4f} | CLoss: {c_loss:.3f} | SPS: {sps:.0f}",
                        flush=True,
                    )
                    next_log_step += self.args.log_freq

                # Periodic held-out multi-seed evaluation & best model checkpointing
                if self.total_steps >= next_eval_step:
                    sel_score, em = self.evaluate_multi_landform()
                    val_mean, val_std, val_list, pass_rate = (
                        em["hc_mean"],
                        em["hc_std"],
                        em["hc_list"],
                        em["hc_pass"],
                    )
                    elapsed = time.time() - start_time
                    record = {
                        "step": self.total_steps,
                        "elapsed_sec": round(elapsed, 1),
                        "val_mean": round(val_mean, 3),
                        "val_std": round(val_std, 3),
                        "val_min": round(float(np.min(val_list)), 3),
                        "val_max": round(float(np.max(val_list)), 3),
                        "pass_rate_300": round(pass_rate, 1),
                        "train_avg50": round(
                            float(np.mean(recent_train_returns)) if recent_train_returns else 0.0,
                            3,
                        ),
                    }
                    if self.extra_eval_envs:
                        record["stump_mean"] = round(em["stump_mean"], 2)
                        record["stump_pass"] = round(em["stump_pass"], 1)
                        record["extreme_mean"] = round(em["extreme_mean"], 2)
                        record["composite_score"] = round(sel_score, 2)
                    self.history.append(record)
                    self.save_history_json()

                    if self.writer is not None:
                        self.writer.add_scalar("eval/mean_reward", val_mean, self.total_steps)
                        self.writer.add_scalar("eval/std_reward", val_std, self.total_steps)
                        self.writer.add_scalar("eval/pass_rate_300", pass_rate, self.total_steps)
                        if self.extra_eval_envs:
                            self.writer.add_scalar("eval/stump_mean", em["stump_mean"], self.total_steps)
                            self.writer.add_scalar("eval/stump_pass", em["stump_pass"], self.total_steps)
                            self.writer.add_scalar("eval/extreme_mean", em["extreme_mean"], self.total_steps)

                    is_best = sel_score > self.best_eval_reward
                    if is_best:
                        self.best_eval_reward = sel_score
                        self.save_eval_model(self.args.save_path)
                    hc_best_tag = ""
                    if self.args.hc_save_path and val_mean > self.best_hc_reward:
                        self.best_hc_reward = val_mean
                        self.save_eval_model(self.args.hc_save_path)
                        hc_best_tag = " [HC BEST]"
                    if self.args.snapshot_dir:
                        os.makedirs(self.args.snapshot_dir, exist_ok=True)
                        snap_path = os.path.join(
                            self.args.snapshot_dir,
                            f"step_{self.total_steps}_p{int(round(pass_rate))}_m{int(round(val_mean))}.model",
                        )
                        self.save_eval_model(snap_path)
                    self.save_checkpoint(self.args.checkpoint_path)

                    tag = (" [NEW BEST SAVED]" if is_best else "") + hc_best_tag
                    extra_str = ""
                    if self.extra_eval_envs:
                        extra_str = (
                            f" | Stump: {em['stump_mean']:.1f} ({em['stump_pass']:.0f}%)"
                            f" | Stairs: {em['stairs_mean']:.0f} | Pits: {em['pits_mean']:.0f}"
                            f" | Ext: {em['extreme_mean']:.1f} | Comp: {sel_score:.1f}"
                        )
                    print(
                        f"==> [EVAL @ {self.total_steps:,}] "
                        f"HC: {val_mean:.2f}+/-{val_std:.1f} ({pass_rate:.1f}%)"
                        f"{extra_str}{tag}",
                        flush=True,
                    )
                    next_eval_step += self.args.eval_freq

            # Final evaluation at end of training
            sel_score, em = self.evaluate_multi_landform()
            val_mean, val_std = em["hc_mean"], em["hc_std"]
            if sel_score > self.best_eval_reward or not os.path.exists(self.args.save_path):
                self.best_eval_reward = max(self.best_eval_reward, sel_score)
                self.save_eval_model(self.args.save_path)
            self.save_checkpoint(self.args.checkpoint_path)
            self.save_history_json()
            print(
                f"Training finished in {(time.time() - start_time) / 60:.1f} min | "
                f"Final HC: {val_mean:.2f} +/- {val_std:.2f} | "
                f"Best Score: {self.best_eval_reward:.2f} | Saved: {self.args.save_path}",
                flush=True,
            )
        finally:
            self.envs.close()
            self.eval_env.close()
            for e in self.extra_eval_envs.values():
                e.close()
            if self.writer is not None:
                self.writer.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TQC (Truncated Quantile Critics) for BipedalWalkerHardcore-v3"
    )
    parser.add_argument("--total-steps", type=int, default=1_200_000, help="Total environment steps")
    parser.add_argument("--num-envs", type=int, default=8, help="Parallel environments")
    parser.add_argument("--learning-starts", type=int, default=10_000, help="Warmup random steps")
    parser.add_argument("--buffer-size", type=int, default=500_000, help="Replay buffer capacity")
    parser.add_argument("--batch-size", type=int, default=512, help="Minibatch size")
    parser.add_argument("--updates-per-step", type=int, default=2, help="Gradient updates per vectorized step")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--tau", type=float, default=0.005, help="Target network soft-update rate")
    parser.add_argument("--actor-lr", type=float, default=3e-4, help="Actor learning rate")
    parser.add_argument("--critic-lr", type=float, default=3e-4, help="Critic learning rate")
    parser.add_argument("--alpha-lr", type=float, default=3e-4, help="Entropy temperature learning rate")
    parser.add_argument("--init-alpha", type=float, default=0.2, help="Initial entropy temperature")
    parser.add_argument("--hidden-dim", type=int, default=256, help="MLP hidden dimension")
    parser.add_argument("--n-critics", type=int, default=5, help="Number of quantile critics in ensemble")
    parser.add_argument("--n-quantiles", type=int, default=25, help="Quantiles per critic")
    parser.add_argument("--top-quantiles-to-drop-per-net", type=int, default=2, help="Dropped top quantiles per critic")
    parser.add_argument("--fall-penalty", type=float, default=-5.0, help="Training-only clipped fall penalty")
    parser.add_argument("--reward-scale", type=float, default=1.0, help="Training-only reward multiplier")
    parser.add_argument("--posture-shaping", action="store_true", help="Enable training-only hull posture stability shaping")
    parser.add_argument("--posture-angle-coef", type=float, default=0.15, help="Penalty coef for excess hull tilt (>0.18 rad)")
    parser.add_argument("--posture-vel-coef", type=float, default=0.02, help="Penalty coef for hull angular velocity squared")
    parser.add_argument("--forward-faceplant-coef", type=float, default=0.0, help="Asymmetric penalty for forward pitch (hull_angle < -0.15)")
    parser.add_argument("--nosedive-coef", type=float, default=0.0, help="Asymmetric penalty for forward nose-dive (angle<-0.08 & ang_vel<-0.15)")
    parser.add_argument("--obs-noise", type=float, default=0.0, help="Training-time Gaussian sensor noise std for wide safety margin")
    parser.add_argument("--hardcore-hard-seeds", type=str, default="", help="JSON file of mined Hardcore failure seeds for 50/50 hard-negative curriculum")
    parser.add_argument("--fresh-eval", action="store_true", help="Create fresh Box2D env per validation seed to eliminate reused-env bias")
    parser.add_argument("--snapshot-dir", type=str, default="", help="Optional directory to save periodic eval snapshots for Model Soup")
    parser.add_argument("--energy-coef", type=float, default=0.0, help="Conditional torque-saving penalty when hull is upright & stable")
    parser.add_argument("--anchor-model", type=str, default="", help="Optional frozen anchor model path for mean-action regularization")
    parser.add_argument("--anchor-coef", type=float, default=0.0, help="Anchor policy MSE regularization weight")
    parser.add_argument("--failure-replay-ratio", type=float, default=0.0, help="Fraction of minibatch sampled from pre-fall failure buffer")
    parser.add_argument("--failure-window", type=int, default=50, help="Number of pre-fall steps stored per failure")
    parser.add_argument("--caps-coef", type=float, default=0.0, help="Temporal action smoothness (CAPS) loss weight")
    parser.add_argument("--max-grad-norm", type=float, default=10.0, help="Gradient clipping norm")
    parser.add_argument("--eval-freq", type=int, default=25_000, help="Validation interval (env steps)")
    parser.add_argument("--eval-episodes", type=int, default=15, help="Number of held-out validation seeds")
    parser.add_argument("--log-freq", type=int, default=10_000, help="Console/TB log interval (env steps)")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed")
    parser.add_argument("--hardcore", action="store_true", default=True, help="Use BipedalWalker hardcore mode")
    parser.add_argument("--log-dir", type=str, default="./runs/tqc", help="TensorBoard and JSON history directory")
    parser.add_argument("--save-path", type=str, default="./tqc.model", help="Best evaluation Agent save path")
    parser.add_argument("--checkpoint-path", type=str, default="./tqc_checkpoint.pt", help="Resumable checkpoint path")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint-path if it exists")
    parser.add_argument("--lr-decay", action="store_true", help="Linearly decay actor/critic LR to 10% over run")
    parser.add_argument("--reset-best", action="store_true", help="Reset best_eval_reward when resuming")
    parser.add_argument("--reset-optim", action="store_true", help="Reset Adam optimizer states on resume")
    parser.add_argument("--reset-alpha", type=float, default=0.0, help="If >0, reset entropy alpha on resume")
    parser.add_argument("--multi-landform", action="store_true", help="Train on multi-landform stump-focused curriculum")
    parser.add_argument("--hc-save-path", type=str, default="", help="Optional separate path to save pure Hardcore best model")
    parser.add_argument("--critic-warmup-updates", type=int, default=0, help="Freeze actor for first N updates to warm-start critics")
    parser.add_argument("--init-actor-from", type=str, default="", help="Optional Agent model file to warm-start actor")
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    set_global_seed(args.seed)
    trainer = TQCTrainer(args)
    trainer.train()


if __name__ == "__main__":
    main()
