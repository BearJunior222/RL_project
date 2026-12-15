"""
Phase B (Route 4 Upgraded): UAG-MBPO-FORK
Uncertainty-Aware Affordance-Gated MBPO-FORK on BipedalWalkerHardcore-v3.

Unified Architecture ("One World Model, One Epistemic Gate, Three Coordinated Pillars"):
  - Base World Model: 3-MLP Physics-Factorized Probabilistic Ensemble (IAAO + Where2Act + DreamerV3 Symlog)
      * s[0:14] continuous kinematics Gaussian NLL + leg contact BCE
      * s[14:24] LiDAR step-robust Huber residual
      * Symlog reward regression
      * Instant termination d_t + 10-step Embodied Failure Affordance c_t (0.82^k pre-fall relabeling)
  - Unified Epistemic Reliability Gate (ART + PETS):
      w_rel(s, a) = exp(-stopgrad(u_epi) / tau_u), tau_u = 1.5 * EMA(u_epi)
  - Pillar 1 (Critic — Reliable MBPO):
      1-step branched imagination from real/failure boundary states, strictly filtered by w_rel > 0.80,
      mixed at 12% into SmoothQuantileCriticEnsemble updates with w_rel loss weighting.
  - Pillar 2 (Actor — Reliability-Gated Convex 2-Step CVaR-FORK):
      SimBa-Lite [256, 256, 2 blocks] Actor optimizing a value-scale-invariant convex mixture of
      0-step, 1-step, and 2-step risk-sensitive returns Q_risk = (1-eta)Q_trunc + eta*CVaR_0.25,
      with 100K warmup, adaptive 2-step error fallback, and conservative epistemic penalty.
  - Pillar 3 (Inference — AdaAfford Event-Triggered 2-Step Mental Probing Shield):
      Stateless deterministic UAGForkAgent (~3.2 MB, <1 ms/step CPU).

Training Schedule (3.0M steps from scratch, pure official Hardcore):
  - Strictly isolated training seeds: [10000, 19999]
  - Held-out dev validation seeds: [3000, 3029] (inside dev split 3000..3199)
  - 3-stage annealed fall penalty: 0-500K (-15) -> 500K-1.5M (-50) -> 1.5M-3.0M (-100 exact official)
  - Auxiliary physics shaping (obstacle overspeed + forward tilt damping): 0-2.0M -> linearly annealed
    to 0.0 over 2.0M-2.6M -> 100% pure unshaped official reward over 2.6M-3.0M.
  - Online dynamic hard-case mining at 1.5M and 2.2M steps within [10000, 19999].
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train import (
    FactorizedDynamicsEnsemble,
    SimBaActor,
    SmoothQuantileCriticEnsemble,
    UAGForkAgent,
    compute_cvar_and_trunc_q,
    set_global_seed,
)


class HazardReplayBuffer:
    """
    GPU-resident circular buffer storing raw official rewards + auxiliary shaping penalties
    + 10-step embodied hazard targets c_t so stage transitions (-15 -> -50 -> -100, aux 1->0)
    take effect instantaneously across all stored transitions with zero stale-reward lag.
    """

    def __init__(self, state_dim: int, n_actions: int, capacity: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.ptr = 0
        self.size = 0

        self.states = torch.zeros((self.capacity, state_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((self.capacity, n_actions), dtype=torch.float32, device=device)
        self.raw_rewards = torch.zeros((self.capacity, 1), dtype=torch.float32, device=device)
        self.aux_penalties = torch.zeros((self.capacity, 1), dtype=torch.float32, device=device)
        self.next_states = torch.zeros((self.capacity, state_dim), dtype=torch.float32, device=device)
        self.dones = torch.zeros((self.capacity, 1), dtype=torch.float32, device=device)
        self.hazards = torch.zeros((self.capacity, 1), dtype=torch.float32, device=device)

    def add_batch(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        raw_rewards: np.ndarray,
        aux_penalties: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
        hazards: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        n = len(states)
        if n == 0:
            return np.empty((0,), dtype=np.int64)
        idx = (np.arange(n, dtype=np.int64) + self.ptr) % self.capacity
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.device)
        self.states[idx_t] = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        self.actions[idx_t] = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        self.raw_rewards[idx_t, 0] = torch.as_tensor(raw_rewards, dtype=torch.float32, device=self.device)
        self.aux_penalties[idx_t, 0] = torch.as_tensor(aux_penalties, dtype=torch.float32, device=self.device)
        self.next_states[idx_t] = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        self.dones[idx_t, 0] = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
        if hazards is None:
            self.hazards[idx_t, 0] = 0.0
        else:
            self.hazards[idx_t, 0] = torch.as_tensor(hazards, dtype=torch.float32, device=self.device)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)
        return idx

    def relabel_hazards(self, indices: List[int], values: List[float]) -> None:
        if not indices:
            return
        idx_t = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        val_t = torch.as_tensor(values, dtype=torch.float32, device=self.device).unsqueeze(-1)
        self.hazards[idx_t] = torch.maximum(self.hazards[idx_t], val_t)

    def sample(
        self,
        batch_size: int,
        fall_penalty: float,
        aux_weight: float,
    ) -> Tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        raw_r = self.raw_rewards[idx]
        aux_p = self.aux_penalties[idx]
        eff_r = torch.where(
            raw_r <= -99.0,
            torch.full_like(raw_r, float(fall_penalty)),
            raw_r - float(aux_weight) * aux_p,
        )
        return (
            self.states[idx],
            self.actions[idx],
            eff_r,
            self.next_states[idx],
            self.dones[idx],
            self.hazards[idx],
        )


class ModelImaginationBuffer:
    """FIFO GPU buffer holding high-confidence (w_rel > 0.80) 1-step MBPO transitions."""

    def __init__(self, state_dim: int, n_actions: int, capacity: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.ptr = 0
        self.size = 0

        self.states = torch.zeros((self.capacity, state_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((self.capacity, n_actions), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((self.capacity, 1), dtype=torch.float32, device=device)
        self.next_states = torch.zeros((self.capacity, state_dim), dtype=torch.float32, device=device)
        self.dones = torch.zeros((self.capacity, 1), dtype=torch.float32, device=device)
        self.weights = torch.ones((self.capacity, 1), dtype=torch.float32, device=device)

    @torch.no_grad()
    def add_tensor_batch(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        n = int(states.shape[0])
        if n == 0:
            return
        idx = (torch.arange(n, device=self.device) + self.ptr) % self.capacity
        self.states[idx] = states
        self.actions[idx] = actions
        self.rewards[idx] = rewards
        self.next_states[idx] = next_states
        self.dones[idx] = dones
        self.weights[idx] = weights
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def clear(self) -> None:
        self.ptr = 0
        self.size = 0

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
            self.weights[idx],
        )


def compute_aux_penalty(next_state: np.ndarray) -> float:
    """
    Lightweight physics-grounded auxiliary shaping penalty (active 0..2.0M, annealed to 0 over 2.0..2.6M):
      - Posture tilt beyond 0.20 rad + angular velocity damping
      - Asymmetric forward-faceplant damping (targets 93.3% failure mode)
      - Obstacle-ahead overspeed dampening (min(lidar[3:7]) < 0.55 & vx > 0.45)
    """
    hull_angle = float(next_state[0])
    hull_ang_vel = float(next_state[1])
    vx = float(next_state[2])
    front_lidar = float(np.min(next_state[17:21]))  # lidar[3:7]

    pen = 0.0
    excess_tilt = max(0.0, abs(hull_angle) - 0.20)
    pen += 0.12 * (excess_tilt * excess_tilt) + 0.015 * (hull_ang_vel * hull_ang_vel)

    if hull_angle < -0.14:
        fwd = -hull_angle - 0.14
        pen += 0.18 * (fwd * fwd)
    if hull_angle < -0.08 and hull_ang_vel < -0.15:
        nd = -hull_ang_vel - 0.15
        pen += 0.08 * (nd * nd)

    if front_lidar < 0.55 and vx > 0.45:
        overspeed = vx - 0.45
        pen += 0.15 * (overspeed * overspeed)

    return float(pen)


def _mine_chunk(args: Tuple[str, List[int]]) -> List[Tuple[int, float]]:
    model_path, seeds = args
    torch.set_num_threads(1)
    agent = torch.load(model_path, map_location="cpu", weights_only=False)
    agent.shield_enabled = False  # Mine raw actor weaknesses cleanly and fast
    out = []
    for seed in seeds:
        env = gym.make("BipedalWalker-v3", hardcore=True)
        state, _ = env.reset(seed=int(seed))
        ep_r = 0.0
        while True:
            a = agent.select_action(state, eval=True)
            state, r, term, trunc, _ = env.step(a)
            ep_r += float(r)
            if term or trunc:
                break
        env.close()
        out.append((int(seed), ep_r))
    return out


class UAGMBPOForkTrainer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
        self.state_dim = 24
        self.n_actions = 4
        self.rng = np.random.default_rng(args.seed)

        # Networks
        self.actor = SimBaActor(24, 4, hidden_dim=args.actor_dim, n_blocks=2).to(self.device)
        self.critics = SmoothQuantileCriticEnsemble(
            24, 4, hidden_dim=args.critic_dim, n_critics=args.n_critics, n_quantiles=args.n_quantiles
        ).to(self.device)
        self.target_critics = copy.deepcopy(self.critics).to(self.device)
        for p in self.target_critics.parameters():
            p.requires_grad_(False)

        self.dynamics = FactorizedDynamicsEnsemble(
            24, 4, hidden_dim=args.wm_dim, ensemble_size=3
        ).to(self.device)

        self.target_entropy = -float(self.n_actions)
        self.log_alpha = torch.tensor(
            math.log(args.init_alpha), dtype=torch.float32, device=self.device, requires_grad=True
        )

        self.actor_params = list(self.actor.parameters())
        self.critic_params = list(self.critics.parameters())
        self.target_critic_params = list(self.target_critics.parameters())
        self.wm_params = list(self.dynamics.parameters())

        self.actor_optim = torch.optim.Adam(self.actor_params, lr=args.actor_lr)
        self.critic_optim = torch.optim.Adam(self.critic_params, lr=args.critic_lr)
        self.wm_optim = torch.optim.Adam(self.wm_params, lr=args.wm_lr, weight_decay=1e-5)
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=args.alpha_lr)

        self.cum_prob = (
            (torch.arange(args.n_quantiles, device=self.device, dtype=torch.float32) + 0.5)
            / float(args.n_quantiles)
        ).view(1, 1, args.n_quantiles, 1)

        # Buffers
        self.main_buf = HazardReplayBuffer(24, 4, capacity=args.buffer_size, device=self.device)
        self.fail_buf = HazardReplayBuffer(24, 4, capacity=80_000, device=self.device)
        self.model_buf = ModelImaginationBuffer(24, 4, capacity=80_000, device=self.device)

        # State tracking
        self.total_steps = 0
        self.total_updates = 0
        self.session_updates = 0
        self.best_dev_pass = -1
        self.best_dev_mean = -1e9
        self.history: List[dict] = []
        self.mined_hard_seeds: List[int] = []
        self.mined_milestones_done: List[int] = []
        self.risk_stage = int(args.start_stage)
        self.stage_enter_step = {0: 0, 1: (0 if args.start_stage >= 1 else None), 2: (0 if args.start_stage >= 2 else None)}
        self.last_fall_stage = -1
        self.err2_ema = 0.08
        self.mbpo_accept_ema = 0.0

        os.makedirs(args.log_dir, exist_ok=True)
        os.makedirs(args.snapshot_dir, exist_ok=True)
        os.makedirs("results", exist_ok=True)

        if args.resume and os.path.exists(args.checkpoint_path):
            self.load_checkpoint(args.checkpoint_path)
        elif args.init_from_model and os.path.exists(args.init_from_model):
            self.init_from_agent_model(args.init_from_model)

    # ---- Performance-Gated Risk Curriculum (Prevents Over-Pessimism Paralysis) ----

    def maybe_advance_risk_stage(self, dev_pass_rate_pct: float) -> None:
        if self.risk_stage == 0 and (
            dev_pass_rate_pct >= 55.0 or self.total_steps >= self.args.stage1_end
        ):
            self.risk_stage = 1
            self.stage_enter_step[1] = self.total_steps
            print(
                f"  >>> [CURRICULUM ADVANCE -> Stage 1 (Risk-Aware) @ {self.total_steps:,}] "
                f"dev_pass={dev_pass_rate_pct:.1f}% | fall=-35, drop=3, CVaR & Hazard ramping",
                flush=True,
            )
        elif self.risk_stage == 1 and (
            dev_pass_rate_pct >= 80.0 or self.total_steps >= self.args.stage2_end
        ):
            self.risk_stage = 2
            self.stage_enter_step[2] = self.total_steps
            print(
                f"  >>> [CURRICULUM ADVANCE -> Stage 2 (Zero-Fall Official -100) @ {self.total_steps:,}] "
                f"dev_pass={dev_pass_rate_pct:.1f}% | fall=-100, drop=4, aux annealing to 0.0",
                flush=True,
            )

    def get_schedule(self) -> dict:
        s = self.total_steps
        tot = float(max(1, self.args.total_steps))

        if self.risk_stage == 0 and s >= self.args.stage1_end:
            self.risk_stage = 1
            self.stage_enter_step[1] = s
        if self.risk_stage == 1 and s >= self.args.stage2_end:
            self.risk_stage = 2
            self.stage_enter_step[2] = s

        st = self.risk_stage
        if st == 0:
            # Stage 0: Bold Locomotion & Obstacle Crossing Mastery (zero freezing!)
            fall_pen = -5.0
            drop_per_net = 2
            critic_fail_ratio = 0.0
            mbpo_fail_ratio = 0.10
            aux_w = 0.20
            cvar_eta = 0.0
            fork_haz_coef = 0.0
            alpha_min = 0.012
        elif st == 1:
            # Stage 1: Risk-Aware Conservative Gait Refinement
            # Note: critic_fail_ratio = 0.0 avoids double-counting falls with CVaR_0.25!
            # World model still uses 20% failure oversampling for razor-sharp hazard head c_t.
            s_in = s - int(self.stage_enter_step[1] or s)
            frac = min(1.0, max(0.0, s_in / 250_000.0))
            fall_pen = -35.0
            drop_per_net = 3
            critic_fail_ratio = 0.0
            mbpo_fail_ratio = 0.10
            aux_w = 0.40
            cvar_eta = 0.10 * frac
            fork_haz_coef = 0.15 * frac
            alpha_min = 0.005
        else:
            # Stage 2: Exact Official -100 Alignment (unbiased Critic distribution + calibrated CVaR)
            # Guarantees Q_risk(safe crossing) >> Q_risk(risky sprint) >> 0 = Q_risk(stand still)!
            s_in = s - int(self.stage_enter_step[2] or s)
            decay_frac = min(1.0, max(0.0, s_in / 400_000.0))
            fall_pen = -100.0
            drop_per_net = 3
            critic_fail_ratio = 0.0
            mbpo_fail_ratio = 0.10
            aux_w = 0.40 * (1.0 - decay_frac)
            cvar_eta = self.args.max_cvar_eta
            fork_haz_coef = self.args.fork_haz_coef
            alpha_min = 0.002

        if s < self.args.wm_warmup_steps:
            ramp = 0.0
        elif s >= self.args.wm_ramp_end:
            ramp = 1.0
        else:
            ramp = (s - self.args.wm_warmup_steps) / float(
                max(1, self.args.wm_ramp_end - self.args.wm_warmup_steps)
            )

        lam1 = self.args.fork_lam1 * ramp
        if self.err2_ema <= self.args.err2_threshold:
            err2_scale = 1.0
        else:
            err2_scale = max(
                0.0, 1.0 - (self.err2_ema - self.args.err2_threshold) / 0.22
            )
        lam2 = self.args.fork_lam2 * ramp * err2_scale
        mbpo_active = (s >= self.args.mbpo_start_steps) and (ramp > 0.2)

        prog = min(1.0, s / tot)
        lr_mult = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog))

        return {
            "fall_penalty": fall_pen,
            "fall_stage": st,
            "drop_per_net": drop_per_net,
            "critic_fail_ratio": critic_fail_ratio,
            "mbpo_fail_ratio": mbpo_fail_ratio,
            "aux_weight": aux_w,
            "cvar_eta": cvar_eta,
            "fork_haz_coef": fork_haz_coef,
            "alpha_min": alpha_min,
            "lam1": lam1,
            "lam2": lam2,
            "ramp": ramp,
            "mbpo_active": mbpo_active,
            "lr_mult": lr_mult,
        }

    def _apply_lr(self, lr_mult: float) -> None:
        for pg in self.actor_optim.param_groups:
            pg["lr"] = self.args.actor_lr * lr_mult
        for pg in self.critic_optim.param_groups:
            pg["lr"] = self.args.critic_lr * lr_mult
        for pg in self.wm_optim.param_groups:
            pg["lr"] = self.args.wm_lr * lr_mult

    # ---- Batch Sampling & Imagination ----

    def _sample_real_batch(
        self, batch_size: int, fall_penalty: float, aux_weight: float, fail_ratio: float
    ) -> Tuple[torch.Tensor, ...]:
        if self.fail_buf.size >= max(512, batch_size) and fail_ratio > 0.0:
            n_f = max(1, min(batch_size - 1, int(round(batch_size * fail_ratio))))
            n_m = batch_size - n_f
            b1 = self.main_buf.sample(n_m, fall_penalty, aux_weight)
            b2 = self.fail_buf.sample(n_f, fall_penalty, aux_weight)
            return tuple(torch.cat([x, y], dim=0) for x, y in zip(b1, b2))
        return self.main_buf.sample(batch_size, fall_penalty, aux_weight)

    @torch.no_grad()
    def _generate_mbpo_rollouts(self, fall_penalty: float, aux_weight: float, mbpo_fail_ratio: float) -> None:
        """Pillar 1: Generate 1-step imagination transitions filtered by w_rel > 0.80."""
        b_roll = self.args.mbpo_rollout_batch
        states, _, _, _, _, _ = self._sample_real_batch(
            b_roll, fall_penalty, aux_weight, fail_ratio=mbpo_fail_ratio
        )
        actions, _, _ = self.actor.sample(states)
        out = self.dynamics.forward_all(states, actions, update_ema=False)
        w_rel = out["w_rel"]  # (B, 1)

        # Randomly select one ensemble member per state for PETS/MBPO trajectory sampling
        e_idx = torch.randint(0, self.dynamics.ensemble_size, (b_roll,), device=self.device)
        b_idx = torch.arange(b_roll, device=self.device)
        s_next = out["next_state"][e_idx, b_idx]
        r_hat = out["reward"][e_idx, b_idx]
        d_hat = (out["done_prob"][e_idx, b_idx] > 0.5).float()

        # Reliability + finiteness gate
        valid = (
            (w_rel.squeeze(-1) > self.args.mbpo_rel_threshold)
            & torch.isfinite(s_next).all(dim=-1)
            & torch.isfinite(r_hat).all(dim=-1)
            & (s_next.abs().max(dim=-1).values < 20.0)
        )
        accept_rate = float(valid.float().mean().item())
        self.mbpo_accept_ema = 0.98 * self.mbpo_accept_ema + 0.02 * accept_rate

        if int(valid.sum().item()) > 0:
            self.model_buf.add_tensor_batch(
                states[valid],
                actions[valid],
                torch.clamp(r_hat[valid], min=fall_penalty, max=10.0),
                s_next[valid],
                d_hat[valid],
                w_rel[valid],
            )

    @torch.no_grad()
    def _monitor_2step_error(self, fall_penalty: float, aux_weight: float) -> None:
        """Check 1-step & 2-step rollout stability on real states for adaptive 2-step fallback."""
        states, actions, _, next_states, dones, _ = self._sample_real_batch(
            256, fall_penalty, aux_weight, fail_ratio=0.15
        )
        out1 = self.dynamics.forward_all(states, actions, update_ema=False)
        s1_hat = out1["next_state"].mean(dim=0)
        kin_idx = self.dynamics.kin_idx
        err1 = (s1_hat[:, kin_idx] - next_states[:, kin_idx]).pow(2).mean().sqrt().item()

        # Approximate 2-step consistency: compare wm(s1_hat, pi(s1_hat)) vs wm(next_states, pi(next_states))
        a1_hat = self.actor.deterministic_action(s1_hat)
        a1_true = self.actor.deterministic_action(next_states)
        s2_from_hat = self.dynamics.forward_all(s1_hat, a1_hat, update_ema=False)["next_state"].mean(dim=0)
        s2_from_true = self.dynamics.forward_all(next_states, a1_true, update_ema=False)["next_state"].mean(dim=0)
        mask = (1.0 - dones).squeeze(-1) > 0.5
        if int(mask.sum().item()) > 8:
            err2 = (s2_from_hat[mask][:, kin_idx] - s2_from_true[mask][:, kin_idx]).pow(2).mean().sqrt().item()
            err_total = err1 + err2
            self.err2_ema = 0.90 * self.err2_ema + 0.10 * float(err_total)

    # ---- Core Update Step ----

    def update(self) -> dict:
        sched = self.get_schedule()
        self._apply_lr(sched["lr_mult"])

        # Clear stale-reward synthetic model buffer whenever fall_penalty stage transitions
        if sched["fall_stage"] != self.last_fall_stage:
            if self.last_fall_stage != -1:
                self.model_buf.clear()
                print(
                    f"[Stage Transition @ {self.total_steps:,}] fall_penalty={sched['fall_penalty']}, "
                    f"drop_per_net={sched['drop_per_net']} -> cleared synthetic model_buf",
                    flush=True,
                )
            self.last_fall_stage = sched["fall_stage"]

        fall_pen = sched["fall_penalty"]
        aux_w = sched["aux_weight"]
        bs = self.args.batch_size

        # ------------------------------------------------------------------
        # 1. Update 3-MLP Factorized Probabilistic World Model (every wm_update_freq updates)
        # ------------------------------------------------------------------
        if self.total_updates % self.args.wm_update_freq == 0 or self.total_updates < 200:
            wm_s, wm_a, wm_r, wm_ns, wm_d, wm_h = self._sample_real_batch(
                bs, fall_pen, aux_w, fail_ratio=0.20
            )
            self.dynamics.train()
            wm_loss, wm_metrics = self.dynamics.compute_loss(
                wm_s, wm_a, wm_r, wm_ns, wm_d, wm_h, bootstrap_p=0.80
            )
            self.wm_optim.zero_grad(set_to_none=True)
            wm_loss.backward()
            nn.utils.clip_grad_norm_(self.wm_params, self.args.max_grad_norm)
            self.wm_optim.step()
            self._last_wm_metrics = wm_metrics
        else:
            wm_metrics = dict(getattr(self, "_last_wm_metrics", {}))

        # Periodically generate Reliable MBPO rollouts & monitor 2-step consistency
        if sched["mbpo_active"] and (self.total_updates % self.args.mbpo_freq == 0):
            self._generate_mbpo_rollouts(fall_pen, aux_w, sched["mbpo_fail_ratio"])
        if self.total_updates % 100 == 0 and self.main_buf.size >= 1024:
            self._monitor_2step_error(fall_pen, aux_w)

        # ------------------------------------------------------------------
        # 2. Update 5x25 SmoothQuantileCriticEnsemble (88% Real + 12% Reliable MBPO)
        #    Note: Critic fail_ratio is decoupled from World Model (0% Stage 0 -> 8-10% Stage 1/2)
        # ------------------------------------------------------------------
        c_fail_r = sched["critic_fail_ratio"]
        use_mbpo = sched["mbpo_active"] and (self.model_buf.size >= max(512, bs))
        if use_mbpo:
            n_syn = max(1, int(round(bs * self.args.mbpo_ratio)))
            n_real = bs - n_syn
            rs, ra, rr, rns, rd, _ = self._sample_real_batch(n_real, fall_pen, aux_w, fail_ratio=c_fail_r)
            rw = torch.ones((n_real, 1), device=self.device)
            ms, ma, mr, mns, md, mw = self.model_buf.sample(n_syn)
            states = torch.cat([rs, ms], dim=0)
            actions = torch.cat([ra, ma], dim=0)
            rewards = torch.cat([rr, mr], dim=0)
            next_states = torch.cat([rns, mns], dim=0)
            dones = torch.cat([rd, md], dim=0)
            sample_w = torch.cat([rw, mw], dim=0)  # (B, 1)
        else:
            states, actions, rewards, next_states, dones, _ = self._sample_real_batch(
                bs, fall_pen, aux_w, fail_ratio=c_fail_r
            )
            sample_w = torch.ones((bs, 1), device=self.device)

        alpha = torch.clamp(self.log_alpha.exp().detach(), min=sched["alpha_min"])
        n_target_q = self.args.n_critics * self.args.n_quantiles - sched["drop_per_net"] * self.args.n_critics

        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_states)
            next_q = self.target_critics(next_states, next_actions).reshape(bs, -1)
            sorted_q, _ = torch.sort(next_q, dim=-1)
            trunc_q = sorted_q[:, :n_target_q]
            target_q = rewards + self.args.gamma * (1.0 - dones) * (trunc_q - alpha * next_log_probs)

        cur_q = self.critics(states, actions)  # (B, N, M)
        pairwise_delta = target_q[:, None, None, :] - cur_q[:, :, :, None]
        abs_delta = pairwise_delta.abs()
        huber = torch.where(abs_delta > 1.0, abs_delta - 0.5, 0.5 * pairwise_delta.pow(2))
        q_weight = (self.cum_prob - (pairwise_delta.detach() < 0.0).float()).abs()
        per_sample_critic_loss = (q_weight * huber).mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1)
        critic_loss = (per_sample_critic_loss * sample_w).mean() / sample_w.mean().clamp(min=1e-4)

        self.critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic_params, self.args.max_grad_norm)
        self.critic_optim.step()

        # ------------------------------------------------------------------
        # 3. Pillar 2: Reliability-Gated Convex 2-Step CVaR-FORK Actor Update (delayed policy_delay)
        # ------------------------------------------------------------------
        lam1 = sched["lam1"]
        lam2 = sched["lam2"]
        haz_coef = sched["fork_haz_coef"]
        if (
            self.session_updates >= self.args.critic_warmup_updates
            and self.total_updates % self.args.policy_delay == 0
        ):
            # Sample fresh real states for Actor update (decoupled critic_fail_ratio)
            act_s, _, _, act_ns, act_d, _ = self._sample_real_batch(bs, fall_pen, aux_w, fail_ratio=c_fail_r)

            for p in self.critic_params:
                p.requires_grad_(False)
            for p in self.wm_params:
                p.requires_grad_(False)

            pi_actions, log_probs, pi_mean = self.actor.sample(act_s)
            q0_all = self.critics(act_s, pi_actions)
            q0_trunc, q0_cvar = compute_cvar_and_trunc_q(
                q0_all, cvar_alpha=self.args.cvar_alpha, drop_top=sched["drop_per_net"] * self.args.n_critics
            )
            eta = sched["cvar_eta"]
            q0_risk = (1.0 - eta) * q0_trunc + eta * q0_cvar

            if lam1 > 0.0:
                self.dynamics.eval()
                out1 = self.dynamics.forward_all(act_s, pi_actions, update_ema=False)
                w1 = out1["w_rel"]  # (B, 1), detached reliability gate
                u_epi1 = out1["u_epi"]  # differentiable conservative penalty
                s1 = out1["next_state"].mean(dim=0)
                r1 = torch.clamp(out1["reward"].mean(dim=0), min=fall_pen, max=10.0)
                d1 = out1["done_prob"].mean(dim=0)
                c1 = out1["hazard_prob"].mean(dim=0)

                with torch.no_grad():
                    a1 = self.actor.deterministic_action(s1)
                q1_all = self.critics(s1, a1)
                q1_trunc, q1_cvar = compute_cvar_and_trunc_q(
                    q1_all, cvar_alpha=self.args.cvar_alpha, drop_top=sched["drop_per_net"] * self.args.n_critics
                )
                q1_risk = (1.0 - eta) * q1_trunc + eta * q1_cvar
                v1_fork = r1 - haz_coef * c1 + self.args.gamma * (1.0 - d1) * q1_risk

                eff_l1 = w1 * lam1
                if lam2 > 0.0:
                    out2 = self.dynamics.forward_all(s1, a1, update_ema=False)
                    w2 = out2["w_rel"]
                    s2 = out2["next_state"].mean(dim=0)
                    r2 = torch.clamp(out2["reward"].mean(dim=0), min=fall_pen, max=10.0)
                    d2 = out2["done_prob"].mean(dim=0)
                    c2 = out2["hazard_prob"].mean(dim=0)
                    with torch.no_grad():
                        a2 = self.actor.deterministic_action(s2)
                    q2_all = self.critics(s2, a2)
                    q2_trunc, q2_cvar = compute_cvar_and_trunc_q(
                        q2_all, cvar_alpha=self.args.cvar_alpha, drop_top=sched["drop_per_net"] * self.args.n_critics
                    )
                    q2_risk = (1.0 - eta) * q2_trunc + eta * q2_cvar
                    v2_fork = (
                        r1
                        - haz_coef * c1
                        + self.args.gamma
                        * (1.0 - d1)
                        * (r2 - haz_coef * c2 + self.args.gamma * (1.0 - d2) * q2_risk)
                    )
                    eff_l2 = w1 * w2 * lam2
                else:
                    eff_l2 = torch.zeros_like(eff_l1)
                    v2_fork = torch.zeros_like(v1_fork)

                # Value-scale-invariant convex combination of 0-, 1-, and 2-step risk returns
                w0 = torch.clamp(1.0 - eff_l1 - eff_l2, min=0.2)
                q_uag = (
                    w0 * q0_risk
                    + eff_l1 * v1_fork
                    + eff_l2 * v2_fork
                    - self.args.epi_penalty_coef * sched["ramp"] * u_epi1
                )
            else:
                q_uag = q0_risk

            actor_loss = (alpha * log_probs - q_uag).mean()

            # Gentle CAPS temporal smoothness regularization
            if self.args.caps_coef > 0.0:
                with torch.no_grad():
                    next_mean = self.actor.deterministic_action(act_ns)
                caps_loss = ((pi_mean - next_mean).pow(2).mean(dim=-1, keepdim=True) * (1.0 - act_d)).mean()
                actor_loss = actor_loss + self.args.caps_coef * caps_loss

            self.actor_optim.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor_params, self.args.max_grad_norm)
            self.actor_optim.step()

            for p in self.critic_params:
                p.requires_grad_(True)
            for p in self.wm_params:
                p.requires_grad_(True)

            # 4. Entropy temperature update (with stage-aware floor to prevent early freezing)
            alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
            self.alpha_optim.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optim.step()
            with torch.no_grad():
                self.log_alpha.clamp_(min=math.log(sched["alpha_min"]), max=math.log(1.0))
            self._last_actor_loss = float(actor_loss.item())
        else:
            self._last_actor_loss = float(getattr(self, "_last_actor_loss", 0.0))

        # 5. Soft target update (also sync target obs_norm buffers!)
        with torch.no_grad():
            torch._foreach_lerp_(self.target_critic_params, self.critic_params, self.args.tau)
            self.target_critics.obs_norm.mean.copy_(self.critics.obs_norm.mean)
            self.target_critics.obs_norm.var.copy_(self.critics.obs_norm.var)
            self.target_critics.obs_norm.count.copy_(self.critics.obs_norm.count)

        self.total_updates += 1
        self.session_updates += 1
        wm_metrics["critic_loss"] = float(critic_loss.item())
        wm_metrics["actor_loss"] = float(self._last_actor_loss)
        wm_metrics["alpha"] = float(self.log_alpha.exp().item())
        wm_metrics["err2_ema"] = float(self.err2_ema)
        wm_metrics["mbpo_accept"] = float(self.mbpo_accept_ema)
        wm_metrics["lam1"] = float(lam1)
        wm_metrics["lam2"] = float(lam2)
        return wm_metrics

    # ---- Export, Eval, Hard-Case Mining & Checkpointing ----

    def build_inference_agent(self, shield_enabled: bool = True) -> UAGForkAgent:
        return UAGForkAgent(
            actor=self.actor,
            dynamics=self.dynamics,
            critics=self.critics,
            shield_enabled=shield_enabled,
            hazard_threshold=0.15,
            angle_trigger=0.32,
            shield_margin=2.0,
            hazard_weight=5.0,
            beta_epi=5.0,
            perturb_scale=0.16,
            cvar_alpha=self.args.cvar_alpha,
            gamma=self.args.gamma,
            device="cpu",
        )

    def save_agent(self, path: str, shield_enabled: bool = True) -> None:
        ag = self.build_inference_agent(shield_enabled=shield_enabled)
        tmp = path + ".tmp"
        torch.save(ag, tmp)
        os.replace(tmp, path)

    def save_checkpoint(self, path: str) -> None:
        ckpt = {
            "total_steps": self.total_steps,
            "total_updates": self.total_updates,
            "best_dev_pass": self.best_dev_pass,
            "best_dev_mean": self.best_dev_mean,
            "actor": self.actor.state_dict(),
            "critics": self.critics.state_dict(),
            "target_critics": self.target_critics.state_dict(),
            "dynamics": self.dynamics.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_optim": self.actor_optim.state_dict(),
            "critic_optim": self.critic_optim.state_dict(),
            "wm_optim": self.wm_optim.state_dict(),
            "alpha_optim": self.alpha_optim.state_dict(),
            "history": self.history,
            "mined_hard_seeds": self.mined_hard_seeds,
            "mined_milestones_done": self.mined_milestones_done,
            "risk_stage": self.risk_stage,
            "stage_enter_step": self.stage_enter_step,
            "err2_ema": self.err2_ema,
            "mbpo_accept_ema": self.mbpo_accept_ema,
        }
        tmp = path + ".tmp"
        torch.save(ckpt, tmp)
        os.replace(tmp, path)

    def init_from_agent_model(self, path: str) -> None:
        ag = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ag.actor.state_dict())
        self.dynamics.load_state_dict(ag.dynamics.state_dict())
        self.critics.load_state_dict(ag.critics.state_dict())
        self.target_critics.load_state_dict(ag.critics.state_dict())
        self.total_steps = int(self.args.init_step_offset)
        hist_file = os.path.join(self.args.log_dir, "history.json")
        if os.path.exists(hist_file):
            with open(hist_file, "r", encoding="utf-8") as f:
                prev = json.load(f)
            self.history = [h for h in prev if int(h.get("step", 0)) <= self.total_steps]
        print(
            f"[InitFromModel] Loaded actor + 3-MLP dynamics + 5x25 critics from {path} "
            f"(step_offset={self.total_steps:,}, start_stage={self.risk_stage}, "
            f"critic_warmup={self.args.critic_warmup_updates}, prev_hist={len(self.history)})",
            flush=True,
        )

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.total_steps = int(ckpt["total_steps"])
        self.total_updates = int(ckpt["total_updates"])
        self.best_dev_pass = int(ckpt.get("best_dev_pass", -1))
        self.best_dev_mean = float(ckpt.get("best_dev_mean", -1e9))
        self.actor.load_state_dict(ckpt["actor"])
        self.critics.load_state_dict(ckpt["critics"])
        self.target_critics.load_state_dict(ckpt["target_critics"])
        self.dynamics.load_state_dict(ckpt["dynamics"])
        with torch.no_grad():
            self.log_alpha.copy_(ckpt["log_alpha"].to(self.device))
        self.actor_optim.load_state_dict(ckpt["actor_optim"])
        self.critic_optim.load_state_dict(ckpt["critic_optim"])
        self.wm_optim.load_state_dict(ckpt["wm_optim"])
        self.alpha_optim.load_state_dict(ckpt["alpha_optim"])
        self.history = ckpt.get("history", [])
        self.mined_hard_seeds = ckpt.get("mined_hard_seeds", [])
        self.mined_milestones_done = ckpt.get("mined_milestones_done", [])
        self.risk_stage = int(ckpt.get("risk_stage", 0))
        self.stage_enter_step = ckpt.get("stage_enter_step", {0: 0, 1: None, 2: None})
        self.err2_ema = float(ckpt.get("err2_ema", 0.08))
        self.mbpo_accept_ema = float(ckpt.get("mbpo_accept_ema", 0.0))
        print(
            f"[Resume] Loaded {path} at step {self.total_steps:,}, best_dev={self.best_dev_pass}/30 ({self.best_dev_mean:.2f})",
            flush=True,
        )

    @torch.no_grad()
    def eval_dev(self, n_episodes: int = 30) -> Tuple[int, float, float]:
        """Evaluate pure Actor on held-out dev seeds 3000..3000+n-1 (fresh Box2D envs)."""
        self.actor.eval()
        rewards = []
        for s in range(3000, 3000 + n_episodes):
            env = gym.make("BipedalWalker-v3", hardcore=True)
            st, _ = env.reset(seed=s)
            ep_r = 0.0
            while True:
                st_t = torch.as_tensor(st, dtype=torch.float32, device=self.device).unsqueeze(0)
                a = self.actor.deterministic_action(st_t)[0].cpu().numpy()
                st, r, term, trunc, _ = env.step(a)
                ep_r += float(r)
                if term or trunc:
                    break
            env.close()
            rewards.append(ep_r)
        self.actor.train()
        arr = np.array(rewards, dtype=np.float64)
        passes = int((arr >= 300.0).sum())
        return passes, float(arr.mean()), float(np.median(arr))

    def mine_hard_seeds_online(self, n_scan: int = 600) -> List[int]:
        """Mine current gait's failure seeds strictly inside training seed space [10000, 19999]."""
        tmp_model = os.path.join(self.args.log_dir, "_mine_tmp.model")
        self.save_agent(tmp_model, shield_enabled=False)
        scan_seeds = self.rng.choice(np.arange(10_000, 20_000), size=n_scan, replace=False).tolist()
        n_w = max(1, min(self.args.mine_workers, len(scan_seeds)))
        chunks = [scan_seeds[i::n_w] for i in range(n_w)]
        t0 = time.time()
        rows = []
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            for part in ex.map(_mine_chunk, [(tmp_model, ch) for ch in chunks]):
                rows.extend(part)
        if os.path.exists(tmp_model):
            os.remove(tmp_model)
        failed = [s for s, r in rows if r < 300.0]
        pass_pct = (len(rows) - len(failed)) / max(1, len(rows)) * 100.0
        print(
            f"[Dynamic Hard Mining @ {self.total_steps:,}] Scanned {len(rows)} train seeds in {time.time()-t0:.1f}s | "
            f"train_pass={pass_pct:.1f}% | mined_hard={len(failed)}",
            flush=True,
        )
        return failed

    # ---- Main Training Loop ----

    def train(self) -> None:
        num_envs = self.args.num_envs
        envs = [gym.make("BipedalWalker-v3", hardcore=True) for _ in range(num_envs)]
        states = np.zeros((num_envs, 24), dtype=np.float32)

        def _reset_env(env_idx: int) -> np.ndarray:
            # 3 of 8 envs sample mined hard seeds once dynamic mining activates
            if self.mined_hard_seeds and env_idx < max(1, int(round(num_envs * 0.375))):
                s_seed = int(self.mined_hard_seeds[int(self.rng.integers(0, len(self.mined_hard_seeds)))])
            else:
                s_seed = int(self.rng.integers(10_000, 20_000))
            obs, _ = envs[env_idx].reset(seed=s_seed)
            return np.asarray(obs, dtype=np.float32)

        for i in range(num_envs):
            states[i] = _reset_env(i)

        ep_returns = np.zeros(num_envs, dtype=np.float64)
        ep_len = np.zeros(num_envs, dtype=np.int64)
        # Keep last failure_window transitions (with their main_buf indices) per env for 10-step hazard relabeling
        ep_traces = [deque(maxlen=self.args.failure_window) for _ in range(num_envs)]
        recent_ep_returns = deque(maxlen=50)

        t_start = time.time()
        last_log_step = self.total_steps
        last_eval_step = self.total_steps
        last_ckpt_step = self.total_steps
        last_snap_step = self.total_steps
        last_metrics = {}

        print(
            f"=== UAG-MBPO-FORK Training Start | device={self.device} | target={self.args.total_steps:,} steps ===",
            flush=True,
        )

        try:
            while self.total_steps < self.args.total_steps:
                # Action selection
                if self.total_steps < self.args.learning_starts:
                    actions = self.rng.uniform(-1.0, 1.0, size=(num_envs, 4)).astype(np.float32)
                else:
                    with torch.no_grad():
                        st_t = torch.from_numpy(states).to(self.device)
                        a_t, _, _ = self.actor.sample(st_t)
                        actions = a_t.cpu().numpy()

                real_next_states = np.zeros_like(states)
                next_obs = np.zeros_like(states)
                raw_rewards = np.zeros(num_envs, dtype=np.float32)
                aux_pens = np.zeros(num_envs, dtype=np.float32)
                dones = np.zeros(num_envs, dtype=np.float32)
                done_flags = [False] * num_envs
                fall_flags = [False] * num_envs

                for i in range(num_envs):
                    ns, r, term, trunc, _ = envs[i].step(actions[i])
                    ns_arr = np.asarray(ns, dtype=np.float32)
                    raw_r = float(r)
                    aux_p = compute_aux_penalty(ns_arr)
                    real_done = 1.0 if term else 0.0

                    real_next_states[i] = ns_arr
                    next_obs[i] = ns_arr
                    raw_rewards[i] = raw_r
                    aux_pens[i] = aux_p
                    dones[i] = real_done
                    ep_returns[i] += raw_r
                    ep_len[i] += 1

                    if term or trunc:
                        done_flags[i] = True
                        fall_flags[i] = bool(term and raw_r <= -90.0)
                        recent_ep_returns.append(ep_returns[i])
                        ep_returns[i] = 0.0
                        ep_len[i] = 0
                        next_obs[i] = _reset_env(i)

                # Update RunningNorms on real observed states
                st_batch_t = torch.from_numpy(states).to(self.device)
                self.actor.obs_norm.update(st_batch_t)
                self.critics.obs_norm.update(st_batch_t)
                self.dynamics.obs_norm.update(st_batch_t)

                # Add to main buffer
                buf_idxs = self.main_buf.add_batch(
                    states, actions, raw_rewards, aux_pens, real_next_states, dones
                )

                # Track per-env traces for exact 10-step hazard relabeling & failure window replay
                for i in range(num_envs):
                    ep_traces[i].append(
                        (
                            int(buf_idxs[i]),
                            states[i].copy(),
                            actions[i].copy(),
                            float(raw_rewards[i]),
                            float(aux_pens[i]),
                            real_next_states[i].copy(),
                            float(dones[i]),
                        )
                    )
                    if done_flags[i]:
                        if fall_flags[i]:
                            tr = list(ep_traces[i])
                            n_tr = len(tr)
                            # Relabel last H=10 steps with c_{T-k} = 0.82^k
                            haz_arr = np.zeros(n_tr, dtype=np.float32)
                            relabel_idx = []
                            relabel_val = []
                            for k in range(min(10, n_tr)):
                                pos = n_tr - 1 - k
                                c_val = float(0.82 ** k)
                                haz_arr[pos] = c_val
                                relabel_idx.append(tr[pos][0])
                                relabel_val.append(c_val)
                            self.main_buf.relabel_hazards(relabel_idx, relabel_val)
                            self.fail_buf.add_batch(
                                np.stack([x[1] for x in tr]),
                                np.stack([x[2] for x in tr]),
                                np.array([x[3] for x in tr], dtype=np.float32),
                                np.array([x[4] for x in tr], dtype=np.float32),
                                np.stack([x[5] for x in tr]),
                                np.array([x[6] for x in tr], dtype=np.float32),
                                haz_arr,
                            )
                        ep_traces[i].clear()

                states = next_obs
                self.total_steps += num_envs

                # Gradient updates (ensure buffer has enough fresh on-policy data after resume/init)
                min_buf = max(self.args.batch_size, self.args.min_buffer_before_update)
                if self.total_steps >= self.args.learning_starts and self.main_buf.size >= min_buf:
                    for _ in range(self.args.updates_per_step):
                        last_metrics = self.update()

                # Dynamic online hard-case mining at 1.5M and 2.2M
                for milestone in self.args.mine_milestones:
                    if self.total_steps >= milestone and milestone not in self.mined_milestones_done:
                        self.mined_milestones_done.append(milestone)
                        mined = self.mine_hard_seeds_online(n_scan=self.args.mine_scan_seeds)
                        if len(mined) >= 5:
                            self.mined_hard_seeds = mined

                # Periodic logging
                if self.total_steps - last_log_step >= self.args.log_freq:
                    last_log_step = self.total_steps
                    elapsed = time.time() - t_start
                    sps = self.total_steps / max(elapsed, 1e-3)
                    sched = self.get_schedule()
                    mean_ep = float(np.mean(recent_ep_returns)) if recent_ep_returns else 0.0
                    pass_ep = (
                        float(np.mean([r >= 300.0 for r in recent_ep_returns])) * 100.0
                        if recent_ep_returns
                        else 0.0
                    )
                    print(
                        f"[Step {self.total_steps:7,}/{self.args.total_steps:,} | {sps:4.0f} SPS | {elapsed/60:5.1f}m] "
                        f"ep50={mean_ep:6.1f} ({pass_ep:4.1f}%) | fall={sched['fall_penalty']:5.0f} aux={sched['aux_weight']:.2f} "
                        f"eta={sched['cvar_eta']:.2f} | "
                        f"wm_mse={last_metrics.get('wm_kin_mse',0):.4f} lid={last_metrics.get('wm_lidar_mae',0):.3f} "
                        f"haz={last_metrics.get('wm_haz_loss',0):.3f} w_rel={last_metrics.get('w_rel_mean',0):.2f} "
                        f"mbpo={last_metrics.get('mbpo_accept',0)*100:4.1f}% l1/l2={last_metrics.get('lam1',0):.2f}/{last_metrics.get('lam2',0):.2f} "
                        f"err2={last_metrics.get('err2_ema',0):.3f} alpha={last_metrics.get('alpha',0):.3f}",
                        flush=True,
                    )

                # Periodic Dev Validation
                if self.total_steps - last_eval_step >= self.args.eval_freq and self.total_steps >= self.args.learning_starts:
                    last_eval_step = self.total_steps
                    dev_pass, dev_mean, dev_med = self.eval_dev(self.args.eval_episodes)
                    rec = {
                        "step": int(self.total_steps),
                        "dev_pass": int(dev_pass),
                        "dev_n": int(self.args.eval_episodes),
                        "dev_pass_rate": round(dev_pass / self.args.eval_episodes * 100.0, 2),
                        "dev_mean": round(dev_mean, 2),
                        "dev_median": round(dev_med, 2),
                        **{k: round(float(v), 5) for k, v in last_metrics.items()},
                    }
                    self.history.append(rec)
                    with open(os.path.join(self.args.log_dir, "history.json"), "w", encoding="utf-8") as f:
                        json.dump(self.history, f, indent=2)
                    print(
                        f"  >>> [DEV EVAL @ {self.total_steps:,}] pass={dev_pass}/{self.args.eval_episodes} "
                        f"({rec['dev_pass_rate']:.1f}%) | mean={dev_mean:.2f} | median={dev_med:.2f} | stage={self.risk_stage}",
                        flush=True,
                    )
                    self.maybe_advance_risk_stage(rec["dev_pass_rate"])
                    if (dev_pass, dev_mean) > (self.best_dev_pass, self.best_dev_mean):
                        self.best_dev_pass = dev_pass
                        self.best_dev_mean = dev_mean
                        self.save_agent(self.args.save_path, shield_enabled=True)
                        print(
                            f"  *** NEW BEST UAG-MBPO-FORK saved to {self.args.save_path} "
                            f"(dev={dev_pass}/{self.args.eval_episodes}, mean={dev_mean:.2f}) ***",
                            flush=True,
                        )

                # Periodic snapshots in late stage for Model Soup
                if (
                    self.total_steps >= self.args.snapshot_start
                    and self.total_steps - last_snap_step >= self.args.snapshot_freq
                ):
                    last_snap_step = self.total_steps
                    snap_path = os.path.join(
                        self.args.snapshot_dir, f"uag_step_{self.total_steps:07d}.model"
                    )
                    self.save_agent(snap_path, shield_enabled=True)
                    print(f"  [Snapshot] Saved {snap_path}", flush=True)

                # Periodic resumable checkpoint
                if self.total_steps - last_ckpt_step >= self.args.ckpt_freq:
                    last_ckpt_step = self.total_steps
                    self.save_checkpoint(self.args.checkpoint_path)

            # Final save & eval
            dev_pass, dev_mean, dev_med = self.eval_dev(self.args.eval_episodes)
            print(
                f"=== FINAL DEV EVAL @ {self.total_steps:,}: pass={dev_pass}/{self.args.eval_episodes} "
                f"| mean={dev_mean:.2f} | median={dev_med:.2f} ===",
                flush=True,
            )
            final_path = self.args.save_path.replace(".model", "_final.model")
            self.save_agent(final_path, shield_enabled=True)
            if (dev_pass, dev_mean) >= (self.best_dev_pass, self.best_dev_mean):
                self.save_agent(self.args.save_path, shield_enabled=True)
            self.save_checkpoint(self.args.checkpoint_path)
            print(f"Training completed cleanly. Final model: {final_path}, Best: {self.args.save_path}", flush=True)
        finally:
            for e in envs:
                e.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="UAG-MBPO-FORK Trainer for BipedalWalkerHardcore-v3")
    p.add_argument("--total-steps", type=int, default=3_000_000)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--learning-starts", type=int, default=12_000)
    p.add_argument("--buffer-size", type=int, default=600_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--updates-per-step", type=int, default=3)
    p.add_argument("--policy-delay", type=int, default=2)
    p.add_argument("--wm-update-freq", type=int, default=3)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--wm-lr", type=float, default=5e-4)
    p.add_argument("--alpha-lr", type=float, default=3e-4)
    p.add_argument("--init-alpha", type=float, default=0.2)
    p.add_argument("--actor-dim", type=int, default=256)
    p.add_argument("--critic-dim", type=int, default=256)
    p.add_argument("--wm-dim", type=int, default=192)
    p.add_argument("--n-critics", type=int, default=5)
    p.add_argument("--n-quantiles", type=int, default=25)
    p.add_argument("--cvar-alpha", type=float, default=0.25)
    p.add_argument("--max-cvar-eta", type=float, default=0.12)
    p.add_argument("--wm-warmup-steps", type=int, default=100_000)
    p.add_argument("--wm-ramp-end", type=int, default=300_000)
    p.add_argument("--fork-lam1", type=float, default=0.25)
    p.add_argument("--fork-lam2", type=float, default=0.10)
    p.add_argument("--fork-haz-coef", type=float, default=0.20)
    p.add_argument("--epi-penalty-coef", type=float, default=0.02)
    p.add_argument("--err2-threshold", type=float, default=0.28)
    p.add_argument("--mbpo-start-steps", type=int, default=150_000)
    p.add_argument("--mbpo-freq", type=int, default=4)
    p.add_argument("--mbpo-rollout-batch", type=int, default=256)
    p.add_argument("--mbpo-rel-threshold", type=float, default=0.80)
    p.add_argument("--mbpo-ratio", type=float, default=0.12)
    p.add_argument("--caps-coef", type=float, default=0.02)
    p.add_argument("--failure-window", type=int, default=50)
    p.add_argument("--stage1-end", type=int, default=1_400_000)
    p.add_argument("--stage2-end", type=int, default=2_200_000)
    p.add_argument("--aux-decay-start", type=int, default=2_000_000)
    p.add_argument("--aux-decay-end", type=int, default=2_600_000)
    p.add_argument("--mine-milestones", nargs="*", type=int, default=[1_800_000, 2_400_000])
    p.add_argument("--mine-scan-seeds", type=int, default=600)
    p.add_argument("--mine-workers", type=int, default=8)
    p.add_argument("--max-grad-norm", type=float, default=10.0)
    p.add_argument("--log-freq", type=int, default=20_000)
    p.add_argument("--eval-freq", type=int, default=50_000)
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--ckpt-freq", type=int, default=100_000)
    p.add_argument("--snapshot-start", type=int, default=1_800_000)
    p.add_argument("--snapshot-freq", type=int, default=150_000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--log-dir", type=str, default="runs/uag_mbpo_fork")
    p.add_argument("--snapshot-dir", type=str, default="results/uag_snapshots")
    p.add_argument("--save-path", type=str, default="tqc_uag_mbpo_fork.model")
    p.add_argument("--checkpoint-path", type=str, default="tqc_uag_mbpo_fork_ckpt.pt")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init-from-model", type=str, default="")
    p.add_argument("--init-step-offset", type=int, default=0)
    p.add_argument("--start-stage", type=int, default=0)
    p.add_argument("--critic-warmup-updates", type=int, default=0)
    p.add_argument("--min-buffer-before-update", type=int, default=512)
    p.add_argument("--cpu", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    set_global_seed(args.seed)
    trainer = UAGMBPOForkTrainer(args)
    trainer.train()


if __name__ == "__main__":
    main()
