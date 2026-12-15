"""
Multi-Terrain Smooth Physics Expert + Zero-Conflict High-Capacity BC & DART/DAgger Pipeline.

Fixes the two root causes that limited previous Stage-8 BC:
  1) Eliminates terrain label conflict: a single C-infinity smooth physics expert
     (`SmoothPhysicsExpert`) is jointly optimized via 8-core parallel fresh-env CEM
     across BOTH Hardcore AND 22-Stump maps, so every terrain shares one consistent,
     low-torque, pitch-stabilized policy manifold.
  2) Eliminates knife-edge Box2D sensitivity & capacity bottlenecks: upgrades the
     student Actor to `hidden_dim=384` (compatible with zero-arg `torch.load` in
     `train.py` with no code changes), trains with multi-terrain passing demos
     (same-gait sibling fallbacks only when primary trips), and runs 3 rounds of
     noise-injected DART/DAgger with strict fresh-env validation.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from terrain_env import DIFFICULTY_PRESETS, get_episode_outcome, make_custom_env
from train import *  # noqa: F401, F403
import train as train_module


# ---------------------------------------------------------------------------
# Smooth C-infinity Physics Expert (zero hard-threshold discontinuity)
# ---------------------------------------------------------------------------

class SmoothPhysicsExpert:
    """
    14-parameter smooth physics modulation & pitch PD controller wrapping a base Agent.

    Parameters theta (14 floats):
      0..3  : cruising torque scales for [hip1, knee1, hip2, knee2] (clear & upright)
      4..7  : obstacle torque scales for [hip1, knee1, hip2, knee2] (obstacle or tilted)
      8     : hull pitch proportional gain kp (applied to both hips)
      9     : hull pitch derivative gain kd (applied to both hips)
      10    : lidar obstacle detection center threshold (lidar[3..6])
      11    : upright tilt center threshold (rad)
      12    : smooth gate temperature for lidar/tilt sigmoid (higher = smoother)
      13    : knee clearance bias during obstacle approach (applied to both knees)
    """

    DEFAULT_THETA = np.array(
        [0.93, 0.80, 0.85, 0.86, 1.01, 1.00, 0.99, 1.00, 0.10, 0.04, 0.44, 0.24, 0.06, 0.00],
        dtype=np.float32,
    )
    LOW = np.array(
        [0.65, 0.55, 0.65, 0.55, 0.85, 0.85, 0.85, 0.85, -0.25, -0.25, 0.22, 0.12, 0.02, -0.15],
        dtype=np.float32,
    )
    HIGH = np.array(
        [1.04, 1.04, 1.04, 1.04, 1.12, 1.12, 1.12, 1.12, 0.30, 0.25, 0.60, 0.42, 0.14, 0.15],
        dtype=np.float32,
    )

    def __init__(self, base_agent: Any, theta: Optional[np.ndarray] = None):
        self.base_agent = base_agent
        self.theta = (
            np.clip(np.asarray(theta, dtype=np.float32), self.LOW, self.HIGH)
            if theta is not None
            else self.DEFAULT_THETA.copy()
        )

    def select_action(self, state: np.ndarray, eval: bool = True) -> np.ndarray:
        a = self.base_agent.select_action(state, eval=eval).astype(np.float32).copy()
        hull_angle = float(state[0])
        hull_vel = float(state[1])
        lidar_min = float(np.min(state[17:21]))  # lidar[3:7]

        lidar_thr = float(self.theta[10])
        upright_thr = float(self.theta[11])
        temp = max(float(self.theta[12]), 0.015)

        # Smooth sigmoid gates in (0, 1): 1 when obstacle close or hull tilted
        z_obs = np.clip((lidar_thr - lidar_min) / temp, -20.0, 20.0)
        z_tilt = np.clip((abs(hull_angle) - upright_thr) / temp, -20.0, 20.0)
        g_obs = 1.0 / (1.0 + np.exp(-z_obs))
        g_tilt = 1.0 / (1.0 + np.exp(-z_tilt))
        gate = float(1.0 - (1.0 - g_obs) * (1.0 - g_tilt))

        scales = (1.0 - gate) * self.theta[0:4] + gate * self.theta[4:8]
        a = a * scales

        kp, kd = float(self.theta[8]), float(self.theta[9])
        pd_hip = -kp * hull_angle - kd * hull_vel
        a[0] += pd_hip
        a[2] += pd_hip

        knee_bias = float(self.theta[13]) * float(g_obs)
        a[1] += knee_bias
        a[3] += knee_bias
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def batch_select_action(self, states: np.ndarray) -> np.ndarray:
        """Vectorized teacher query for ultra-fast DAgger labeling."""
        a = self.base_agent.select_action(states, eval=True).astype(np.float32).copy()
        hull_angle = states[:, 0]
        hull_vel = states[:, 1]
        lidar_min = np.min(states[:, 17:21], axis=1)

        lidar_thr = float(self.theta[10])
        upright_thr = float(self.theta[11])
        temp = max(float(self.theta[12]), 0.015)

        z_obs = np.clip((lidar_thr - lidar_min) / temp, -20.0, 20.0)
        z_tilt = np.clip((np.abs(hull_angle) - upright_thr) / temp, -20.0, 20.0)
        g_obs = 1.0 / (1.0 + np.exp(-z_obs))
        g_tilt = 1.0 / (1.0 + np.exp(-z_tilt))
        gate = (1.0 - (1.0 - g_obs) * (1.0 - g_tilt))[:, None]

        scales = (1.0 - gate) * self.theta[0:4][None, :] + gate * self.theta[4:8][None, :]
        a = a * scales

        kp, kd = float(self.theta[8]), float(self.theta[9])
        pd_hip = -kp * hull_angle - kd * hull_vel
        a[:, 0] += pd_hip
        a[:, 2] += pd_hip

        knee_bias = float(self.theta[13]) * g_obs
        a[:, 1] += knee_bias
        a[:, 3] += knee_bias
        return np.clip(a, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Parallel Worker State & Functions (Windows spawn-safe)
# ---------------------------------------------------------------------------

_W_BASE: Any = None
_W_SIBLINGS: List[Tuple[str, Any]] = []
_W_STUDENT: Any = None


def _init_cem_worker(base_model_path: str, sibling_paths: List[str]) -> None:
    global _W_BASE, _W_SIBLINGS
    torch.set_num_threads(1)
    _W_BASE = torch.load(base_model_path, map_location="cpu", weights_only=False)
    _W_BASE.actor.eval()
    _W_SIBLINGS = []
    for sp in sibling_paths:
        if os.path.isfile(sp):
            m = torch.load(sp, map_location="cpu", weights_only=False)
            m.actor.eval()
            _W_SIBLINGS.append((os.path.basename(sp), m))


def _eval_theta_candidate(args: Tuple[np.ndarray, List[Tuple[str, int]]]) -> Dict[str, Any]:
    theta, tasks = args
    expert = SmoothPhysicsExpert(_W_BASE, theta)
    res: Dict[str, List[Tuple[float, bool, bool]]] = {}
    for diff, seed in tasks:
        env = make_custom_env(diff)
        obs, _ = env.reset(seed=int(seed))
        tot = 0.0
        for _ in range(2000):
            obs, r, term, trunc, _ = env.step(expert.select_action(obs, eval=True))
            tot += float(r)
            if term or trunc:
                break
        out = get_episode_outcome(env, term, trunc)
        env.close()
        res.setdefault(diff, []).append((tot, tot >= 300.0, bool(out["reached_goal"])))

    hc = res.get("hardcore", [])
    st = res.get("stumps", [])
    hc_mean = float(np.mean([x[0] for x in hc])) if hc else 0.0
    hc_p300 = sum(1 for x in hc if x[1])
    st_mean = float(np.mean([x[0] for x in st])) if st else 0.0
    st_p300 = sum(1 for x in st if x[1])
    st_goal = sum(1 for x in st if x[2])

    hc_rate = hc_p300 / max(len(hc), 1)
    st_rate = st_p300 / max(len(st), 1)
    st_grate = st_goal / max(len(st), 1)

    # Joint objective: heavily protect Hardcore >=300 while pushing Stumps >=300!
    obj = (
        420.0 * hc_rate
        + 260.0 * st_rate
        + 60.0 * st_grate
        + 0.45 * hc_mean
        + 0.35 * st_mean
    )
    return {
        "obj": float(obj),
        "theta": theta,
        "hc_mean": hc_mean,
        "hc_p300": hc_p300,
        "hc_n": len(hc),
        "st_mean": st_mean,
        "st_p300": st_p300,
        "st_goal": st_goal,
        "st_n": len(st),
    }


def _collect_episode_worker(
    args: Tuple[str, int, np.ndarray, float, bool]
) -> Optional[Tuple[str, int, str, float, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Run primary SmoothPhysicsExpert on (diff, seed); if it fails and allow_fallback=True,
    try same-gait sibling models (all in the exact same gait basin). Only keep passing runs!
    """
    diff, seed, theta, min_reward, allow_fallback = args
    primary = SmoothPhysicsExpert(_W_BASE, theta)
    policies: List[Tuple[str, Any]] = [("smooth_expert", primary)]
    if allow_fallback:
        for name, m in _W_SIBLINGS:
            policies.append((name, m))

    best_pack = None
    best_rew = -1e9

    for pname, pol in policies:
        env = make_custom_env(diff)
        obs, _ = env.reset(seed=int(seed))
        states, actions, weights = [], [], []
        tot = 0.0
        for _ in range(2000):
            act = pol.select_action(obs, eval=True)
            # Obstacle / recovery weighting (2.2x near obstacles or high tilt/vel)
            lidar_min = float(np.min(obs[17:21]))
            w = 1.0
            if lidar_min < 0.55 or abs(float(obs[0])) > 0.14 or abs(float(obs[1])) > 0.25:
                w = 2.2
            if diff == "stumps" and lidar_min < 0.50:
                w = 2.8
            elif diff == "extreme":
                w = 2.0
            states.append(obs.astype(np.float32, copy=True))
            actions.append(act.astype(np.float32, copy=True))
            weights.append(w)

            obs, r, term, trunc, _ = env.step(act)
            tot += float(r)
            if term or trunc:
                break
        out = get_episode_outcome(env, term, trunc)
        env.close()

        passed = (tot >= min_reward) and bool(out["reached_goal"])
        if passed:
            # Prefer primary SmoothPhysicsExpert immediately to maximize label consistency!
            if pname == "smooth_expert":
                return (
                    diff,
                    seed,
                    pname,
                    float(tot),
                    np.asarray(states, dtype=np.float32),
                    np.asarray(actions, dtype=np.float32),
                    np.asarray(weights, dtype=np.float32),
                )
            if tot > best_rew:
                best_rew = tot
                best_pack = (
                    diff,
                    seed,
                    pname,
                    float(tot),
                    np.asarray(states, dtype=np.float32),
                    np.asarray(actions, dtype=np.float32),
                    np.asarray(weights, dtype=np.float32),
                )
    return best_pack


def _init_student_worker(
    base_model_path: str,
    theta: np.ndarray,
    student_hidden: int,
    student_sd: Dict[str, torch.Tensor],
) -> None:
    global _W_BASE, _W_STUDENT
    torch.set_num_threads(1)
    base = torch.load(base_model_path, map_location="cpu", weights_only=False)
    base.actor.eval()
    _W_BASE = SmoothPhysicsExpert(base, theta)

    st = train_module.Agent(24, 4, student_hidden, -1.0, 1.0, "cpu")
    st.actor.load_state_dict(student_sd)
    st.actor.eval()
    _W_STUDENT = st


def _eval_student_worker(args: Tuple[str, int]) -> Tuple[str, int, float, bool, bool]:
    diff, seed = args
    env = make_custom_env(diff)
    obs, _ = env.reset(seed=int(seed))
    tot = 0.0
    for _ in range(2000):
        obs, r, term, trunc, _ = env.step(_W_STUDENT.select_action(obs, eval=True))
        tot += float(r)
        if term or trunc:
            break
    out = get_episode_outcome(env, term, trunc)
    env.close()
    return diff, seed, float(tot), bool(tot >= 300.0), bool(out["reached_goal"])


def _dagger_rollout_worker(
    args: Tuple[str, int, float, int]
) -> Tuple[str, int, float, bool, np.ndarray, np.ndarray, np.ndarray]:
    """
    Roll out current student (optionally with DART action noise sigma) on fresh env,
    label every visited state with the consistent primary SmoothPhysicsExpert, and
    upweight states from episodes where the student fell or scored <300!
    """
    diff, seed, noise_sigma, rng_seed = args
    rng = np.random.default_rng(rng_seed)
    env = make_custom_env(diff)
    obs, _ = env.reset(seed=int(seed))
    states = []
    tot = 0.0
    for _ in range(2000):
        states.append(obs.astype(np.float32, copy=True))
        act = _W_STUDENT.select_action(obs, eval=True).astype(np.float32)
        if noise_sigma > 0.0:
            act = np.clip(act + rng.normal(0.0, noise_sigma, size=act.shape).astype(np.float32), -1.0, 1.0)
        obs, r, term, trunc, _ = env.step(act)
        tot += float(r)
        if term or trunc:
            break
    out = get_episode_outcome(env, term, trunc)
    env.close()

    st_arr = np.asarray(states, dtype=np.float32)
    teach_act = _W_BASE.batch_select_action(st_arr)

    passed = (tot >= 300.0) and bool(out["reached_goal"])
    n = len(st_arr)
    w = np.ones(n, dtype=np.float32)
    lidar_min = np.min(st_arr[:, 17:21], axis=1)
    w[(lidar_min < 0.55) | (np.abs(st_arr[:, 0]) > 0.14)] = 2.0
    if not passed:
        # Strongly focus on failure episodes (especially last 120 steps before fall!)
        w *= 2.5
        tail = max(0, n - 120)
        w[tail:] *= 2.0
    return diff, seed, float(tot), passed, st_arr, teach_act, w


# ---------------------------------------------------------------------------
# Parallel Helpers
# ---------------------------------------------------------------------------

def parallel_eval_student(
    base_model_path: str,
    theta: np.ndarray,
    student_agent: train_module.Agent,
    eval_tasks: List[Tuple[str, int]],
    workers: int,
) -> Dict[str, Any]:
    sd_cpu = {k: v.detach().cpu() for k, v in student_agent.actor.state_dict().items()}
    with cf.ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_student_worker,
        initargs=(base_model_path, theta, student_agent.hidden_dim, sd_cpu),
    ) as ex:
        results = list(ex.map(_eval_student_worker, eval_tasks))

    by_diff: Dict[str, Dict[str, Any]] = {}
    for diff, seed, rew, p300, goal in results:
        d = by_diff.setdefault(diff, {"rewards": [], "p300": 0, "goals": 0, "n": 0})
        d["rewards"].append(rew)
        d["p300"] += int(p300)
        d["goals"] += int(goal)
        d["n"] += 1
    for diff, d in by_diff.items():
        d["mean"] = float(np.mean(d["rewards"]))
        d["rate"] = d["p300"] / max(d["n"], 1)
    return by_diff


def save_clean_agent(actor: nn.Module, hidden_dim: int, path: str) -> None:
    clean = train_module.Agent(24, 4, hidden_dim, -1.0, 1.0, "cpu")
    clean.actor.load_state_dict({k: v.detach().cpu() for k, v in actor.state_dict().items()})
    clean.actor.eval()
    torch.save(clean, path)


def train_bc_epochs(
    actor: nn.Module,
    S: np.ndarray,
    A: np.ndarray,
    W: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr_start: float,
    lr_end: float,
    state_noise: float = 0.008,
    weight_decay: float = 1e-5,
) -> Tuple[float, float]:
    n = len(S)
    S_t = torch.from_numpy(S).to(device)
    A_t = torch.from_numpy(A).to(device)
    W_t = torch.from_numpy(W).to(device)
    # Normalize weights for stable gradient scale
    W_t = W_t / W_t.mean().clamp(min=1e-6)

    optim = torch.optim.AdamW(actor.parameters(), lr=lr_start, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs, eta_min=lr_end)
    steps_per_ep = max(60, n // batch_size)

    last_loss, last_l1 = 0.0, 0.0
    actor.train()
    for ep in range(1, epochs + 1):
        loss_sum, l1_sum = 0.0, 0.0
        for _ in range(steps_per_ep):
            idx = torch.randint(0, n, (batch_size,), device=device)
            sb = S_t[idx]
            if state_noise > 0.0:
                # Add tiny Lyapunov-stabilizing jitter to continuous sensors (keep contact flags clean!)
                noise = torch.randn_like(sb) * state_noise
                noise[:, 8] = 0.0   # leg1 ground contact
                noise[:, 13] = 0.0  # leg2 ground contact
                sb = sb + noise
            ab = A_t[idx]
            wb = W_t[idx].unsqueeze(-1)
            pred = actor.deterministic_action(sb)
            per_el = 0.6 * F.smooth_l1_loss(pred, ab, beta=0.05, reduction="none") + 0.4 * (pred - ab).pow(2)
            loss = (per_el * wb).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 4.0)
            optim.step()
            loss_sum += float(loss.item())
            l1_sum += float((pred - ab).abs().mean().item())
        sched.step()
        last_loss = loss_sum / steps_per_ep
        last_l1 = l1_sum / steps_per_ep
    actor.eval()
    return last_loss, last_l1


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="tqc_blend70.model")
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--save-path", type=str, default="tqc_super384.model")
    parser.add_argument("--theta-json", type=str, default="results/smooth_multi_expert_theta.json")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cem-iters", type=int, default=14)
    parser.add_argument("--cem-pop", type=int, default=16)
    parser.add_argument("--skip-cem", action="store_true")
    args = parser.parse_args()

    t_global = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sibling_paths = ["tqc_soup.model", "tqc_stage4.model", "tqc_bc_balanced.model"]
    os.makedirs("results", exist_ok=True)

    print(f"=== Multi-Terrain Smooth Expert + High-Capacity ({args.hidden_dim}) BC & DAgger ===", flush=True)
    print(f"Base: {args.base_model} | Device: {device} | CPU Workers: {args.workers}", flush=True)

    # -----------------------------------------------------------------------
    # Stage A: Joint Fresh-Env Parallel CEM for SmoothPhysicsExpert
    # -----------------------------------------------------------------------
    if args.skip_cem and os.path.isfile(args.theta_json):
        best_theta = np.asarray(json.load(open(args.theta_json))["theta"], dtype=np.float32)
        print(f"[Stage A] Loaded existing theta from {args.theta_json}: {np.round(best_theta, 3).tolist()}", flush=True)
    else:
        print("\n[Stage A] Optimizing 14-param SmoothPhysicsExpert jointly on fresh Hardcore(24) + Stumps(24)...", flush=True)
        cem_tasks = [("hardcore", s) for s in range(3000, 3024)] + [("stumps", s) for s in range(3000, 3024)]
        mean = SmoothPhysicsExpert.DEFAULT_THETA.copy()
        std = np.array(
            [0.06, 0.08, 0.06, 0.08, 0.04, 0.04, 0.04, 0.04, 0.07, 0.05, 0.07, 0.06, 0.025, 0.04],
            dtype=np.float32,
        )
        rng = np.random.default_rng(2026)

        with cf.ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_cem_worker,
            initargs=(args.base_model, sibling_paths),
        ) as ex:
            # Check identity baseline first
            id_theta = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0.44, 0.24, 0.06, 0.0], dtype=np.float32)
            base_res = _eval_theta_candidate_via_pool(ex, [id_theta, mean], cem_tasks)
            b0, b1 = base_res[0], base_res[1]
            print(
                f"  [Identity] HC={b0['hc_p300']}/{b0['hc_n']} ({b0['hc_mean']:.1f}) | "
                f"Stump={b0['st_p300']}/{b0['st_n']} G={b0['st_goal']} ({b0['st_mean']:.1f}) | obj={b0['obj']:.1f}",
                flush=True,
            )
            print(
                f"  [InitMean] HC={b1['hc_p300']}/{b1['hc_n']} ({b1['hc_mean']:.1f}) | "
                f"Stump={b1['st_p300']}/{b1['st_n']} G={b1['st_goal']} ({b1['st_mean']:.1f}) | obj={b1['obj']:.1f}",
                flush=True,
            )

            best_res = b1 if b1["obj"] >= b0["obj"] else b0
            best_theta = best_res["theta"].copy()

            for it in range(1, args.cem_iters + 1):
                cands = [best_theta.copy()]
                for _ in range(args.cem_pop - 1):
                    c = np.clip(
                        mean + std * rng.standard_normal(len(mean)).astype(np.float32),
                        SmoothPhysicsExpert.LOW,
                        SmoothPhysicsExpert.HIGH,
                    )
                    cands.append(c)
                scored = _eval_theta_candidate_via_pool(ex, cands, cem_tasks)
                scored.sort(key=lambda x: x["obj"], reverse=True)
                elites = np.stack([x["theta"] for x in scored[:4]], axis=0)
                mean = 0.4 * mean + 0.6 * elites.mean(axis=0)
                std = np.maximum(0.55 * std + 0.45 * elites.std(axis=0), 0.012)
                if scored[0]["obj"] > best_res["obj"]:
                    best_res = scored[0]
                    best_theta = best_res["theta"].copy()
                print(
                    f"  [CEM {it:2d}/{args.cem_iters}] top_obj={scored[0]['obj']:.1f} | "
                    f"HC={scored[0]['hc_p300']}/{scored[0]['hc_n']} ({scored[0]['hc_mean']:.1f}) | "
                    f"Stump={scored[0]['st_p300']}/{scored[0]['st_n']} G={scored[0]['st_goal']} ({scored[0]['st_mean']:.1f}) | "
                    f"best={best_res['obj']:.1f}",
                    flush=True,
                )

        with open(args.theta_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "base_model": args.base_model,
                    "theta": [round(float(x), 5) for x in best_theta],
                    "cem_best": {k: v for k, v in best_res.items() if k != "theta"},
                },
                f,
                indent=2,
            )
        print(f"[Stage A Done in {time.time()-t_global:.1f}s] Saved {args.theta_json}: {np.round(best_theta, 3).tolist()}", flush=True)

    # -----------------------------------------------------------------------
    # Stage B: Parallel Zero-Conflict Multi-Terrain Expert Dataset Collection
    # -----------------------------------------------------------------------
    print("\n[Stage B] Collecting strictly passing multi-terrain demos (seeds 4000..5999, 8 cores)...", flush=True)
    t_b = time.time()
    # Plan: (difficulty, seed_start, max_attempts, target_eps, min_reward, allow_fallback)
    collect_plan = [
        ("hardcore", 4000, 140, 110, 300.0, True),
        ("stumps",   4200, 220,  85, 300.0, False),  # Primary smooth expert only for consistent stump gait!
        ("medium",   4500,  35,  25, 300.0, True),
        ("stairs",   4600,  30,  22, 300.0, True),
        ("pits",     4700,  30,  22, 300.0, True),
        ("normal",   4800,  20,  15, 300.0, True),
        ("hills",    4900,  20,  15, 300.0, True),
        ("extreme",  5000, 110,  25, 285.0, True),
    ]

    all_S, all_A, all_W = [], [], []
    with cf.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_cem_worker,
        initargs=(args.base_model, sibling_paths),
    ) as ex:
        for diff, s0, max_att, target, min_r, fb in collect_plan:
            jobs = [(diff, s0 + i, best_theta, min_r, fb) for i in range(max_att)]
            kept = 0
            primary_cnt = 0
            rews = []
            for pack in ex.map(_collect_episode_worker, jobs):
                if pack is None:
                    continue
                _, _, pname, rew, st_a, ac_a, w_a = pack
                all_S.append(st_a)
                all_A.append(ac_a)
                all_W.append(w_a)
                rews.append(rew)
                kept += 1
                if pname == "smooth_expert":
                    primary_cnt += 1
                if kept >= target:
                    break
            m_rew = float(np.mean(rews)) if rews else 0.0
            print(
                f"  {diff:<10s}: kept {kept:3d}/{target:3d} (primary={primary_cnt:3d}, fallback={kept-primary_cnt:2d}) | Mean={m_rew:6.1f}",
                flush=True,
            )

    S_data = np.concatenate(all_S, axis=0)
    A_data = np.concatenate(all_A, axis=0)
    W_data = np.concatenate(all_W, axis=0)
    print(f"[Stage B Done in {time.time()-t_b:.1f}s] Total clean dataset: {len(S_data):,} transitions.", flush=True)

    # -----------------------------------------------------------------------
    # Stage C: Train High-Capacity Student + 3 Rounds of DART/DAgger
    # -----------------------------------------------------------------------
    # Strict Fresh-Env Validation Set (disjoint from BOTH training 3000..5999 AND blind tests 1000..1149 / 2000..2019!)
    val_tasks = (
        [("hardcore", s) for s in range(101, 131)]   # 30 Hardcore
        + [("stumps", s) for s in range(201, 221)]   # 20 Stumps
        + [("stairs", s) for s in range(301, 311)]   # 10 Stairs
        + [("pits", s) for s in range(301, 311)]     # 10 Pits
        + [("extreme", s) for s in range(301, 311)]  # 10 Extreme
    )

    student = train_module.Agent(24, 4, args.hidden_dim, -1.0, 1.0, str(device))
    actor = student.actor

    best_val_score = -1e9
    best_val_summary = {}

    def evaluate_and_checkpoint(tag: str) -> Dict[str, Any]:
        nonlocal best_val_score, best_val_summary
        ev = parallel_eval_student(args.base_model, best_theta, student, val_tasks, args.workers)
        hc = ev["hardcore"]
        st = ev["stumps"]
        sr = ev["stairs"]
        pt = ev["pits"]
        ex_d = ev["extreme"]
        score = (
            420.0 * hc["rate"]
            + 260.0 * st["rate"]
            + 80.0 * sr["rate"]
            + 80.0 * pt["rate"]
            + 120.0 * ex_d["rate"]
            + 0.35 * hc["mean"]
            + 0.25 * st["mean"]
            + 0.15 * ex_d["mean"]
        )
        saved_flag = ""
        if score > best_val_score:
            best_val_score = score
            best_val_summary = {
                k: {"p300": v["p300"], "n": v["n"], "goals": v["goals"], "mean": round(v["mean"], 2)}
                for k, v in ev.items()
            }
            save_clean_agent(actor, args.hidden_dim, args.save_path)
            saved_flag = " [NEW BEST SAVED]"
        print(
            f"  [{tag}] HC={hc['p300']}/{hc['n']} ({hc['mean']:.1f}) | "
            f"Stump={st['p300']}/{st['n']} G={st['goals']} ({st['mean']:.1f}) | "
            f"Stair={sr['p300']}/{sr['n']} Pit={pt['p300']}/{pt['n']} | "
            f"Ext={ex_d['p300']}/{ex_d['n']} ({ex_d['mean']:.1f}) | score={score:.1f}{saved_flag}",
            flush=True,
        )
        return ev

    # Round 1: Initial BC on full multi-terrain dataset
    print("\n[Stage C · Round 1] Supervised BC (80 epochs, state_noise=0.008)...", flush=True)
    loss1, l1_1 = train_bc_epochs(
        actor, S_data, A_data, W_data, device,
        epochs=80, batch_size=1024, lr_start=1.2e-3, lr_end=4e-5, state_noise=0.008,
    )
    print(f"  BC R1 done: loss={loss1:.5f}, mean |dA|={l1_1:.4f}", flush=True)
    evaluate_and_checkpoint("R1-BC")

    # Rounds 2, 3, 4: Parallel Fresh-Env DART/DAgger (focusing on student's own failure states!)
    dagger_configs = [
        ("R2-DAgger", 6000, 0.008, 45, 3.5e-4, 2.0e-5, 0.006),
        ("R3-DAgger", 6300, 0.005, 40, 1.5e-4, 1.0e-5, 0.005),
        ("R4-DAgger", 6600, 0.000, 35, 7.0e-5, 5.0e-6, 0.004),
    ]

    for rname, seed_base, act_noise, eps_train, lr0, lr1, st_noise in dagger_configs:
        print(f"\n[Stage C · {rname}] Rolling out student (noise={act_noise}) across 130 fresh maps...", flush=True)
        roll_jobs = []
        # 55 Hardcore + 45 Stumps + 20 Extreme + 10 Pits/Stairs
        for i in range(55):
            roll_jobs.append(("hardcore", seed_base + i, act_noise if (i % 2 == 0) else 0.0, seed_base + i))
        for i in range(45):
            roll_jobs.append(("stumps", seed_base + 100 + i, act_noise if (i % 2 == 0) else 0.0, seed_base + 100 + i))
        for i in range(20):
            roll_jobs.append(("extreme", seed_base + 200 + i, 0.0, seed_base + 200 + i))
        for i in range(5):
            roll_jobs.append(("stairs", seed_base + 250 + i, 0.0, seed_base + 250 + i))
            roll_jobs.append(("pits", seed_base + 260 + i, 0.0, seed_base + 260 + i))

        sd_cpu = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
        with cf.ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_student_worker,
            initargs=(args.base_model, best_theta, args.hidden_dim, sd_cpu),
        ) as ex:
            rolls = list(ex.map(_dagger_rollout_worker, roll_jobs))

        add_S, add_A, add_W = [], [], []
        n_fail = 0
        for diff, seed, rew, passed, rs, ra, rw in rolls:
            add_S.append(rs)
            add_A.append(ra)
            add_W.append(rw)
            if not passed:
                n_fail += 1

        S_data = np.concatenate([S_data] + add_S, axis=0)
        A_data = np.concatenate([A_data] + add_A, axis=0)
        W_data = np.concatenate([W_data] + add_W, axis=0)
        print(
            f"  Aggregated {sum(len(x) for x in add_S):,} DAgger transitions "
            f"(student failed {n_fail}/{len(rolls)} rollout maps -> 2.5x-5x weighted). Total={len(S_data):,}",
            flush=True,
        )

        loss_r, l1_r = train_bc_epochs(
            actor, S_data, A_data, W_data, device,
            epochs=eps_train, batch_size=1024, lr_start=lr0, lr_end=lr1, state_noise=st_noise,
        )
        print(f"  {rname} train done: loss={loss_r:.5f}, mean |dA|={l1_r:.4f}", flush=True)
        evaluate_and_checkpoint(rname)

    print(f"\n=== ALL DONE in {(time.time()-t_global)/60:.1f} min ===", flush=True)
    print(f"Best model saved to: {args.save_path}", flush=True)
    print("Best validation summary:", json.dumps(best_val_summary, indent=2), flush=True)


def _eval_theta_candidate_via_pool(ex, cands, cem_tasks):
    return list(ex.map(_eval_theta_candidate, [(c, cem_tasks) for c in cands]))


if __name__ == "__main__":
    main()
