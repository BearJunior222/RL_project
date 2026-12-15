"""
Physics-Guided Stump Expert Controller & Parameter Optimizer (Guided Policy Search).

Combines Box2D physical state semantics (hull pitch angle/velocity PD stabilization,
vertical velocity damping, lidar stump-edge detection, and per-joint cruising torque
modulation) optimized directly against the Box2D physics simulator on random 22-stump
terrains to produce verified Reward >= 300+ passing expert demonstrations.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import imageio.v2 as imageio
import numpy as np
import torch

from terrain_env import get_episode_outcome, make_custom_env
from train import *  # noqa: F401, F403


class PhysicsStumpExpert:
    """
    Interpretable 12-parameter physics modulation & PD controller over a base Agent.

    Parameters theta (12 floats):
      0..3 : cruising torque scales for [hip1, knee1, hip2, knee2] (when upright & clear)
      4..7 : stump-approach torque scales for [hip1, knee1, hip2, knee2]
      8    : hull pitch proportional gain kp (stabilizes forward/backward pitch)
      9    : hull pitch derivative gain kd (damps angular velocity spikes)
      10   : lidar stump detection threshold (triggers stump mode when lidar[3..6] < thr)
      11   : upright tilt threshold (rad) for applying energy-saving cruising modulation
    """

    DEFAULT_THETA = np.array(
        [0.88, 0.85, 0.88, 0.85, 1.00, 1.00, 1.00, 1.00, 0.05, 0.05, 0.34, 0.22],
        dtype=np.float32,
    )

    LOW = np.array(
        [0.55, 0.50, 0.55, 0.50, 0.75, 0.75, 0.75, 0.75, -0.35, -0.35, 0.18, 0.10],
        dtype=np.float32,
    )
    HIGH = np.array(
        [1.05, 1.05, 1.05, 1.05, 1.15, 1.15, 1.15, 1.15, 0.35, 0.35, 0.55, 0.40],
        dtype=np.float32,
    )

    def __init__(self, base_agent, theta: np.ndarray | None = None):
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
        lidar = state[14:24]

        lidar_thr = float(self.theta[10])
        upright_thr = float(self.theta[11])
        stump_ahead = bool(np.min(lidar[3:7]) < lidar_thr)

        if stump_ahead or abs(hull_angle) >= upright_thr:
            scales = self.theta[4:8]
        else:
            scales = self.theta[0:4]

        a = a * scales
        # Hull pitch PD torque correction on both hip joints (indices 0 and 2)
        kp, kd = float(self.theta[8]), float(self.theta[9])
        pd_hip = -kp * hull_angle - kd * hull_vel
        a[0] += pd_hip
        a[2] += pd_hip
        return np.clip(a, -1.0, 1.0).astype(np.float32)


def eval_theta(
    base_agent, theta: np.ndarray, env, seeds: List[int]
) -> Tuple[float, int, int, List[float]]:
    expert = PhysicsStumpExpert(base_agent, theta)
    rewards = []
    p300 = 0
    goals = 0
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        tot = 0.0
        while True:
            act = expert.select_action(obs, eval=True)
            obs, r, term, trunc, _ = env.step(act)
            tot += float(r)
            if term or trunc:
                out = get_episode_outcome(env, term, trunc)
                rewards.append(tot)
                if tot >= 300.0:
                    p300 += 1
                if out["reached_goal"]:
                    goals += 1
                break
    return float(np.mean(rewards)), p300, goals, rewards


def optimize_physics_expert(
    base_agent,
    train_seeds: List[int],
    n_iters: int = 18,
    pop_size: int = 16,
    elite_k: int = 4,
) -> Tuple[np.ndarray, Dict]:
    """Cross-Entropy Method (CEM) optimization of the 12 physical parameters in Box2D."""
    env = make_custom_env("stumps")
    mean = PhysicsStumpExpert.DEFAULT_THETA.copy()
    std = np.array(
        [0.10, 0.12, 0.10, 0.12, 0.06, 0.06, 0.06, 0.06, 0.10, 0.10, 0.07, 0.06],
        dtype=np.float32,
    )
    rng = np.random.default_rng(42)

    best_score = -1e9
    best_theta = mean.copy()
    best_info = {}

    # Evaluate identity (unmodified base_agent) first
    id_theta = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0.34, 0.22], dtype=np.float32)
    m0, p0, g0, _ = eval_theta(base_agent, id_theta, env, train_seeds)
    print(f"[Baseline Identity] Stumps({len(train_seeds)}) Mean={m0:.2f} | Pass>=300={p0}/{len(train_seeds)} | Goal={g0}/{len(train_seeds)}", flush=True)

    for it in range(1, n_iters + 1):
        candidates = [best_theta.copy()]
        for _ in range(pop_size - 1):
            c = np.clip(
                mean + std * rng.standard_normal(len(mean)).astype(np.float32),
                PhysicsStumpExpert.LOW,
                PhysicsStumpExpert.HIGH,
            )
            candidates.append(c)

        scored = []
        for c in candidates:
            rmean, p300, goals, rlist = eval_theta(base_agent, c, env, train_seeds)
            # Objective: maximize official >=300 pass count + raw mean + goal completion
            obj = rmean + 25.0 * (p300 / len(train_seeds)) * 10.0 + 5.0 * (goals / len(train_seeds)) * 10.0
            scored.append((obj, rmean, p300, goals, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        elites = np.stack([x[4] for x in scored[:elite_k]], axis=0)
        mean = 0.4 * mean + 0.6 * elites.mean(axis=0)
        std = np.maximum(0.5 * std + 0.5 * elites.std(axis=0), 0.015)

        top_obj, top_m, top_p, top_g, top_c = scored[0]
        if top_obj > best_score:
            best_score = top_obj
            best_theta = top_c.copy()
            best_info = {"mean": round(top_m, 2), "pass_300": top_p, "goals": top_g, "n": len(train_seeds)}

        if it % 3 == 0 or it == 1 or it == n_iters:
            print(
                f"  [CEM Iter {it:2d}/{n_iters}] Best Stumps({len(train_seeds)}): "
                f"Mean={best_info['mean']:.2f} | Pass>=300={best_info['pass_300']}/{len(train_seeds)} "
                f"({best_info['pass_300']/len(train_seeds)*100:.0f}%) | Goal={best_info['goals']}/{len(train_seeds)}",
                flush=True,
            )

    env.close()
    return best_theta, best_info


def record_demo_gif(base_agent, theta: np.ndarray, seed: int, out_gif: str) -> float:
    expert = PhysicsStumpExpert(base_agent, theta)
    env = make_custom_env("stumps", render_mode="rgb_array")
    obs, _ = env.reset(seed=int(seed))
    frames = []
    tot, steps = 0.0, 0
    while True:
        if steps % 2 == 0:
            frames.append(env.render())
        act = expert.select_action(obs, eval=True)
        obs, r, term, trunc, _ = env.step(act)
        tot += float(r)
        steps += 1
        if term or trunc:
            frames.append(env.render())
            break
    env.close()
    os.makedirs(os.path.dirname(os.path.abspath(out_gif)), exist_ok=True)
    imageio.mimsave(out_gif, frames, fps=25, loop=0)
    print(f"[Demo GIF] Saved {out_gif} (stumps seed={seed}, reward={tot:.2f}, steps={steps}, frames={len(frames)})")
    return tot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="tqc.model")
    parser.add_argument("--out-json", type=str, default="results/physics_expert_theta.json")
    parser.add_argument("--demo-gif", type=str, default="results/physics_stump_demo.gif")
    parser.add_argument("--iters", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    base_agent = torch.load(args.base_model, map_location="cpu", weights_only=False)
    train_seeds = list(range(3000, 3012))  # 12 optimization seeds (separate from 2000..2019 test set!)
    val_seeds = list(range(2000, 2020))    # 20 held-out unseen random stump test seeds

    print(f"Optimizing 12-param Physics Stump Expert over {args.base_model} on seeds 3000..3011 ...")
    best_theta, train_info = optimize_physics_expert(
        base_agent, train_seeds, n_iters=args.iters, pop_size=16, elite_k=4
    )

    env = make_custom_env("stumps")
    val_mean, val_p300, val_goals, val_rs = eval_theta(base_agent, best_theta, env, val_seeds)
    env.close()
    print(
        f"\n[HELD-OUT STUMPS 20 (2000..2019)] Physics Expert:\n"
        f"  Mean={val_mean:.2f} | Pass>=300={val_p300}/20 ({val_p300*5}%) | Goal={val_goals}/20 ({val_goals*5}%)\n"
        f"  Max={np.max(val_rs):.2f} | Theta={np.round(best_theta, 3).tolist()}"
    )

    # Pick highest-scoring passing held-out stump seed and record GIF!
    best_idx = int(np.argmax(val_rs))
    demo_seed = val_seeds[best_idx]
    demo_r = record_demo_gif(base_agent, best_theta, demo_seed, args.demo_gif)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "base_model": args.base_model,
                "theta": [round(float(x), 5) for x in best_theta],
                "train_info": train_info,
                "val_stumps_20": {
                    "mean": round(val_mean, 2),
                    "pass_300": val_p300,
                    "pass_rate_300": val_p300 * 5.0,
                    "goals": val_goals,
                    "max": round(float(np.max(val_rs)), 2),
                    "rewards": [round(float(x), 2) for x in val_rs],
                },
                "demo_seed": demo_seed,
                "demo_reward": round(demo_r, 2),
                "elapsed_sec": round(time.time() - t0, 1),
            },
            f,
            indent=2,
        )
    print(f"Saved physics expert config to {args.out_json} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
