"""
Evaluation, verification, and visualization script for trained TQC BipedalWalkerHardcore agent.

Usage:
    python evaluate.py --model tqc.model
"""

import argparse
import json
import os
import time
from typing import List, Tuple

import gymnasium as gym
import imageio.v2 as imageio
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Match the exact import style required by the course evaluation code
from train import *  # noqa: F401, F403


def load_agent_strict(model_path: str):
    """Load model using the exact PDF call `torch.load(model_path)` (with PyTorch 2.6+ fallback)."""
    try:
        agent = torch.load(model_path)
        zero_arg_ok = True
    except Exception:
        agent = torch.load(model_path, weights_only=False)
        zero_arg_ok = False
    return agent, zero_arg_ok


def run_episodes(
    agent,
    seeds: List[int],
    hardcore: bool = True,
    record_gif_seeds: Tuple[int, ...] = (),
    gif_dir: str = "results",
    frame_stride: int = 2,
) -> dict:
    os.makedirs(gif_dir, exist_ok=True)
    rewards = []
    lengths = []
    per_seed = []

    for seed in seeds:
        record = seed in record_gif_seeds
        render_mode = "rgb_array" if record else None
        env = gym.make("BipedalWalker-v3", hardcore=hardcore, render_mode=render_mode)
        state, _ = env.reset(seed=int(seed))
        ep_reward = 0.0
        steps = 0
        frames = []

        while True:
            if record and steps % frame_stride == 0:
                frames.append(env.render())
            action = agent.select_action(state, eval=True)
            state, reward, terminated, truncated, _ = env.step(action)
            ep_reward += float(reward)
            steps += 1
            if terminated or truncated:
                if record:
                    frames.append(env.render())
                break

        env.close()
        rewards.append(ep_reward)
        lengths.append(steps)
        per_seed.append({"seed": int(seed), "reward": round(ep_reward, 3), "steps": int(steps)})

        if record and frames:
            gif_path = os.path.join(gif_dir, f"demo_seed_{seed}.gif")
            imageio.mimsave(gif_path, frames, fps=25, loop=0)
            print(f"Saved demo GIF: {gif_path} ({len(frames)} frames, reward={ep_reward:.2f})")

    arr = np.asarray(rewards, dtype=np.float64)
    return {
        "num_seeds": len(seeds),
        "mean": round(float(arr.mean()), 3),
        "std": round(float(arr.std()), 3),
        "median": round(float(np.median(arr)), 3),
        "min": round(float(arr.min()), 3),
        "max": round(float(arr.max()), 3),
        "pass_rate_300": round(float(np.mean(arr >= 300.0) * 100.0), 1),
        "pass_rate_250": round(float(np.mean(arr >= 250.0) * 100.0), 1),
        "mean_length": round(float(np.mean(lengths)), 1),
        "per_seed": per_seed,
    }


def plot_training_curve(history_path: str, out_path: str) -> bool:
    if not os.path.exists(history_path):
        print(f"Training history not found at {history_path}, skipping curve plot.")
        return False

    with open(history_path, "r", encoding="utf-8") as f:
        history = json.load(f)
    if not history:
        return False

    steps = np.array([h["step"] for h in history], dtype=np.float64) / 1e6
    val_mean = np.array([h["val_mean"] for h in history], dtype=np.float64)
    val_std = np.array([h["val_std"] for h in history], dtype=np.float64)
    pass_rate = np.array([h["pass_rate_300"] for h in history], dtype=np.float64)
    train_avg = np.array([h["train_avg50"] for h in history], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)

    ax1.plot(steps, val_mean, color="#1f77b4", linewidth=2.2, label="Validation Mean (15 unseen seeds)")
    ax1.fill_between(steps, val_mean - val_std, val_mean + val_std, color="#1f77b4", alpha=0.18, label="±1 Std")
    ax1.plot(steps, train_avg, color="#ff7f0e", linewidth=1.4, linestyle="--", alpha=0.85, label="Train Avg50 (raw)")
    ax1.axhline(300.0, color="#2ca02c", linestyle=":", linewidth=1.6, label="Solved Threshold (300)")
    best_idx = int(np.argmax(val_mean))
    ax1.scatter([steps[best_idx]], [val_mean[best_idx]], color="#d62728", zorder=5, s=45,
                label=f"Best Val: {val_mean[best_idx]:.1f} @ {steps[best_idx]:.2f}M")
    ax1.set_title("TQC Learning Curve on BipedalWalkerHardcore-v3", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Environment Steps (Millions)")
    ax1.set_ylabel("Episode Reward (Unmodified Raw Env)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.plot(steps, pass_rate, color="#2ca02c", linewidth=2.2, marker="o", markersize=3.5)
    ax2.fill_between(steps, 0, pass_rate, color="#2ca02c", alpha=0.15)
    ax2.set_title("Validation Completion Rate (Reward >= 300)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Environment Steps (Millions)")
    ax2.set_ylabel("Pass Rate (%)")
    ax2.set_ylim(-5, 108)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved training curve: {out_path}")
    return True


def plot_eval_distribution(gen_stats: dict, out_path: str) -> None:
    rewards = [x["reward"] for x in gen_stats["per_seed"]]
    seeds = [x["seed"] for x in gen_stats["per_seed"]]

    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=160)
    colors = ["#2ca02c" if r >= 300 else ("#ff7f0e" if r >= 200 else "#d62728") for r in rewards]
    ax.bar(range(len(rewards)), rewards, color=colors, width=0.78, alpha=0.9)
    ax.axhline(300.0, color="#1b5e20", linestyle="--", linewidth=1.4, label="Solved (300)")
    ax.axhline(gen_stats["mean"], color="#1f77b4", linestyle="-", linewidth=1.8,
               label=f"Mean = {gen_stats['mean']:.2f} (Pass>=300: {gen_stats['pass_rate_300']:.1f}%)")
    ax.set_title(f"Generalization Across {len(seeds)} Unseen Seeds (1000–{seeds[-1]})", fontsize=11, fontweight="bold")
    ax.set_xlabel("Test Seed Index")
    ax.set_ylabel("Episode Reward")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved evaluation distribution chart: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained TQC model on BipedalWalkerHardcore-v3")
    parser.add_argument("--model", type=str, default="tqc.model", help="Path to saved model file")
    parser.add_argument("--history", type=str, default="./runs/tqc/training_history.json", help="Training history JSON")
    parser.add_argument("--out-dir", type=str, default="./results", help="Output directory for charts/GIFs/JSON")
    parser.add_argument("--n-unseen", type=int, default=50, help="Number of unseen generalization test seeds")
    parser.add_argument("--gif-seeds", type=int, nargs="*", default=[1, 5], help="Seeds to record as animated GIFs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    agent, zero_arg_ok = load_agent_strict(args.model)
    model_size_kb = os.path.getsize(args.model) / 1024.0
    print(
        f"Loaded {args.model} ({model_size_kb:.1f} KB) | class={agent.__class__.__module__}.{agent.__class__.__name__} | "
        f"torch.load(path) zero-arg OK={zero_arg_ok}"
    )

    # 1. Exact PDF example seeds
    pdf_seeds = [1, 3, 5, 7, 9]
    print(f"\n[1/2] Evaluating on PDF example seeds {pdf_seeds} ...")
    pdf_stats = run_episodes(
        agent,
        pdf_seeds,
        hardcore=True,
        record_gif_seeds=tuple(args.gif_seeds),
        gif_dir=args.out_dir,
    )
    print(
        f"PDF Seeds {pdf_seeds}: rewards={[x['reward'] for x in pdf_stats['per_seed']]}\n"
        f"  Mean = {pdf_stats['mean']:.2f} +/- {pdf_stats['std']:.2f} | "
        f"Pass>=300 = {pdf_stats['pass_rate_300']:.1f}%"
    )

    # 2. Unseen generalization benchmark (50 seeds)
    unseen_seeds = list(range(1000, 1000 + args.n_unseen))
    print(f"\n[2/2] Evaluating on {args.n_unseen} unseen seeds (1000..{unseen_seeds[-1]}) ...")
    unseen_stats = run_episodes(agent, unseen_seeds, hardcore=True)
    print(
        f"Unseen {args.n_unseen} Seeds:\n"
        f"  Mean   = {unseen_stats['mean']:.2f} +/- {unseen_stats['std']:.2f}\n"
        f"  Median = {unseen_stats['median']:.2f} | Min = {unseen_stats['min']:.2f} | Max = {unseen_stats['max']:.2f}\n"
        f"  Pass>=300 = {unseen_stats['pass_rate_300']:.1f}% | Pass>=250 = {unseen_stats['pass_rate_250']:.1f}%"
    )

    # 3. Generate plots
    plot_training_curve(args.history, os.path.join(args.out_dir, "training_curve.png"))
    plot_eval_distribution(unseen_stats, os.path.join(args.out_dir, "eval_distribution.png"))

    summary = {
        "model_path": args.model,
        "model_size_kb": round(model_size_kb, 2),
        "agent_class": f"{agent.__class__.__module__}.{agent.__class__.__name__}",
        "zero_arg_torch_load_ok": zero_arg_ok,
        "pdf_seeds_eval": pdf_stats,
        "unseen_seeds_eval": unseen_stats,
        "eval_elapsed_sec": round(time.time() - t0, 1),
    }
    summary_path = os.path.join(args.out_dir, "eval_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full evaluation summary to {summary_path} (done in {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
