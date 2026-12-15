"""
Standardized multi-suite benchmark for comparing trained BipedalWalker models:
1) PDF sample seeds [1, 3, 5, 7, 9]
2) 50 unseen Official Hardcore seeds [1000..1049]
3) 8-Landform suite (10 unseen seeds per difficulty = 80 maps, seeds 2000..2009)

Appends structured records to results/experiments.json.
"""

import argparse
import json
import os
import time
from typing import Dict, List

import gymnasium as gym
import numpy as np
import torch

from terrain_env import DIFFICULTY_PRESETS, make_custom_env
from train import *  # noqa: F401, F403


def eval_env_seeds(agent, env, seeds: List[int]) -> Dict:
    rewards = []
    lengths = []
    for s in seeds:
        state, _ = env.reset(seed=int(s))
        ep_r = 0.0
        steps = 0
        while True:
            action = agent.select_action(state, eval=True)
            state, reward, terminated, truncated, _ = env.step(action)
            ep_r += float(reward)
            steps += 1
            if terminated or truncated:
                break
        rewards.append(ep_r)
        lengths.append(steps)
    arr = np.asarray(rewards, dtype=np.float64)
    return {
        "count": len(seeds),
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std()), 2),
        "median": round(float(np.median(arr)), 2),
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
        "pass_300": round(float(np.mean(arr >= 300.0) * 100.0), 1),
        "passed": int(np.sum(arr >= 300.0)),
        "rewards": [round(float(r), 2) for r in rewards],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--landform-maps", type=int, default=10)
    parser.add_argument("--log-json", type=str, default="results/experiments.json")
    args = parser.parse_args()

    t0 = time.time()
    agent = torch.load(args.model, map_location="cpu", weights_only=False)
    if hasattr(agent, "actor"):
        agent.actor.eval()

    # 1. Official Hardcore (PDF 5 + Unseen 50)
    hc_env = gym.make("BipedalWalker-v3", hardcore=True)
    pdf_res = eval_env_seeds(agent, hc_env, [1, 3, 5, 7, 9])
    hc50_res = eval_env_seeds(agent, hc_env, list(range(1000, 1050)))
    hc_env.close()

    # 2. All 8 Landforms (10 maps each = 80 maps)
    lf_seeds = list(range(2000, 2000 + args.landform_maps))
    lf_summary = {}
    all_lf_rewards = []
    for diff in DIFFICULTY_PRESETS.keys():
        env = make_custom_env(diff)
        res = eval_env_seeds(agent, env, lf_seeds)
        env.close()
        lf_summary[diff] = {
            "name": DIFFICULTY_PRESETS[diff]["short_name"],
            "mean": res["mean"],
            "pass_300": res["pass_300"],
            "passed": res["passed"],
            "count": res["count"],
        }
        all_lf_rewards.extend(res["rewards"])

    all_arr = np.asarray(all_lf_rewards, dtype=np.float64)
    overall_lf_pass = round(float(np.mean(all_arr >= 300.0) * 100.0), 1)
    overall_lf_mean = round(float(all_arr.mean()), 2)

    # Core solvable 7-landform average (excluding extreme height-3 walls)
    solvable_diffs = ["normal", "medium", "hardcore", "stumps", "stairs", "pits", "hills"]
    solvable_pass = round(
        float(np.mean([lf_summary[d]["pass_300"] for d in solvable_diffs])), 1
    )

    record = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tag": args.tag or os.path.basename(args.model),
        "model": args.model,
        "elapsed_sec": round(time.time() - t0, 1),
        "pdf_5": {k: v for k, v in pdf_res.items() if k != "rewards"},
        "pdf_5_rewards": pdf_res["rewards"],
        "hardcore_50": {k: v for k, v in hc50_res.items() if k != "rewards"},
        "landforms_8": lf_summary,
        "landforms_8_overall_pass": overall_lf_pass,
        "landforms_8_overall_mean": overall_lf_mean,
        "solvable_7_avg_pass": solvable_pass,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.log_json)), exist_ok=True)
    existing = []
    if os.path.exists(args.log_json):
        try:
            with open(args.log_json, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = []
    existing.append(record)
    with open(args.log_json, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)

    print(f"\n================ BENCHMARK: {record['tag']} ({args.model}) ================")
    print(f"PDF [1,3,5,7,9] : Mean={pdf_res['mean']:>6.2f} | Pass>=300={pdf_res['pass_300']:>5.1f}% | {pdf_res['rewards']}")
    print(f"Hardcore 50     : Mean={hc50_res['mean']:>6.2f} +/- {hc50_res['std']:.1f} | Median={hc50_res['median']:.1f} | Pass>=300={hc50_res['pass_300']:>5.1f}% ({hc50_res['passed']}/50)")
    print(f"8-Landform ({len(all_lf_rewards)}m): Overall Pass={overall_lf_pass:>5.1f}% | Mean={overall_lf_mean:.1f} | Solvable-7 Avg Pass={solvable_pass:>5.1f}%")
    for d, v in lf_summary.items():
        print(f"  - {v['name']:<12}: Pass={v['pass_300']:>5.1f}% ({v['passed']:>2}/{v['count']}) | Mean={v['mean']:>6.1f}")
    print(f"Done in {record['elapsed_sec']}s -> logged to {args.log_json}\n")


if __name__ == "__main__":
    main()
