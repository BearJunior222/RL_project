"""
Phase A (Route 1): Fast Self-Trained CVaR Risk-Gated Ensemble Baseline.

Steps:
  1. Dev-set (seeds 3000..3199, 200 fresh official Hardcore episodes) Oracle complementarity
     diagnosis across self-trained TQC family models.
  2. Collect 240,000 unclipped (true official fall=-100) Hardcore transitions on strictly
     isolated training seeds (10000..19999) with failure-window priority replay.
  3. Freeze all candidate Actors and calibrate a 5x25 SmoothQuantileCriticEnsemble via
     candidate-set CVaR-optimal distributional Bellman backups (120K GPU updates).
  4. Grid-search CVaR hysteresis gate threshold on dev set (3000..3199), export stateless
     `tqc_route1_cvar.model`, and run full blind test:
       - PDF [1, 3, 5, 7, 9]
       - 600-ep dual-protocol (1000..1149 + 2000..2149, fresh + reused env)
       - 1,000-ep completely unseen blind test (20000..20999)
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import time
from typing import Dict, List, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from train import (
    CriticGatedEnsembleAgent,
    ReplayBuffer,
    SmoothQuantileCriticEnsemble,
    compute_cvar_and_trunc_q,
    set_global_seed,
)


def _eval_chunk_fresh(args: Tuple[str, List[int], dict]) -> List[Tuple[int, float, int]]:
    """Worker: evaluate a pickled model on fresh official Hardcore envs."""
    model_path, seeds, overrides = args
    torch.set_num_threads(1)
    agent = torch.load(model_path, map_location="cpu", weights_only=False)
    for k, v in overrides.items():
        setattr(agent, k, v)
    out = []
    for seed in seeds:
        env = gym.make("BipedalWalker-v3", hardcore=True)
        state, _ = env.reset(seed=int(seed))
        ep_r = 0.0
        steps = 0
        while True:
            action = agent.select_action(state, eval=True)
            state, r, term, trunc, _ = env.step(action)
            ep_r += float(r)
            steps += 1
            if term or trunc:
                break
        env.close()
        out.append((int(seed), ep_r, steps))
    return out


def _eval_chunk_reused(args: Tuple[str, List[int], dict]) -> List[Tuple[int, float, int]]:
    """Worker: evaluate a pickled model reusing one official Hardcore env (matches eval.ipynb)."""
    model_path, seeds, overrides = args
    torch.set_num_threads(1)
    agent = torch.load(model_path, map_location="cpu", weights_only=False)
    for k, v in overrides.items():
        setattr(agent, k, v)
    env = gym.make("BipedalWalker-v3", hardcore=True)
    out = []
    for seed in seeds:
        state, _ = env.reset(seed=int(seed))
        ep_r = 0.0
        steps = 0
        while True:
            action = agent.select_action(state, eval=True)
            state, r, term, trunc, _ = env.step(action)
            ep_r += float(r)
            steps += 1
            if term or trunc:
                break
        out.append((int(seed), ep_r, steps))
    env.close()
    return out


def parallel_eval(
    model_path: str,
    seeds: List[int],
    workers: int = 8,
    reused_env: bool = False,
    overrides: dict = None,
) -> Dict[str, object]:
    overrides = overrides or {}
    if reused_env:
        # Official reused-env protocol runs sequentially over the exact seed list per group
        rows = _eval_chunk_reused((model_path, seeds, overrides))
    else:
        n_w = max(1, min(workers, len(seeds)))
        chunks = [seeds[i::n_w] for i in range(n_w)]
        fn = _eval_chunk_fresh
        rows = []
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            for part in ex.map(fn, [(model_path, ch, overrides) for ch in chunks]):
                rows.extend(part)
        rows.sort(key=lambda x: x[0])

    rewards = np.array([r for _, r, _ in rows], dtype=np.float64)
    passes = int((rewards >= 300.0).sum())
    return {
        "n": len(rows),
        "passes": passes,
        "pass_rate": round(passes / max(1, len(rows)) * 100.0, 2),
        "mean": round(float(rewards.mean()), 2),
        "std": round(float(rewards.std()), 2),
        "median": round(float(np.median(rewards)), 2),
        "min": round(float(rewards.min()), 2),
        "failed_seeds": [s for s, r, _ in rows if r < 300.0],
        "per_seed": {int(s): round(float(r), 2) for s, r, _ in rows},
    }


def collect_unclipped_dataset(
    actors: List[nn.Module],
    device: torch.device,
    total_steps: int = 240_000,
    num_envs: int = 8,
    seed_low: int = 10_000,
    seed_high: int = 19_999,
    failure_window: int = 50,
    rng_seed: int = 101,
) -> Tuple[ReplayBuffer, ReplayBuffer, dict]:
    """Collect real unclipped (fall=-100) Hardcore transitions across candidate actors."""
    rng = np.random.default_rng(rng_seed)
    main_buf = ReplayBuffer(24, 4, capacity=total_steps + 20_000, device=device)
    fail_buf = ReplayBuffer(24, 4, capacity=80_000, device=device)

    envs = [gym.make("BipedalWalker-v3", hardcore=True) for _ in range(num_envs)]
    states = np.zeros((num_envs, 24), dtype=np.float32)
    ep_actor_idx = [0] * num_envs
    ep_noise_std = [0.0] * num_envs
    ep_queues = [deque(maxlen=failure_window) for _ in range(num_envs)]

    for i in range(num_envs):
        s_init = int(rng.integers(seed_low, seed_high + 1))
        states[i], _ = envs[i].reset(seed=s_init)
        ep_actor_idx[i] = int(i % len(actors))
        ep_noise_std[i] = 0.06 if (rng.random() < 0.25) else 0.0

    steps = 0
    n_episodes = 0
    n_falls = 0
    n_passes = 0
    ep_returns = np.zeros(num_envs, dtype=np.float64)
    t0 = time.time()

    while steps < total_steps:
        actions = np.zeros((num_envs, 4), dtype=np.float32)
        with torch.no_grad():
            for k, act in enumerate(actors):
                idxs = [i for i in range(num_envs) if ep_actor_idx[i] == k]
                if not idxs:
                    continue
                st = torch.from_numpy(states[idxs]).to(device)
                a_k = act.deterministic_action(st).cpu().numpy()
                for loc_j, env_i in enumerate(idxs):
                    a = a_k[loc_j]
                    if ep_noise_std[env_i] > 0.0:
                        a = np.clip(
                            a + rng.normal(0.0, ep_noise_std[env_i], size=4).astype(np.float32),
                            -1.0,
                            1.0,
                        )
                    actions[env_i] = a

        real_next_states = np.zeros_like(states)
        next_obs = np.zeros_like(states)
        rewards = np.zeros(num_envs, dtype=np.float32)
        dones = np.zeros(num_envs, dtype=np.float32)

        for i in range(num_envs):
            ns, r, term, trunc, _ = envs[i].step(actions[i])
            raw_r = float(r)
            ns_arr = np.asarray(ns, dtype=np.float32)
            # True physical fall termination only (not 2000-step timeout)
            real_done = 1.0 if term else 0.0
            ep_returns[i] += raw_r
            ep_queues[i].append(
                (states[i].copy(), actions[i].copy(), raw_r, ns_arr.copy(), real_done)
            )
            real_next_states[i] = ns_arr
            next_obs[i] = ns_arr
            rewards[i] = raw_r
            dones[i] = real_done

            if term or trunc:
                n_episodes += 1
                if ep_returns[i] >= 300.0:
                    n_passes += 1
                if term and raw_r <= -90.0:
                    n_falls += 1
                    q_list = list(ep_queues[i])
                    fail_buf.add_batch(
                        np.stack([x[0] for x in q_list]),
                        np.stack([x[1] for x in q_list]),
                        np.array([x[2] for x in q_list], dtype=np.float32),
                        np.stack([x[3] for x in q_list]),
                        np.array([x[4] for x in q_list], dtype=np.float32),
                    )
                ep_queues[i].clear()
                ep_returns[i] = 0.0
                s_init = int(rng.integers(seed_low, seed_high + 1))
                ns_reset, _ = envs[i].reset(seed=s_init)
                next_obs[i] = np.asarray(ns_reset, dtype=np.float32)
                ep_actor_idx[i] = int(rng.integers(0, len(actors)))
                ep_noise_std[i] = 0.06 if (rng.random() < 0.25) else 0.0

        main_buf.add_batch(states, actions, rewards, real_next_states, dones)
        states = next_obs
        steps += num_envs

        if steps % 40_000 == 0 or steps >= total_steps:
            elapsed = time.time() - t0
            print(
                f"[Route1 Collect] {steps:,}/{total_steps:,} steps ({steps/max(elapsed,1e-3):.0f} SPS) | "
                f"eps={n_episodes}, passes={n_passes}, falls={n_falls}, fail_buf={fail_buf.size:,}",
                flush=True,
            )

    for e in envs:
        e.close()
    stats = {
        "steps": steps,
        "episodes": n_episodes,
        "passes": n_passes,
        "falls": n_falls,
        "fail_buf_size": fail_buf.size,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    return main_buf, fail_buf, stats


def train_risk_critic(
    actors: List[nn.Module],
    main_buf: ReplayBuffer,
    fail_buf: ReplayBuffer,
    device: torch.device,
    updates: int = 120_000,
    batch_size: int = 512,
    gamma: float = 0.99,
    tau: float = 0.005,
    cvar_alpha: float = 0.25,
    drop_per_net: int = 3,
    fail_ratio: float = 0.25,
) -> SmoothQuantileCriticEnsemble:
    """Calibrate 5x25 SmoothQuantileCriticEnsemble on true unclipped (-100) rewards."""
    n_critics = 5
    n_quantiles = 25
    critics = SmoothQuantileCriticEnsemble(24, 4, 256, n_critics=n_critics, n_quantiles=n_quantiles).to(device)
    target_critics = SmoothQuantileCriticEnsemble(24, 4, 256, n_critics=n_critics, n_quantiles=n_quantiles).to(device)

    # Pre-fit obs_norm over entire collected dataset in one vectorized pass
    with torch.no_grad():
        critics.obs_norm.update(main_buf.states[: main_buf.size])
        if fail_buf.size > 0:
            critics.obs_norm.update(fail_buf.states[: fail_buf.size])
    target_critics.load_state_dict(critics.state_dict())
    for p in target_critics.parameters():
        p.requires_grad_(False)
    for act in actors:
        act.eval()
        for p in act.parameters():
            p.requires_grad_(False)

    optim = torch.optim.Adam(critics.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=updates, eta_min=3e-5)

    n_target_q = n_critics * n_quantiles - drop_per_net * n_critics
    cum_prob = (
        (torch.arange(n_quantiles, device=device, dtype=torch.float32) + 0.5) / float(n_quantiles)
    ).view(1, 1, n_quantiles, 1)

    critic_params = list(critics.parameters())
    target_params = list(target_critics.parameters())
    k_actors = len(actors)
    t0 = time.time()
    loss_acc = 0.0

    for u in range(1, updates + 1):
        if fail_buf.size >= batch_size and fail_ratio > 0.0:
            n_f = int(round(batch_size * fail_ratio))
            n_m = batch_size - n_f
            b1 = main_buf.sample(n_m)
            b2 = fail_buf.sample(n_f)
            states, actions, rewards, next_states, dones = [
                torch.cat([x, y], dim=0) for x, y in zip(b1, b2)
            ]
        else:
            states, actions, rewards, next_states, dones = main_buf.sample(batch_size)

        # Candidate-set CVaR-optimal distributional Bellman target over {pi_0, ..., pi_{K-1}}
        with torch.no_grad():
            cand_actions = torch.stack(
                [act.deterministic_action(next_states) for act in actors], dim=0
            )  # (K, B, 4)
            ns_exp = next_states.unsqueeze(0).expand(k_actors, -1, -1).reshape(k_actors * batch_size, 24)
            ca_flat = cand_actions.reshape(k_actors * batch_size, 4)
            nq_all = target_critics(ns_exp, ca_flat)  # (K*B, N, M)
            _, nq_cvar = compute_cvar_and_trunc_q(nq_all, cvar_alpha=cvar_alpha)
            nq_cvar = nq_cvar.reshape(k_actors, batch_size)
            best_k = torch.argmax(nq_cvar, dim=0)  # (B,)
            nq_reshaped = nq_all.reshape(k_actors, batch_size, n_critics * n_quantiles)
            best_next_q = nq_reshaped[best_k, torch.arange(batch_size, device=device)]  # (B, N*M)
            sorted_q, _ = torch.sort(best_next_q, dim=-1)
            trunc_q = sorted_q[:, :n_target_q]
            target_q = rewards + gamma * (1.0 - dones) * trunc_q

        cur_q = critics(states, actions)  # (B, N, M)
        delta = target_q[:, None, None, :] - cur_q[:, :, :, None]
        abs_d = delta.abs()
        huber = torch.where(abs_d > 1.0, abs_d - 0.5, 0.5 * delta.pow(2))
        q_weight = (cum_prob - (delta.detach() < 0.0).float()).abs()
        loss = (q_weight * huber).mean()

        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(critic_params, 10.0)
        optim.step()
        scheduler.step()

        with torch.no_grad():
            torch._foreach_lerp_(target_params, critic_params, tau)

        loss_acc += float(loss.item())
        if u % 20_000 == 0 or u == updates:
            elapsed = time.time() - t0
            print(
                f"[Route1 Critic] update {u:,}/{updates:,} | huber_loss={loss_acc/20_000:.4f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | elapsed={elapsed:.1f}s",
                flush=True,
            )
            loss_acc = 0.0

    critics.eval()
    return critics


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase A: Route 1 Self-Trained CVaR Ensemble Baseline")
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=["tqc.model", "tqc_soup.model", "tqc_allterrain.model", "tqc_bc_balanced.model"],
    )
    parser.add_argument("--collect-steps", type=int, default=240_000)
    parser.add_argument("--critic-updates", type=int, default=120_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-path", type=str, default="tqc_route1_cvar.model")
    parser.add_argument("--report-path", type=str, default="results/route1_baseline_report.json")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase A (Route 1 CVaR Ensemble) | device={device} ===", flush=True)

    # 1. Dev-set Oracle Complementarity Check (seeds 3000..3199, 200 fresh eps)
    dev_seeds = list(range(3000, 3200))
    print(f"\n[Step 1/4] Dev-set complementarity diagnosis on {len(dev_seeds)} seeds (3000..3199)...", flush=True)
    dev_results = {}
    pass_masks = {}
    for mpath in args.candidates:
        if not os.path.exists(mpath):
            raise FileNotFoundError(f"Missing candidate model: {mpath}")
        res = parallel_eval(mpath, dev_seeds, workers=args.workers, reused_env=False)
        dev_results[mpath] = {
            "passes": res["passes"],
            "pass_rate": res["pass_rate"],
            "mean": res["mean"],
            "failed_count": len(res["failed_seeds"]),
        }
        pass_masks[mpath] = np.array([res["per_seed"][s] >= 300.0 for s in dev_seeds], dtype=bool)
        print(
            f"  {mpath:26s}: {res['passes']:3d}/200 = {res['pass_rate']:5.2f}% | mean={res['mean']:.2f}",
            flush=True,
        )

    union_mask = np.zeros(len(dev_seeds), dtype=bool)
    for m in pass_masks.values():
        union_mask |= m
    oracle_passes = int(union_mask.sum())
    oracle_rate = round(oracle_passes / len(dev_seeds) * 100.0, 2)
    print(f"  >>> 4-Model Oracle Union Ceiling on Dev(200): {oracle_passes}/200 = {oracle_rate:.2f}%", flush=True)

    # Load frozen Actors to GPU for data collection & Critic calibration
    loaded_agents = [torch.load(p, map_location=device, weights_only=False) for p in args.candidates]
    actors = [ag.actor.to(device).eval() for ag in loaded_agents]

    # 2. Collect 240K unclipped (-100) transitions on training seeds 10000..19999
    print(f"\n[Step 2/4] Collecting {args.collect_steps:,} unclipped (fall=-100) transitions on seeds 10000..19999...", flush=True)
    main_buf, fail_buf, collect_stats = collect_unclipped_dataset(
        actors, device=device, total_steps=args.collect_steps, num_envs=8, rng_seed=args.seed
    )

    # 3. Calibrate 5x25 SmoothQuantileCriticEnsemble
    print(f"\n[Step 3/4] Calibrating 5x25 CVaR-Optimal Risk Critic ({args.critic_updates:,} updates)...", flush=True)
    risk_critic = train_risk_critic(
        actors,
        main_buf,
        fail_buf,
        device=device,
        updates=args.critic_updates,
        batch_size=512,
    )

    # Save initial CPU ensemble agent so workers can grid-search thresholds in parallel
    base_agent = CriticGatedEnsembleAgent(
        actors=actors,
        critics=risk_critic,
        actor_names=args.candidates,
        primary_idx=0,
        cvar_alpha=0.25,
        gate_margin=3.0,
        device="cpu",
    )
    torch.save(base_agent, args.save_path)
    size_mb = os.path.getsize(args.save_path) / (1024 * 1024)
    print(f"  Saved candidate ensemble to {args.save_path} ({size_mb:.2f} MB)", flush=True)

    # 4. Grid-search (cvar_alpha, gate_margin) strictly on Dev(200)
    print("\n[Step 3.5/4] Tuning hysteresis gate (cvar_alpha, gate_margin) on Dev(200)...", flush=True)
    grid_rows = []
    best_cfg = None
    best_key = (-1, -1e9)
    for alpha in [0.15, 0.25]:
        for margin in [0.0, 1.5, 3.0, 5.0, 8.0, 12.0]:
            r = parallel_eval(
                args.save_path,
                dev_seeds,
                workers=args.workers,
                reused_env=False,
                overrides={"cvar_alpha": alpha, "gate_margin": margin},
            )
            row = {
                "cvar_alpha": alpha,
                "gate_margin": margin,
                "passes": r["passes"],
                "pass_rate": r["pass_rate"],
                "mean": r["mean"],
            }
            grid_rows.append(row)
            print(
                f"  alpha={alpha:.2f}, margin={margin:4.1f} -> {r['passes']:3d}/200 ({r['pass_rate']:5.2f}%) | mean={r['mean']:.2f}",
                flush=True,
            )
            key = (r["passes"], r["mean"])
            if key > best_key:
                best_key = key
                best_cfg = (alpha, margin)

    best_alpha, best_margin = best_cfg
    base_agent.cvar_alpha = best_alpha
    base_agent.gate_margin = best_margin
    torch.save(base_agent, args.save_path)
    print(
        f"  >>> Selected Dev-Optimal Gate: cvar_alpha={best_alpha}, gate_margin={best_margin} (Dev {best_key[0]}/200, mean={best_key[1]:.2f})",
        flush=True,
    )

    # 5. Full Official & Blind Evaluation (Zero Leakage)
    print("\n[Step 4/4] Running Full Blind Evaluation (PDF 5 + 600-ep Dual-Protocol + 1,000-ep Unseen)...", flush=True)
    # Zero-arg load & latency check
    reloaded = torch.load(args.save_path, map_location="cpu", weights_only=False)
    s_dummy = np.zeros(24, dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(200):
        _ = reloaded.select_action(s_dummy, eval=True)
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / 200.0

    pdf_res = parallel_eval(args.save_path, [1, 3, 5, 7, 9], workers=1, reused_env=True)
    print(f"  PDF [1,3,5,7,9]: {pdf_res['passes']}/5 ({pdf_res['pass_rate']}%) | mean={pdf_res['mean']}", flush=True)

    # 600-ep Dual Protocol: 150 fresh + 150 reused on 1000..1149, 150 fresh + 150 reused on 2000..2149
    s1 = list(range(1000, 1150))
    s2 = list(range(2000, 2150))
    b1_fresh = parallel_eval(args.save_path, s1, workers=args.workers, reused_env=False)
    b1_reuse = parallel_eval(args.save_path, s1, workers=1, reused_env=True)
    b2_fresh = parallel_eval(args.save_path, s2, workers=args.workers, reused_env=False)
    b2_reuse = parallel_eval(args.save_path, s2, workers=1, reused_env=True)
    p600 = b1_fresh["passes"] + b1_reuse["passes"] + b2_fresh["passes"] + b2_reuse["passes"]
    m600 = (b1_fresh["mean"] + b1_reuse["mean"] + b2_fresh["mean"] + b2_reuse["mean"]) / 4.0
    print(
        f"  600-ep Dual Protocol: {p600}/600 = {p600/6.0:.2f}% (mean={m600:.2f}) | "
        f"[1000 fresh={b1_fresh['passes']}/150, reuse={b1_reuse['passes']}/150; "
        f"2000 fresh={b2_fresh['passes']}/150, reuse={b2_reuse['passes']}/150]",
        flush=True,
    )

    # 1,000-ep Unseen Blind Test: 20000..20999
    s1000 = list(range(20000, 21000))
    b1000 = parallel_eval(args.save_path, s1000, workers=args.workers, reused_env=False)
    p1600 = p600 + b1000["passes"]
    m1600 = (m600 * 600.0 + b1000["mean"] * 1000.0) / 1600.0
    print(
        f"  1,000-ep Unseen (20000..20999): {b1000['passes']}/1000 = {b1000['pass_rate']:.2f}% (mean={b1000['mean']:.2f})",
        flush=True,
    )
    print(
        f"  >>> GRAND TOTAL 1,600-ep Blind Test: {p1600}/1600 = {p1600/16.0:.2f}% (mean={m1600:.2f}) | "
        f"size={size_mb:.2f} MB | cpu_ms={cpu_ms:.3f} ms/step",
        flush=True,
    )

    report = {
        "model_path": args.save_path,
        "size_mb": round(size_mb, 3),
        "cpu_ms_per_step": round(cpu_ms, 3),
        "candidates": args.candidates,
        "dev_200_singles": dev_results,
        "dev_200_oracle_union": {"passes": oracle_passes, "pass_rate": oracle_rate},
        "collect_stats": collect_stats,
        "dev_grid_search": grid_rows,
        "selected_gate": {"cvar_alpha": best_alpha, "gate_margin": best_margin},
        "pdf_5": {k: v for k, v in pdf_res.items() if k != "per_seed"},
        "blind_600": {
            "passes": p600,
            "pass_rate": round(p600 / 6.0, 2),
            "mean": round(m600, 2),
            "1000_fresh": b1_fresh["passes"],
            "1000_reuse": b1_reuse["passes"],
            "2000_fresh": b2_fresh["passes"],
            "2000_reuse": b2_reuse["passes"],
        },
        "blind_1000": {k: v for k, v in b1000.items() if k != "per_seed"},
        "grand_1600": {"passes": p1600, "pass_rate": round(p1600 / 16.0, 2), "mean": round(m1600, 2)},
    }
    with open(args.report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full Phase A report to {args.report_path}", flush=True)


if __name__ == "__main__":
    main()
