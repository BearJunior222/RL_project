"""
Anti-Forgetting Supervised Learning (Behavior Cloning + DAgger) Fine-Tuning for Stumps.

Stage 1: Harvest verified Reward >= 300 passing Stump trajectories from the PhysicsStumpExpert
         (D_stump) + passing trajectories of the reigning champion `tqc.model` across all other
         terrains (Hardcore, Stairs, Pits, Normal, Hills, Medium -> D_retain).
Stage 2: Joint weighted Behavior Cloning starting from `tqc.model` weights so the pure neural
         Agent acquires 300+ Stump mastery with ZERO accuracy drop on other terrains.
Stage 3: DAgger (Dataset Aggregation, Ross et al. AISTATS 2011) round querying the Physics
         Expert on states visited by the student policy on new random Stump maps, followed by
         final low-LR supervised polishing.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train as train_module
from stump_expert import PhysicsStumpExpert
from terrain_env import get_episode_outcome, make_custom_env


def collect_stump_expert_data(
    expert: PhysicsStumpExpert,
    seed_start: int,
    max_attempts: int,
    target_episodes: int,
    min_reward: float = 300.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Collect only verified Reward >= min_reward passing random 22-stump trajectories."""
    env = make_custom_env("stumps")
    states, actions, weights = [], [], []
    kept_rewards = []
    lidar_thr = float(expert.theta[10])

    for offset in range(max_attempts):
        if len(kept_rewards) >= target_episodes:
            break
        seed = seed_start + offset
        obs, _ = env.reset(seed=seed)
        ep_s, ep_a, ep_w = [], [], []
        tot_r = 0.0
        while True:
            act = expert.select_action(obs, eval=True)
            stump_key = (np.min(obs[14 + 3 : 14 + 7]) < lidar_thr) or (abs(float(obs[0])) > 0.16)
            ep_s.append(obs.copy())
            ep_a.append(act.copy())
            ep_w.append(2.2 if stump_key else 1.0)
            obs, r, term, trunc, _ = env.step(act)
            tot_r += float(r)
            if term or trunc:
                out = get_episode_outcome(env, term, trunc)
                if tot_r >= min_reward and out["reached_goal"]:
                    states.extend(ep_s)
                    actions.extend(ep_a)
                    weights.extend(ep_w)
                    kept_rewards.append(tot_r)
                break

    env.close()
    info = {
        "attempts": min(max_attempts, offset + 1) if max_attempts > 0 else 0,
        "kept_episodes": len(kept_rewards),
        "samples": len(states),
        "mean_reward": round(float(np.mean(kept_rewards)), 2) if kept_rewards else 0.0,
        "min_reward": round(float(np.min(kept_rewards)), 2) if kept_rewards else 0.0,
        "max_reward": round(float(np.max(kept_rewards)), 2) if kept_rewards else 0.0,
    }
    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(actions, dtype=np.float32),
        np.asarray(weights, dtype=np.float32),
        info,
    )


def collect_retention_data(
    teacher_agent,
    plan: List[Tuple[str, int, int]],
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Collect passing trajectories of the reigning champion across all non-stump terrains."""
    states, actions = [], []
    counts = {}
    for diff, seed_start, target_eps in plan:
        env = make_custom_env(diff)
        kept = 0
        for offset in range(target_eps * 3):
            if kept >= target_eps:
                break
            obs, _ = env.reset(seed=seed_start + offset)
            ep_s, ep_a = [], []
            tot_r = 0.0
            while True:
                act = teacher_agent.select_action(obs, eval=True)
                ep_s.append(obs.copy())
                ep_a.append(act.copy())
                obs, r, term, trunc, _ = env.step(act)
                tot_r += float(r)
                if term or trunc:
                    if tot_r >= 300.0:
                        states.extend(ep_s)
                        actions.extend(ep_a)
                        kept += 1
                    break
        env.close()
        counts[diff] = kept

    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(actions, dtype=np.float32),
        {"episodes_per_diff": counts, "samples": len(states)},
    )


def collect_dagger_data(
    student_agent,
    expert: PhysicsStumpExpert,
    seeds: List[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Run student on new stump maps and label visited states with Physics Expert actions."""
    env = make_custom_env("stumps")
    states, actions, weights = [], [], []
    lidar_thr = float(expert.theta[10])
    student_p300, student_rs = 0, []

    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        ep_s, ep_a, ep_w = [], [], []
        tot_r = 0.0
        while True:
            s_act = student_agent.select_action(obs, eval=True)
            e_act = expert.select_action(obs, eval=True)
            stump_key = (np.min(obs[14 + 3 : 14 + 7]) < lidar_thr) or (abs(float(obs[0])) > 0.16)
            ep_s.append(obs.copy())
            ep_a.append(e_act.copy())
            ep_w.append(2.5 if stump_key else 1.0)
            obs, r, term, trunc, _ = env.step(s_act)
            tot_r += float(r)
            if term or trunc:
                student_rs.append(tot_r)
                if tot_r >= 300.0:
                    student_p300 += 1
                # Focus DAgger corrections on episodes where student did not pass 300
                if tot_r < 305.0:
                    states.extend(ep_s)
                    actions.extend(ep_a)
                    weights.extend(ep_w)
                break
    env.close()
    return (
        np.asarray(states, dtype=np.float32) if states else np.zeros((0, 24), dtype=np.float32),
        np.asarray(actions, dtype=np.float32) if actions else np.zeros((0, 4), dtype=np.float32),
        np.asarray(weights, dtype=np.float32) if weights else np.zeros((0,), dtype=np.float32),
        {
            "seeds": len(seeds),
            "student_mean": round(float(np.mean(student_rs)), 2),
            "student_p300": student_p300,
            "dagger_samples": len(states),
        },
    )


def quick_eval(agent, hc_seeds: List[int], st_seeds: List[int], sp_seeds: List[int]) -> dict:
    def _run(diff, seeds):
        env = make_custom_env(diff)
        rs, p300, goals = [], 0, 0
        for s in seeds:
            obs, _ = env.reset(seed=int(s))
            tot = 0.0
            while True:
                obs, r, term, trunc, _ = env.step(agent.select_action(obs, eval=True))
                tot += float(r)
                if term or trunc:
                    out = get_episode_outcome(env, term, trunc)
                    rs.append(tot)
                    if tot >= 300.0:
                        p300 += 1
                    if out["reached_goal"]:
                        goals += 1
                    break
        env.close()
        return float(np.mean(rs)), p300, goals

    hc_m, hc_p, _ = _run("hardcore", hc_seeds)
    st_m, st_p, st_g = _run("stumps", st_seeds)
    sr_m, sr_p, _ = _run("stairs", sp_seeds)
    pt_m, pt_p, _ = _run("pits", sp_seeds)
    return {
        "hc_mean": round(hc_m, 2),
        "hc_p300": hc_p,
        "hc_n": len(hc_seeds),
        "st_mean": round(st_m, 2),
        "st_p300": st_p,
        "st_goals": st_g,
        "st_n": len(st_seeds),
        "stairs_p300": sr_p,
        "pits_p300": pt_p,
        "sp_n": len(sp_seeds),
    }


def save_clean_agent(actor: nn.Module, template_agent, save_path: str) -> None:
    export = train_module.Agent(
        state_dim=template_agent.state_dim,
        n_actions=template_agent.n_actions,
        hidden_dim=template_agent.hidden_dim,
        action_space_min=template_agent.action_space_min,
        action_space_max=template_agent.action_space_max,
        device="cpu",
    )
    export.actor.load_state_dict({k: v.detach().cpu() for k, v in actor.state_dict().items()})
    export.actor.eval()
    tmp = save_path + ".tmp"
    torch.save(export, tmp)
    os.replace(tmp, save_path)


def train_supervised_round(
    student_agent,
    st_s: np.ndarray,
    st_a: np.ndarray,
    st_w: np.ndarray,
    ret_s: np.ndarray,
    ret_a: np.ndarray,
    device: torch.device,
    epochs: int,
    lr: float,
    batch_size: int,
    retain_weight: float,
    eval_every: int,
    hc_val_seeds: List[int],
    st_val_seeds: List[int],
    sp_val_seeds: List[int],
    save_path: str,
    best_tracker: dict,
    round_name: str,
) -> None:
    actor = student_agent.actor.to(device)
    actor.train()
    optim = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs, eta_min=lr * 0.05)

    st_s_t = torch.from_numpy(st_s).to(device)
    st_a_t = torch.from_numpy(st_a).to(device)
    st_w_t = torch.from_numpy(st_w).to(device).unsqueeze(-1)
    ret_s_t = torch.from_numpy(ret_s).to(device)
    ret_a_t = torch.from_numpy(ret_a).to(device)

    n_st = len(st_s)
    n_ret = len(ret_s)
    steps_per_epoch = max(40, max(n_st, n_ret) // batch_size)

    for ep in range(1, epochs + 1):
        actor.train()
        loss_st_acc, loss_ret_acc = 0.0, 0.0
        for _ in range(steps_per_epoch):
            i_st = torch.randint(0, n_st, (batch_size,), device=device)
            i_rt = torch.randint(0, n_ret, (batch_size,), device=device)

            pred_st = actor.deterministic_action(st_s_t[i_st])
            l_st = (F.smooth_l1_loss(pred_st, st_a_t[i_st], beta=0.1, reduction="none") * st_w_t[i_st]).mean()

            pred_rt = actor.deterministic_action(ret_s_t[i_rt])
            l_rt = F.smooth_l1_loss(pred_rt, ret_a_t[i_rt], beta=0.1)

            loss = l_st + retain_weight * l_rt
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
            optim.step()
            loss_st_acc += float(l_st.item())
            loss_ret_acc += float(l_rt.item())
        sched.step()

        if ep % eval_every == 0 or ep == epochs:
            actor.eval()
            ev = quick_eval(student_agent, hc_val_seeds, st_val_seeds, sp_val_seeds)
            # Zero-regression selection score: heavily penalize any drop on Hardcore/Stairs/Pits,
            # strongly reward Stumps >=300 breakthroughs
            hc_rate = ev["hc_p300"] / ev["hc_n"]
            st_rate = ev["st_p300"] / ev["st_n"]
            sp_rate = (ev["stairs_p300"] + ev["pits_p300"]) / (2 * ev["sp_n"])
            sel = 300.0 * hc_rate + 200.0 * st_rate + 100.0 * sp_rate + 0.3 * ev["hc_mean"] + 0.2 * ev["st_mean"]
            tag = ""
            if sel > best_tracker["score"] and hc_rate >= best_tracker["min_hc_rate"]:
                best_tracker["score"] = sel
                best_tracker["ev"] = ev
                save_clean_agent(actor, student_agent, save_path)
                tag = " [NEW BEST SAVED]"
            print(
                f"  [{round_name} Ep {ep:2d}/{epochs}] L_st={loss_st_acc/steps_per_epoch:.5f} L_ret={loss_ret_acc/steps_per_epoch:.5f} | "
                f"HC={ev['hc_mean']:.1f} ({ev['hc_p300']}/{ev['hc_n']}) | "
                f"Stump={ev['st_mean']:.1f} (P300={ev['st_p300']}/{ev['st_n']}, Goal={ev['st_goals']}/{ev['st_n']}) | "
                f"Stair={ev['stairs_p300']}/{ev['sp_n']} Pit={ev['pits_p300']}/{ev['sp_n']}{tag}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="tqc.model")
    parser.add_argument("--theta-json", type=str, default="results/physics_expert_theta.json")
    parser.add_argument("--save-path", type=str, default="tqc_bc_stump.model")
    parser.add_argument("--stump-episodes", type=int, default=45)
    parser.add_argument("--retain-weight", type=float, default=1.5)
    parser.add_argument("--lr-r1", type=float, default=1.2e-4)
    parser.add_argument("--hc-retain-eps", type=int, default=30)
    parser.add_argument("--epochs-r1", type=int, default=40)
    parser.add_argument("--epochs-r2", type=int, default=25)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.theta_json, "r", encoding="utf-8") as f:
        th_data = json.load(f)
    theta = np.asarray(th_data["theta"], dtype=np.float32)

    teacher = torch.load(args.base_model, map_location="cpu", weights_only=False)
    teacher.actor.eval()
    expert = PhysicsStumpExpert(teacher, theta)

    # Validation sets (disjoint from training seeds 4000..5999 AND disjoint from 1000..1149 / 2000..2019!)
    hc_val_seeds = list(range(101, 131))   # 30 Hardcore val seeds
    st_val_seeds = list(range(201, 221))   # 20 Stump val seeds
    sp_val_seeds = list(range(301, 309))   # 8 Stairs + 8 Pits val seeds

    base_ev = quick_eval(teacher, hc_val_seeds, st_val_seeds, sp_val_seeds)
    print(
        f"[Base Teacher {args.base_model}] "
        f"HC={base_ev['hc_mean']:.1f} ({base_ev['hc_p300']}/{base_ev['hc_n']}) | "
        f"Stump={base_ev['st_mean']:.1f} (P300={base_ev['st_p300']}/{base_ev['st_n']}, Goal={base_ev['st_goals']}/{base_ev['st_n']}) | "
        f"Stair={base_ev['stairs_p300']}/{base_ev['sp_n']} Pit={base_ev['pits_p300']}/{base_ev['sp_n']}",
        flush=True,
    )

    print("\n[1/4] Collecting verified Reward>=300 passing Stump trajectories from Physics Expert...", flush=True)
    st_s, st_a, st_w, st_info = collect_stump_expert_data(
        expert, seed_start=4000, max_attempts=140, target_episodes=args.stump_episodes, min_reward=300.0
    )
    print("  D_stump:", st_info, flush=True)
    if len(st_s) < 1000:
        raise RuntimeError(f"Too few passing stump trajectories collected: {st_info}")

    print("[2/4] Collecting multi-terrain Anti-Forgetting retention dataset from reigning champion...", flush=True)
    ret_plan = [
        ("hardcore", 5000, args.hc_retain_eps),
        ("stairs", 5300, 16),
        ("pits", 5500, 16),
        ("normal", 5700, 10),
        ("hills", 5800, 10),
        ("medium", 5900, 14),
    ]
    ret_s, ret_a, ret_info = collect_retention_data(teacher, ret_plan)
    print("  D_retain:", ret_info, flush=True)

    # Create student initialized directly from teacher
    student = torch.load(args.base_model, map_location="cpu", weights_only=False)
    best_tracker = {
        "score": -1e9,
        "min_hc_rate": max(0.90, base_ev["hc_p300"] / base_ev["hc_n"]),
        "ev": base_ev,
    }
    save_clean_agent(student.actor, student, args.save_path)

    print(f"\n[3/4] Round 1 Anti-Forgetting Supervised BC on {device} (retain_weight={args.retain_weight}, lr={args.lr_r1})...", flush=True)
    train_supervised_round(
        student, st_s, st_a, st_w, ret_s, ret_a, device,
        epochs=args.epochs_r1, lr=args.lr_r1, batch_size=512,
        retain_weight=args.retain_weight, eval_every=5,
        hc_val_seeds=hc_val_seeds, st_val_seeds=st_val_seeds, sp_val_seeds=sp_val_seeds,
        save_path=args.save_path, best_tracker=best_tracker, round_name="BC-R1",
    )

    # Load best Round-1 student for DAgger Round 2
    student = torch.load(args.save_path, map_location="cpu", weights_only=False)
    print("\n[4/4] Round 2 DAgger: querying Physics Expert on Student's visited states on new Stump maps...", flush=True)
    dg_s, dg_a, dg_w, dg_info = collect_dagger_data(student, expert, list(range(4500, 4540)))
    print("  DAgger:", dg_info, flush=True)
    if len(dg_s) > 200:
        st_s_all = np.concatenate([st_s, dg_s], axis=0)
        st_a_all = np.concatenate([st_a, dg_a], axis=0)
        st_w_all = np.concatenate([st_w, dg_w], axis=0)
        train_supervised_round(
            student, st_s_all, st_a_all, st_w_all, ret_s, ret_a, device,
            epochs=args.epochs_r2, lr=5e-5, batch_size=512,
            retain_weight=args.retain_weight * 1.2, eval_every=5,
            hc_val_seeds=hc_val_seeds, st_val_seeds=st_val_seeds, sp_val_seeds=sp_val_seeds,
            save_path=args.save_path, best_tracker=best_tracker, round_name="DAgger-R2",
        )

    print(
        f"\nSupervised BC + DAgger finished in {time.time() - t0:.1f}s | "
        f"Best Val: {best_tracker['ev']} | Saved: {args.save_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
