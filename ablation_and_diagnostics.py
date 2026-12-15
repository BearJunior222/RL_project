"""
Phase C: Full 1,600-Episode Ablation Suite, Cross-Basin CVaR Fusion,
and Publication-Grade World-Model Mechanistic Diagnostics.

Produces:
  - results/uag_soup_selection.json
  - results/phase_c_ablation_report.json
  - results/wm_accuracy.png
  - results/hazard_leadtime.png
  - results/epistemic_gate_analysis.png
  - results/route4_ablation_bar.png
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import glob
import json
import os
import time
from typing import Dict, List, Tuple

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from build_route1_cvar_ensemble import (
    collect_unclipped_dataset,
    parallel_eval,
    train_risk_critic,
)
from train import (
    KIN_IDX,
    LIDAR_IDX,
    CriticGatedEnsembleAgent,
    UAGForkAgent,
    set_global_seed,
)

# Configure clean typography with Chinese fallback if available on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def average_state_dicts(dicts: List[dict]) -> dict:
    """Average floating-point tensors across a list of same-architecture state dicts."""
    out = {}
    n = float(len(dicts))
    for k in dicts[0].keys():
        v0 = dicts[0][k]
        if torch.is_floating_point(v0):
            acc = sum(d[k].float() for d in dicts) / n
            out[k] = acc.to(v0.dtype)
        else:
            out[k] = v0.clone()
    return out


def build_best_uag_soup(
    base_model_path: str,
    snapshot_dir: str,
    dev_seeds: List[int],
    workers: int,
    out_soup_path: str = "tqc_uag_soup.model",
) -> Tuple[str, dict]:
    """Evaluate best checkpoint + late snapshots on Dev(200) and test greedy Model Soup."""
    candidates = []
    if os.path.exists(base_model_path):
        candidates.append(base_model_path)
    final_path = base_model_path.replace(".model", "_final.model")
    if os.path.exists(final_path) and final_path not in candidates:
        candidates.append(final_path)
    for sp in sorted(glob.glob(os.path.join(snapshot_dir, "uag_step_*.model"))):
        if sp not in candidates:
            candidates.append(sp)

    print(f"\n[Phase C.1] Ranking {len(candidates)} UAG-MBPO-FORK snapshots on Dev(200) (pure Actor)...", flush=True)
    ranked = []
    for p in candidates:
        r = parallel_eval(p, dev_seeds, workers=workers, reused_env=False, overrides={"shield_enabled": False})
        ranked.append((r["passes"], r["mean"], p, r["pass_rate"]))
        print(f"  {os.path.basename(p):30s}: {r['passes']:3d}/200 ({r['pass_rate']:5.2f}%) | mean={r['mean']:.2f}", flush=True)

    ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_single = ranked[0]
    info = {
        "snapshots_dev200": [
            {"path": p, "passes": ps, "pass_rate": pr, "mean": mn} for ps, mn, p, pr in ranked
        ],
        "best_single": {"path": best_single[2], "passes": best_single[0], "mean": best_single[1]},
        "soup_used": False,
    }

    # Try averaging top-3 and top-5 snapshots (same-basin SimBa Model Soup)
    best_path = best_single[2]
    best_key = (best_single[0], best_single[1])
    for k in [3, 5]:
        if len(ranked) < k:
            continue
        top_paths = [x[2] for x in ranked[:k]]
        agents = [torch.load(p, map_location="cpu", weights_only=False) for p in top_paths]
        soup = copy.deepcopy(agents[0])
        soup.actor.load_state_dict(average_state_dicts([a.actor.state_dict() for a in agents]))
        soup.critics.load_state_dict(average_state_dicts([a.critics.state_dict() for a in agents]))
        soup.dynamics.load_state_dict(average_state_dicts([a.dynamics.state_dict() for a in agents]))
        cand_path = out_soup_path.replace(".model", f"_top{k}.model")
        torch.save(soup, cand_path)
        r = parallel_eval(cand_path, dev_seeds, workers=workers, reused_env=False, overrides={"shield_enabled": False})
        print(f"  [Soup top-{k}] {r['passes']:3d}/200 ({r['pass_rate']:5.2f}%) | mean={r['mean']:.2f}", flush=True)
        info[f"soup_top{k}"] = {"path": cand_path, "passes": r["passes"], "pass_rate": r["pass_rate"], "mean": r["mean"]}
        if (r["passes"], r["mean"]) > best_key:
            best_key = (r["passes"], r["mean"])
            best_path = cand_path
            info["soup_used"] = True

    # Copy winning UAG model to out_soup_path cleanly
    winner_agent = torch.load(best_path, map_location="cpu", weights_only=False)
    torch.save(winner_agent, out_soup_path)
    info["selected_path"] = out_soup_path
    info["selected_source"] = best_path
    info["selected_dev200_passes"] = best_key[0]
    info["selected_dev200_mean"] = best_key[1]
    print(f"  >>> Selected UAG base model: {best_path} -> {out_soup_path} (Dev {best_key[0]}/200, mean={best_key[1]:.2f})", flush=True)
    return out_soup_path, info


def tune_uag_shield_on_dev(
    model_path: str,
    dev_seeds: List[int],
    workers: int,
) -> dict:
    """Tune test-time 2-step imagination shield hyperparameters strictly on Dev(200)."""
    print("\n[Phase C.2] Tuning Test-Time 2-Step Imagination Probing Shield on Dev(200)...", flush=True)
    pure_res = parallel_eval(model_path, dev_seeds, workers=workers, reused_env=False, overrides={"shield_enabled": False})
    print(f"  Pure Actor (shield=False): {pure_res['passes']}/200 ({pure_res['pass_rate']}%) | mean={pure_res['mean']:.2f}", flush=True)

    configs = [
        {"hazard_threshold": 0.12, "shield_margin": 1.5, "beta_epi": 5.0},
        {"hazard_threshold": 0.15, "shield_margin": 2.0, "beta_epi": 5.0},
        {"hazard_threshold": 0.20, "shield_margin": 2.5, "beta_epi": 8.0},
        {"hazard_threshold": 0.25, "shield_margin": 3.5, "beta_epi": 8.0},
        {"hazard_threshold": 0.10, "shield_margin": 3.0, "beta_epi": 10.0},
    ]
    best_cfg = configs[1]
    best_key = (-1, -1e9)
    rows = []
    for cfg in configs:
        ov = {"shield_enabled": True, **cfg}
        r = parallel_eval(model_path, dev_seeds, workers=workers, reused_env=False, overrides=ov)
        rows.append({**cfg, "passes": r["passes"], "pass_rate": r["pass_rate"], "mean": r["mean"]})
        print(
            f"  thr={cfg['hazard_threshold']:.2f}, margin={cfg['shield_margin']:.1f}, beta={cfg['beta_epi']:.1f} -> "
            f"{r['passes']:3d}/200 ({r['pass_rate']:5.2f}%) | mean={r['mean']:.2f}",
            flush=True,
        )
        if (r["passes"], r["mean"]) > best_key:
            best_key = (r["passes"], r["mean"])
            best_cfg = cfg

    # Apply best shield config to saved model
    ag = torch.load(model_path, map_location="cpu", weights_only=False)
    ag.shield_enabled = True
    ag.hazard_threshold = best_cfg["hazard_threshold"]
    ag.shield_margin = best_cfg["shield_margin"]
    ag.beta_epi = best_cfg["beta_epi"]
    torch.save(ag, model_path)
    return {
        "pure_dev200": {"passes": pure_res["passes"], "pass_rate": pure_res["pass_rate"], "mean": pure_res["mean"]},
        "grid": rows,
        "selected": {**best_cfg, "passes": best_key[0], "mean": best_key[1]},
    }


def build_cross_basin_fusion(
    uag_model_path: str,
    legacy_paths: List[str],
    dev_seeds: List[int],
    workers: int,
    out_path: str = "tqc_crossbasin_cvar.model",
) -> dict:
    """Fuse brand-new conservative gait (UAG-MBPO-FORK SimBaActor) + legacy sprint champions via CVaR gating."""
    print("\n[Phase C.3] Building Cross-Basin CVaR Fusion (New Conservative Gait + Legacy Sprint Champions)...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_paths = [uag_model_path] + [p for p in legacy_paths if os.path.exists(p)]
    loaded = [torch.load(p, map_location=device, weights_only=False) for p in all_paths]
    actors = [ag.actor.to(device).eval() for ag in loaded]

    # Collect 160K unclipped (-100) transitions across BOTH gait basins on train seeds 10000..19999
    main_buf, fail_buf, c_stats = collect_unclipped_dataset(
        actors, device=device, total_steps=160_000, num_envs=8, rng_seed=3030
    )
    risk_critic = train_risk_critic(
        actors, main_buf, fail_buf, device=device, updates=80_000, batch_size=512
    )

    # Determine which actor has higher Dev(200) pass rate to serve as primary_idx
    dev_singles = []
    for p in all_paths:
        ov = {"shield_enabled": False} if p == uag_model_path else {}
        r = parallel_eval(p, dev_seeds, workers=workers, reused_env=False, overrides=ov)
        dev_singles.append((r["passes"], r["mean"], p))
        print(f"  Basin member {os.path.basename(p):28s}: {r['passes']}/200 ({r['pass_rate']}%) | mean={r['mean']:.2f}", flush=True)
    primary_idx = int(np.argmax([x[0] * 1000.0 + x[1] for x in dev_singles]))

    fusion = CriticGatedEnsembleAgent(
        actors=actors,
        critics=risk_critic,
        actor_names=[os.path.basename(p) for p in all_paths],
        primary_idx=primary_idx,
        cvar_alpha=0.25,
        gate_margin=3.0,
        device="cpu",
    )
    torch.save(fusion, out_path)

    best_cfg = (0.25, 3.0)
    best_key = (-1, -1e9)
    for alpha in [0.15, 0.25]:
        for margin in [0.0, 2.0, 4.0, 8.0]:
            r = parallel_eval(
                out_path, dev_seeds, workers=workers, reused_env=False,
                overrides={"cvar_alpha": alpha, "gate_margin": margin},
            )
            print(f"  [CrossBasin Dev] alpha={alpha:.2f}, margin={margin:4.1f} -> {r['passes']}/200 ({r['pass_rate']}%) | mean={r['mean']:.2f}", flush=True)
            if (r["passes"], r["mean"]) > best_key:
                best_key = (r["passes"], r["mean"])
                best_cfg = (alpha, margin)

    fusion.cvar_alpha, fusion.gate_margin = best_cfg
    torch.save(fusion, out_path)
    return {
        "model_path": out_path,
        "members": all_paths,
        "primary_idx": primary_idx,
        "selected_gate": {"cvar_alpha": best_cfg[0], "gate_margin": best_cfg[1]},
        "dev200_passes": best_key[0],
        "dev200_mean": best_key[1],
        "collect_stats": c_stats,
    }


def eval_full_1600(
    label: str,
    model_path: str,
    workers: int = 8,
    overrides: dict = None,
) -> dict:
    """Run complete PDF 5 + 600-ep Dual-Protocol + 1,000-ep Unseen Blind Test + latency & determinism check."""
    overrides = overrides or {}
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    ag = torch.load(model_path, map_location="cpu", weights_only=False)
    for k, v in overrides.items():
        setattr(ag, k, v)
    s_test = np.zeros(24, dtype=np.float32)
    s_test[16:22] = 0.8
    a_det1 = ag.select_action(s_test, eval=True)
    a_det2 = ag.select_action(s_test, eval=True)
    deterministic = bool(np.allclose(a_det1, a_det2, atol=0.0))

    # Measure realistic average CPU latency across 2 real episodes
    env = gym.make("BipedalWalker-v3", hardcore=True)
    tot_t = 0.0
    tot_steps = 0
    for s in [1, 3]:
        st, _ = env.reset(seed=s)
        while True:
            t0 = time.perf_counter()
            a = ag.select_action(st, eval=True)
            tot_t += time.perf_counter() - t0
            tot_steps += 1
            st, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
    env.close()
    cpu_ms = tot_t * 1000.0 / max(1, tot_steps)

    pdf = parallel_eval(model_path, [1, 3, 5, 7, 9], workers=1, reused_env=True, overrides=overrides)
    s1 = list(range(1000, 1150))
    s2 = list(range(2000, 2150))
    b1f = parallel_eval(model_path, s1, workers=workers, reused_env=False, overrides=overrides)
    b1r = parallel_eval(model_path, s1, workers=1, reused_env=True, overrides=overrides)
    b2f = parallel_eval(model_path, s2, workers=workers, reused_env=False, overrides=overrides)
    b2r = parallel_eval(model_path, s2, workers=1, reused_env=True, overrides=overrides)
    p600 = b1f["passes"] + b1r["passes"] + b2f["passes"] + b2r["passes"]
    m600 = (b1f["mean"] + b1r["mean"] + b2f["mean"] + b2r["mean"]) / 4.0

    b1000 = parallel_eval(model_path, list(range(20000, 21000)), workers=workers, reused_env=False, overrides=overrides)
    p1600 = p600 + b1000["passes"]
    m1600 = (m600 * 600.0 + b1000["mean"] * 1000.0) / 1600.0

    print(
        f"  [{label:28s}] PDF={pdf['passes']}/5 ({pdf['mean']:.1f}) | "
        f"600={p600}/600 ({p600/6.0:5.2f}%, {m600:.1f}) | "
        f"1000={b1000['passes']}/1000 ({b1000['pass_rate']:5.2f}%, {b1000['mean']:.1f}) | "
        f"1600={p1600}/1600 ({p1600/16.0:5.2f}%, {m1600:.1f}) | "
        f"{size_mb:.2f}MB | {cpu_ms:.3f}ms/step | det={deterministic}",
        flush=True,
    )
    return {
        "label": label,
        "model_path": model_path,
        "overrides": overrides,
        "size_mb": round(size_mb, 3),
        "cpu_ms_per_step": round(cpu_ms, 3),
        "deterministic": deterministic,
        "pdf_5": {"passes": pdf["passes"], "pass_rate": pdf["pass_rate"], "mean": pdf["mean"]},
        "blind_600": {
            "passes": p600,
            "pass_rate": round(p600 / 6.0, 2),
            "mean": round(m600, 2),
            "1000_fresh": b1f["passes"],
            "1000_reuse": b1r["passes"],
            "2000_fresh": b2f["passes"],
            "2000_reuse": b2r["passes"],
        },
        "blind_1000": {
            "passes": b1000["passes"],
            "pass_rate": b1000["pass_rate"],
            "mean": b1000["mean"],
            "median": b1000["median"],
        },
        "grand_1600": {"passes": p1600, "pass_rate": round(p1600 / 16.0, 2), "mean": round(m1600, 2)},
    }


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Pure NumPy exact AUROC (Mann-Whitney U statistic, zero sklearn dependency)."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    # Handle ties via average rank
    sorted_s = y_score[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            avg_r = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_r
        i = j
    u = ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def generate_mechanistic_diagnostics(
    uag_model_path: str,
    history_path: str,
    ablation_rows: List[dict],
) -> dict:
    """Collect rollout telemetry on Dev episodes and generate all 4 publication diagnostic plots."""
    print("\n[Phase C.5] Generating 4 Mechanistic Diagnostic Figures...", flush=True)
    ag: UAGForkAgent = torch.load(uag_model_path, map_location="cpu", weights_only=False)
    ag.actor.eval()
    ag.dynamics.eval()
    ag.critics.eval()

    # Collect transitions across 80 dev episodes (with a few mild noisy rollouts if pure policy has <5 falls,
    # so pre-fall lead-time curve & AUROC have rich failure samples!)
    true_next_all = []
    pred_next_all = []
    hazard_all = []
    u_epi_all = []
    w_rel_all = []
    is_obstacle_all = []
    y_fall_within_10 = []
    prefall_curves = []  # each: length-25 hazard sequence ending at fall frame
    rng = np.random.default_rng(777)

    def _roll_collect(seed: int, noise_std: float = 0.0) -> bool:
        env = gym.make("BipedalWalker-v3", hardcore=True)
        st, _ = env.reset(seed=seed)
        ep_haz = []
        ep_u = []
        ep_w = []
        ep_obs_flag = []
        ep_true_ns = []
        ep_pred_ns = []
        fell = False

        while True:
            a, tel = ag.inspect_step(st, eval=True)
            if noise_std > 0.0:
                a_exec = np.clip(a + rng.normal(0.0, noise_std, size=4).astype(np.float32), -1.0, 1.0)
            else:
                a_exec = a
            with torch.no_grad():
                st_t = torch.from_numpy(np.asarray(st, dtype=np.float32)[None, :])
                ac_t = torch.from_numpy(a_exec[None, :])
                out = ag.dynamics.forward_all(st_t, ac_t, update_ema=False)
                pred_ns = out["next_state"].mean(dim=0)[0].numpy()
                haz = float(out["hazard_prob"].mean().item())
                u_e = float(out["u_epi"].item())
                w_r = float(out["w_rel"].item())

            ns, r, term, trunc, _ = env.step(a_exec)
            ns_arr = np.asarray(ns, dtype=np.float32)
            obs_flag = (float(np.min(st[17:21])) < 0.55) or (abs(float(st[0])) > 0.25)

            ep_true_ns.append(ns_arr)
            ep_pred_ns.append(pred_ns)
            ep_haz.append(haz)
            ep_u.append(u_e)
            ep_w.append(w_r)
            ep_obs_flag.append(obs_flag)

            st = ns_arr
            if term or trunc:
                fell = bool(term and float(r) <= -90.0)
                break
        env.close()

        n_t = len(ep_haz)
        labels = np.zeros(n_t, dtype=np.int32)
        if fell:
            labels[max(0, n_t - 10) :] = 1
            if n_t >= 25:
                prefall_curves.append(np.array(ep_haz[-25:], dtype=np.float64))
        true_next_all.extend(ep_true_ns)
        pred_next_all.extend(ep_pred_ns)
        hazard_all.extend(ep_haz)
        u_epi_all.extend(ep_u)
        w_rel_all.extend(ep_w)
        is_obstacle_all.extend(ep_obs_flag)
        y_fall_within_10.extend(labels.tolist())
        return fell

    n_clean_falls = 0
    for s in range(3000, 3060):
        if _roll_collect(s, noise_std=0.0):
            n_clean_falls += 1
    # Ensure at least 12 fall trajectories for statistically clean lead-time & AUROC curves
    extra_seed = 3060
    while len(prefall_curves) < 12 and extra_seed < 3160:
        _roll_collect(extra_seed, noise_std=0.22)
        extra_seed += 1

    true_ns = np.stack(true_next_all, axis=0)
    pred_ns = np.stack(pred_next_all, axis=0)
    haz_arr = np.array(hazard_all, dtype=np.float64)
    u_arr = np.array(u_epi_all, dtype=np.float64)
    w_arr = np.array(w_rel_all, dtype=np.float64)
    obs_arr = np.array(is_obstacle_all, dtype=bool)
    y10_arr = np.array(y_fall_within_10, dtype=np.int32)

    # Per-channel 1-step R^2
    ss_res = ((true_ns - pred_ns) ** 2).sum(axis=0)
    ss_tot = ((true_ns - true_ns.mean(axis=0, keepdims=True)) ** 2).sum(axis=0) + 1e-8
    r2_per_ch = np.clip(1.0 - ss_res / ss_tot, -1.0, 1.0)
    kin_r2 = float(r2_per_ch[KIN_IDX].mean())
    lidar_r2 = float(r2_per_ch[LIDAR_IDX].mean())
    lidar_mae = float(np.abs(true_ns[:, LIDAR_IDX] - pred_ns[:, LIDAR_IDX]).mean())
    auroc_10 = compute_auroc(y10_arr, haz_arr)

    hist = []
    if os.path.exists(history_path):
        with open(history_path, "r", encoding="utf-8") as f:
            hist = json.load(f)

    # ---- Figure 1: results/wm_accuracy.png ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    if hist:
        steps_m = [h["step"] / 1e6 for h in hist]
        ax = axes[0]
        ax.plot(steps_m, [h.get("wm_kin_mse", 0) for h in hist], label="Kinematics 1-Step MSE (s[0:14])", lw=2.0, color="#2563EB")
        ax.plot(steps_m, [h.get("wm_lidar_mae", 0) for h in hist], label="LiDAR 1-Step MAE (s[14:24])", lw=2.0, color="#EA580C")
        ax.plot(steps_m, [h.get("err2_ema", 0) for h in hist], label="2-Step Consistency Err", lw=1.8, ls="--", color="#7C3AED")
        ax.set_xlabel("Training Steps (Millions)")
        ax.set_ylabel("Prediction Error")
        ax.set_title("3-MLP Factorized World Model Convergence")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
    ch_names = [
        "angle", "ang_v", "vx", "vy", "hip1", "hip1_v", "kn1", "kn1_v", "cnt1",
        "hip2", "hip2_v", "kn2", "kn2_v", "cnt2",
    ] + [f"L{i}" for i in range(10)]
    colors = ["#2563EB" if i in KIN_IDX else ("#16A34A" if i in (8, 13) else "#EA580C") for i in range(24)]
    axes[1].bar(np.arange(24), r2_per_ch, color=colors, alpha=0.88)
    axes[1].set_xticks(np.arange(24))
    axes[1].set_xticklabels(ch_names, rotation=60, fontsize=7.5)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Held-Out 1-Step $R^2$")
    axes[1].set_title(f"IAAO Factorization: Kinematics $R^2$={kin_r2:.3f} vs LiDAR $R^2$={lidar_r2:.3f}")
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/wm_accuracy.png")
    plt.close(fig)

    # ---- Figure 2: results/hazard_leadtime.png ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    if prefall_curves:
        mat = np.stack(prefall_curves, axis=0)
        mean_c = mat.mean(axis=0)
        std_c = mat.std(axis=0)
        t_axis = np.arange(-24, 1)  # frames relative to fall (0 = fall frame)
        axes[0].plot(t_axis, mean_c, color="#DC2626", lw=2.4, label=f"Pre-Fall Mean $\\hat{{c}}_t$ (n={len(prefall_curves)})")
        axes[0].fill_between(t_axis, np.clip(mean_c - std_c, 0, 1), np.clip(mean_c + std_c, 0, 1), color="#FCA5A5", alpha=0.35)
        axes[0].axhline(ag.hazard_threshold, color="#0F172A", ls="--", lw=1.4, label=f"Shield Trigger $\\theta_{{safe}}$={ag.hazard_threshold:.2f}")
        axes[0].axhline(float(haz_arr[y10_arr == 0].mean()), color="#16A34A", ls=":", lw=1.6, label="Safe-Frame Baseline")
        axes[0].set_xlabel("Frames Relative to Real Fall (50 Hz, -10 = 0.2s Before Fall)")
        axes[0].set_ylabel("Predicted 10-Step Hazard Affordance $\\hat{c}_t$")
        axes[0].set_title("Where2Act-Inspired Early Fall Warning Lead-Time")
        axes[0].set_ylim(-0.02, 1.02)
        axes[0].grid(alpha=0.3)
        axes[0].legend(fontsize=8.5)
    axes[1].hist(haz_arr[y10_arr == 0], bins=30, density=True, alpha=0.65, color="#16A34A", label="Safe Frames")
    axes[1].hist(haz_arr[y10_arr == 1], bins=30, density=True, alpha=0.65, color="#DC2626", label="Within 10 Frames of Fall")
    axes[1].set_xlabel("Predicted Hazard Affordance $\\hat{c}_t$")
    axes[1].set_ylabel("Density")
    axes[1].set_title(f"10-Step Pre-Fall Detection Separation (AUROC = {auroc_10:.4f})")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=9)
    plt.tight_layout()
    plt.savefig("results/hazard_leadtime.png")
    plt.close(fig)

    # ---- Figure 3: results/epistemic_gate_analysis.png ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    u_flat = u_arr[~obs_arr]
    u_obs = u_arr[obs_arr]
    w_flat = w_arr[~obs_arr]
    w_obs = w_arr[obs_arr]
    p99 = float(np.percentile(u_arr, 98))
    axes[0].hist(np.clip(u_flat, 0, p99), bins=35, density=True, alpha=0.65, color="#2563EB", label=f"Flat / Benign (med={np.median(u_flat):.4f})")
    axes[0].hist(np.clip(u_obs, 0, p99), bins=35, density=True, alpha=0.65, color="#D97706", label=f"Obstacle / Tilt (med={np.median(u_obs):.4f})")
    axes[0].set_xlabel("3-MLP Epistemic Disagreement $u_{epi}(s, a)$")
    axes[0].set_ylabel("Density")
    axes[0].set_title(f"ART Reliability Gate: Flat $\\bar{{w}}_{{rel}}$={w_flat.mean():.2f} vs Obstacle $\\bar{{w}}_{{rel}}$={w_obs.mean():.2f}")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    if hist:
        steps_m = [h["step"] / 1e6 for h in hist]
        axes[1].plot(steps_m, [h.get("w_rel_mean", 0) * 100.0 for h in hist], lw=2.2, color="#059669", label="Mean Reliability Gate $w_{rel}$ (%)")
        axes[1].plot(steps_m, [h.get("mbpo_accept", 0) * 100.0 for h in hist], lw=2.2, color="#7C3AED", label="Reliable MBPO Accept Rate ($w_{rel}>0.8$, %)")
        axes[1].set_xlabel("Training Steps (Millions)")
        axes[1].set_ylabel("Percentage (%)")
        axes[1].set_ylim(0, 105)
        axes[1].set_title("Reliable MBPO Gate Acceptance & Model Confidence")
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig("results/epistemic_gate_analysis.png")
    plt.close(fig)

    # ---- Figure 4: results/route4_ablation_bar.png ----
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=160)
    labels = [r["label"] for r in ablation_rows]
    r600 = [r["blind_600"]["pass_rate"] for r in ablation_rows]
    r1000 = [r["blind_1000"]["pass_rate"] for r in ablation_rows]
    r1600 = [r["grand_1600"]["pass_rate"] for r in ablation_rows]
    x = np.arange(len(labels))
    w = 0.25
    b1 = ax.bar(x - w, r600, w, label="600-ep Dual Protocol", color="#3B82F6")
    b2 = ax.bar(x, r1000, w, label="1,000-ep Unseen (20000..20999)", color="#10B981")
    b3 = ax.bar(x + w, r1600, w, label="1,600-ep Grand Total", color="#F59E0B")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.35, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right", fontsize=9)
    min_y = max(70.0, min(r600 + r1000 + r1600) - 5.0)
    ax.set_ylim(min_y, 102.5)
    ax.set_ylabel("Hardcore Official Pass Rate (≥300, %)")
    ax.set_title("1,600-Episode Blind Ablation: Route 1 Baseline vs UAG-MBPO-FORK & Cross-Basin Fusion")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig("results/route4_ablation_bar.png")
    plt.close(fig)

    diag = {
        "eval_transitions": int(len(true_ns)),
        "clean_dev60_falls": int(n_clean_falls),
        "prefall_curves_collected": int(len(prefall_curves)),
        "kinematics_1step_r2": round(kin_r2, 4),
        "lidar_1step_r2": round(lidar_r2, 4),
        "lidar_1step_mae": round(lidar_mae, 4),
        "hazard_10step_auroc": round(auroc_10, 4),
        "u_epi_flat_median": round(float(np.median(u_flat)), 5),
        "u_epi_obstacle_median": round(float(np.median(u_obs)), 5),
        "w_rel_flat_mean": round(float(w_flat.mean()), 4),
        "w_rel_obstacle_mean": round(float(w_obs.mean()), 4),
    }
    print(f"  Diagnostics summary: {diag}", flush=True)
    return diag


def main() -> None:
    p = argparse.ArgumentParser(description="Phase C: Full Ablation, Cross-Basin Fusion & Diagnostics")
    p.add_argument("--uag-model", type=str, default="tqc_uag_mbpo_fork.model")
    p.add_argument("--snapshot-dir", type=str, default="results/uag_snapshots")
    p.add_argument("--history-path", type=str, default="runs/uag_mbpo_fork/history.json")
    p.add_argument("--route1-model", type=str, default="tqc_route1_cvar.model")
    p.add_argument("--incumbent-model", type=str, default="tqc.model")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--skip-crossbasin", action="store_true")
    args = p.parse_args()

    set_global_seed(2026)
    dev_seeds = list(range(3000, 3200))

    # 1. Select best UAG snapshot / Model Soup on Dev(200)
    uag_best_path, soup_info = build_best_uag_soup(
        args.uag_model, args.snapshot_dir, dev_seeds, args.workers, out_soup_path="tqc_uag_best.model"
    )
    with open("results/uag_soup_selection.json", "w", encoding="utf-8") as f:
        json.dump(soup_info, f, indent=2)

    # 2. Tune test-time 2-step shield on Dev(200)
    shield_info = tune_uag_shield_on_dev(uag_best_path, dev_seeds, args.workers)

    # 3. Cross-Basin CVaR Fusion (New Conservative Gait + Legacy Sprint Champions)
    cross_info = None
    if not args.skip_crossbasin:
        cross_info = build_cross_basin_fusion(
            uag_best_path,
            [args.incumbent_model, "tqc_soup.model"],
            dev_seeds,
            args.workers,
            out_path="tqc_crossbasin_cvar.model",
        )

    # 4. Full 1,600-Episode Blind Ablation Table
    print("\n[Phase C.4] Running Full 1,600-Episode Blind Ablation Suite...", flush=True)
    ablation_rows = []
    ablation_rows.append(eval_full_1600("Incumbent tqc.model (S9B)", args.incumbent_model, args.workers))
    if os.path.exists(args.route1_model):
        ablation_rows.append(eval_full_1600("Route 1: CVaR Ensemble", args.route1_model, args.workers))
    ablation_rows.append(
        eval_full_1600("UAG-MBPO-FORK (Pure Actor)", uag_best_path, args.workers, {"shield_enabled": False})
    )
    ablation_rows.append(
        eval_full_1600("UAG-MBPO-FORK (+2-Step Shield)", uag_best_path, args.workers, {"shield_enabled": True})
    )
    if cross_info is not None and os.path.exists("tqc_crossbasin_cvar.model"):
        ablation_rows.append(eval_full_1600("Cross-Basin CVaR Fusion", "tqc_crossbasin_cvar.model", args.workers))

    # 5. Mechanistic Diagnostics + 4 Figures
    diag_summary = generate_mechanistic_diagnostics(uag_best_path, args.history_path, ablation_rows)

    full_report = {
        "soup_selection": soup_info,
        "shield_tuning": shield_info,
        "cross_basin_fusion": cross_info,
        "ablation_1600": ablation_rows,
        "diagnostics": diag_summary,
    }
    with open("results/phase_c_ablation_report.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    print("\n=== Phase C Complete! Saved results/phase_c_ablation_report.json ===", flush=True)


if __name__ == "__main__":
    main()
