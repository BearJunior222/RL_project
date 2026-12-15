"""
Local Interactive Testing & Visualization Platform for BipedalWalker RL Agents.

Zero external web framework dependencies (uses Python stdlib ThreadingHTTPServer
+ Pillow for smooth MJPEG live video streaming).

Usage:
    python platform_app.py
    python platform_app.py --port 8765 --no-browser
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import pickle
import random
import sys
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from terrain_env import (
    DIFFICULTY_PRESETS,
    FINISH_LINE_X,
    get_episode_outcome,
    make_custom_env,
    resolve_terrain_config,
)

# Required so torch.load() can unpickle `train.Agent`
from train import *  # noqa: F401, F403


WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
UI_HTML_PATH = os.path.join(WORKSPACE_DIR, "platform_ui.html")
RESULTS_DIR = os.path.join(WORKSPACE_DIR, "results")

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "runs",
    "node_modules",
    ".ipynb_checkpoints",
}


class SB3WeightsAgentAdapter:
    """
    Auto-adapter for pickled Agent objects storing SB3-style `weights` OrderedDict
    (latent_pi.*.weight/bias + mu.weight/bias) and optional `obs_rms` normalization,
    without requiring the external author's original train.py.
    """

    def __init__(self, raw_obj: Any):
        weights = raw_obj.weights
        layer_indices = sorted(
            {
                int(k.split(".")[1])
                for k in weights.keys()
                if k.startswith("latent_pi.") and k.endswith(".weight")
            }
        )
        layers: List[torch.nn.Module] = []
        for idx in layer_indices:
            w = weights[f"latent_pi.{idx}.weight"].float().cpu()
            b = weights[f"latent_pi.{idx}.bias"].float().cpu()
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            with torch.no_grad():
                lin.weight.copy_(w)
                lin.bias.copy_(b)
            layers.append(lin)
            layers.append(torch.nn.ReLU())
        self.latent_pi = torch.nn.Sequential(*layers)

        mu_w = weights["mu.weight"].float().cpu()
        mu_b = weights["mu.bias"].float().cpu()
        self.mu = torch.nn.Linear(mu_w.shape[1], mu_w.shape[0])
        with torch.no_grad():
            self.mu.weight.copy_(mu_w)
            self.mu.bias.copy_(mu_b)

        self.actor = torch.nn.Sequential(self.latent_pi, self.mu)
        self.actor.eval()

        obs_rms = getattr(raw_obj, "obs_rms", None)
        if isinstance(obs_rms, dict) and "mean" in obs_rms and "var" in obs_rms:
            self.obs_mean = np.asarray(obs_rms["mean"], dtype=np.float32)
            self.obs_std = np.sqrt(np.asarray(obs_rms["var"], dtype=np.float32) + 1e-8).astype(np.float32)
        else:
            self.obs_mean = None
            self.obs_std = None
        self.metadata = getattr(raw_obj, "metadata", {})

    def select_action(self, state, eval: bool = True) -> np.ndarray:
        s = np.asarray(state, dtype=np.float32)
        if self.obs_mean is not None:
            s = np.clip((s - self.obs_mean) / self.obs_std, -10.0, 10.0)
        single = s.ndim == 1
        if single:
            s = s[None, :]
        with torch.no_grad():
            x = torch.from_numpy(s)
            action = torch.tanh(self.mu(self.latent_pi(x))).numpy()
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        return action[0] if single else action


class ModelRegistry:
    """Indexes local model files and caches loaded Agent instances safely."""

    def __init__(self, default_dir: str):
        self.default_dir = os.path.abspath(default_dir)
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[float, Any, Dict[str, Any]]] = {}

    def scan(self, root_dir: Optional[str] = None, max_depth: int = 3) -> Dict[str, Any]:
        target_dir = os.path.abspath(root_dir) if root_dir else self.default_dir
        if not os.path.isdir(target_dir):
            return {"ok": False, "error": f"目录不存在: {target_dir}", "dir": target_dir, "models": []}

        found: List[Dict[str, Any]] = []
        base_depth = target_dir.rstrip(os.sep).count(os.sep)

        for cur_root, dirs, files in os.walk(target_dir):
            cur_depth = cur_root.rstrip(os.sep).count(os.sep) - base_depth
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and cur_depth < max_depth]
            for fname in files:
                low = fname.lower()
                if not (low.endswith(".model") or low.endswith(".pt") or low.endswith(".pth")):
                    continue
                full_path = os.path.join(cur_root, fname)
                rel_path = os.path.relpath(full_path, target_dir).replace("\\", "/")
                try:
                    st = os.stat(full_path)
                except OSError:
                    continue
                is_ckpt = "checkpoint" in low or low.endswith("_ckpt.pt")
                found.append(
                    {
                        "name": fname,
                        "rel_path": rel_path,
                        "path": full_path,
                        "size_kb": round(st.st_size / 1024.0, 1),
                        "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                        "mtime_ts": st.st_mtime,
                        "kind": "checkpoint" if is_ckpt else "agent",
                        "recommended": fname == "tqc.model",
                    }
                )

        # Put tqc.model first, then other agent models, then checkpoints
        found.sort(
            key=lambda x: (
                0 if x["name"] == "tqc.model" else (1 if x["kind"] == "agent" else 2),
                -x["mtime_ts"],
            )
        )
        return {"ok": True, "dir": target_dir, "models": found}

    def _load_sibling_classes(self, model_dir: str) -> Dict[str, Any]:
        """Load class definitions from sibling .py files in a teammate's model folder."""
        ignore = {"platform_app.py", "terrain_env.py", "evaluate.py", "benchmark_all.py"}
        class_map: Dict[str, Any] = {}
        if not os.path.isdir(model_dir):
            return class_map
        if model_dir not in sys.path:
            sys.path.insert(0, model_dir)
        for fname in sorted(os.listdir(model_dir)):
            if not fname.endswith(".py") or fname in ignore:
                continue
            fpath = os.path.join(model_dir, fname)
            mod_name = f"_ext_model_{abs(hash(fpath)) % 10**9}"
            try:
                spec = importlib.util.spec_from_file_location(mod_name, fpath)
                if spec is None or spec.loader is None:
                    continue
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                for attr_name in dir(mod):
                    val = getattr(mod, attr_name)
                    if isinstance(val, type):
                        class_map[attr_name] = val
            except Exception:
                continue
        return class_map

    def _torch_load_portable(self, abs_path: str) -> Tuple[Any, bool]:
        """
        Load a pickled Agent model portably across:
        1) Standard PyTorch <=2.5 / 2.6+ (`weights_only=False` fallback)
        2) CUDA-saved models on CPU-only / macOS machines (`map_location='cpu'`)
        3) Independently trained teammate models whose classes live in sibling .py files.
        """
        map_loc = None if torch.cuda.is_available() else torch.device("cpu")
        zero_arg_ok = False
        last_err: Optional[Exception] = None

        # Attempt 1: Exact zero-arg course load (when on compatible device)
        if map_loc is None:
            try:
                obj = torch.load(abs_path)
                return obj, True
            except Exception as exc:
                last_err = exc

        # Attempt 2: Explicit weights_only=False + portable map_location='cpu'
        try:
            obj = torch.load(abs_path, map_location="cpu", weights_only=False)
            return obj, zero_arg_ok
        except Exception as exc:
            last_err = exc

        # Attempt 3: Custom unpickler resolving classes from sibling .py files in model folder
        sibling_classes = self._load_sibling_classes(os.path.dirname(abs_path))
        if sibling_classes:
            class _SiblingUnpickler(pickle.Unpickler):
                def find_class(self, module, name):
                    if name in sibling_classes:
                        return sibling_classes[name]
                    return super().find_class(module, name)

            class _PickleProxy:
                Unpickler = _SiblingUnpickler
                @staticmethod
                def load(f, **kw):
                    return _SiblingUnpickler(f).load()

            try:
                obj = torch.load(
                    abs_path,
                    map_location="cpu",
                    weights_only=False,
                    pickle_module=_PickleProxy,
                )
                return obj, False
            except Exception as exc:
                last_err = exc

        raise RuntimeError(
            f"无法加载模型 {os.path.basename(abs_path)}: {last_err}。"
            "如果是独立训练的模型，请确保其对应的定义代码 .py 与 .model 放在同一文件夹中。"
        )

    def load(self, model_path: str) -> Tuple[Any, Dict[str, Any]]:
        abs_path = os.path.abspath(model_path)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"模型文件不存在: {abs_path}")

        mtime = os.path.getmtime(abs_path)
        with self._lock:
            cached = self._cache.get(abs_path)
            if cached is not None and cached[0] == mtime:
                return cached[1], cached[2]

        obj, zero_arg_ok = self._torch_load_portable(abs_path)

        # Auto-adapt SB3-style `weights` + `obs_rms` Agent objects (e.g., teammate a2c.model)
        if (
            not hasattr(obj, "actor")
            and hasattr(obj, "weights")
            and isinstance(getattr(obj, "weights", None), dict)
            and "mu.weight" in obj.weights
        ):
            obj = SB3WeightsAgentAdapter(obj)

        if not hasattr(obj, "select_action"):
            raise ValueError(
                f"文件 {os.path.basename(abs_path)} 不是包含 select_action(state, eval) 的可评测 Agent 模型（可能是训练断点文件）。"
            )

        # Ensure CPU safety on machines without CUDA
        if not torch.cuda.is_available():
            if hasattr(obj, "device"):
                try:
                    obj.device = torch.device("cpu")
                except Exception:
                    pass
            for attr_name in dir(obj):
                val = getattr(obj, attr_name, None)
                if isinstance(val, torch.nn.Module):
                    val.to("cpu")

        param_count = 0
        counted_ids = set()
        for attr_name in ("actors", "actor", "dynamics", "critics", "policy", "net", "model"):
            mod = getattr(obj, attr_name, None)
            if isinstance(mod, torch.nn.Module):
                mod.eval()
                for p in mod.parameters():
                    if id(p) not in counted_ids:
                        counted_ids.add(id(p))
                        param_count += p.numel()

        cls_name = obj.__class__.__name__
        if cls_name == "UAGForkAgent":
            agent_type = "UAG-MBPO-FORK (3-MLP World Model + 2-Step Shield)"
        elif cls_name == "CriticGatedEnsembleAgent":
            agent_type = f"CVaR Risk-Gated Ensemble ({len(getattr(obj, 'actors', []))} Actors)"
        elif cls_name == "SB3WeightsAgentAdapter":
            agent_type = "SB3 External Adapter"
        else:
            agent_type = "TQC Policy Agent"

        meta = {
            "name": os.path.basename(abs_path),
            "path": abs_path,
            "size_kb": round(os.path.getsize(abs_path) / 1024.0, 1),
            "agent_class": f"{obj.__class__.__module__}.{cls_name}",
            "agent_type": agent_type,
            "param_count": int(param_count),
            "zero_arg_torch_load": zero_arg_ok,
        }
        with self._lock:
            self._cache[abs_path] = (mtime, obj, meta)
        return obj, meta


class VisualRunner:
    """Runs a single episode in real time, streaming JPEG frames + telemetry."""

    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._paused = False
        self._speed = 1.0
        self._frame_bytes: Optional[bytes] = None
        self._frame_id = 0
        self._telemetry: Dict[str, Any] = {
            "status": "idle",
            "model_name": "",
            "difficulty": "hardcore",
            "difficulty_name": "L3 官方困难",
            "seed": None,
            "step": 0,
            "max_steps": 2000,
            "last_reward": 0.0,
            "total_reward": 0.0,
            "pass_threshold": 300.0,
            "actions": [0.0, 0.0, 0.0, 0.0],
            "terrain_stats": {},
            "reward_curve": [],
            "speed": 1.0,
            "paused": False,
            "error": "",
        }

    def _encode_frame(self, rgb_array: np.ndarray) -> bytes:
        img = Image.fromarray(rgb_array)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82)
        return buf.getvalue()

    def start(
        self,
        model_path: str,
        difficulty: str = "hardcore",
        custom_config: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        pass_threshold: float = 300.0,
        speed: float = 1.0,
    ) -> Dict[str, Any]:
        # Validate model first before stopping existing run
        agent, meta = self.registry.load(model_path)
        actual_seed = int(seed) if seed is not None else random.randint(1, 99999)
        cfg = resolve_terrain_config(difficulty, custom_config)

        self.stop()
        self._stop_event = threading.Event()
        with self._lock:
            self._paused = False
            self._speed = float(np.clip(speed, 0.25, 4.0))
            self._telemetry = {
                "status": "running",
                "model_name": meta["name"],
                "model_path": meta["path"],
                "difficulty": difficulty,
                "difficulty_name": cfg.get("short_name", difficulty),
                "seed": actual_seed,
                "step": 0,
                "max_steps": int(cfg.get("max_episode_steps", 2000)),
                "last_reward": 0.0,
                "total_reward": 0.0,
                "pass_threshold": float(pass_threshold),
                "actions": [0.0, 0.0, 0.0, 0.0],
                "terrain_stats": {},
                "reward_curve": [],
                "speed": self._speed,
                "paused": False,
                "error": "",
            }

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(agent, difficulty, custom_config, actual_seed, float(pass_threshold)),
            daemon=True,
        )
        self._thread.start()
        return {"ok": True, "seed": actual_seed, "model": meta, "difficulty": difficulty}

    def _run_loop(
        self,
        agent: Any,
        difficulty: str,
        custom_config: Optional[Dict[str, Any]],
        seed: int,
        pass_threshold: float,
    ) -> None:
        env = None
        try:
            env = make_custom_env(difficulty, custom_config, render_mode="rgb_array")
            state, _ = env.reset(seed=seed)
            terrain_stats = dict(getattr(env.unwrapped, "terrain_stats", {}))

            first_frame = env.render()
            if first_frame is not None:
                jpeg = self._encode_frame(first_frame)
                with self._frame_cond:
                    self._frame_bytes = jpeg
                    self._frame_id += 1
                    self._telemetry["terrain_stats"] = terrain_stats
                    self._frame_cond.notify_all()

            total_reward = 0.0
            step = 0
            curve: List[List[float]] = []

            while not self._stop_event.is_set():
                with self._lock:
                    paused = self._paused
                    speed = self._speed
                if paused:
                    time.sleep(0.05)
                    continue

                t0 = time.perf_counter()
                wm_tel: Dict[str, Any] = {}
                if hasattr(agent, "inspect_step"):
                    try:
                        action, wm_tel = agent.inspect_step(state)
                    except TypeError:
                        action, wm_tel = agent.inspect_step(state, eval=True)
                else:
                    action = agent.select_action(state, eval=True)
                state, reward, terminated, truncated, _ = env.step(action)
                r = float(reward)
                total_reward += r
                step += 1

                if step % 4 == 0 or terminated or truncated:
                    curve.append([step, round(total_reward, 2)])
                    if len(curve) > 260:
                        curve = curve[::2]

                frame = env.render()
                jpeg = self._encode_frame(frame) if frame is not None else None

                outcome = get_episode_outcome(env, bool(terminated), bool(truncated))
                done = bool(terminated or truncated)
                status = "running"
                if done:
                    if total_reward >= pass_threshold:
                        status = "success"
                    elif outcome["reached_goal"]:
                        status = "goal_under_threshold"
                    elif outcome["timed_out"]:
                        status = "timeout"
                    else:
                        status = "failed"

                with self._frame_cond:
                    if jpeg is not None:
                        self._frame_bytes = jpeg
                        self._frame_id += 1
                    self._telemetry.update(
                        {
                            "status": status,
                            "step": step,
                            "last_reward": round(r, 4),
                            "total_reward": round(total_reward, 3),
                            "progress_pct": outcome["progress_pct"],
                            "pos_x": outcome["x"],
                            "finish_x": outcome["finish_x"],
                            "reached_goal": outcome["reached_goal"],
                            "fell": outcome["fell"],
                            "actions": [round(float(a), 3) for a in action],
                            "world_model": wm_tel,
                            "terrain_stats": terrain_stats,
                            "reward_curve": curve,
                            "speed": speed,
                            "paused": paused,
                        }
                    )
                    self._frame_cond.notify_all()

                if done:
                    break

                # Target ~36 FPS at 1.0x speed
                target_dt = 1.0 / (36.0 * max(speed, 0.25))
                elapsed = time.perf_counter() - t0
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)

            if self._stop_event.is_set():
                with self._lock:
                    if self._telemetry.get("status") == "running":
                        self._telemetry["status"] = "stopped"
        except Exception as exc:
            with self._frame_cond:
                self._telemetry["status"] = "error"
                self._telemetry["error"] = str(exc)
                self._frame_cond.notify_all()
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass

    def control(self, action: str, speed: Optional[float] = None) -> Dict[str, Any]:
        with self._lock:
            if action == "pause":
                self._paused = True
                self._telemetry["paused"] = True
            elif action == "resume":
                self._paused = False
                self._telemetry["paused"] = False
            elif action == "speed" and speed is not None:
                self._speed = float(np.clip(speed, 0.25, 4.0))
                self._telemetry["speed"] = self._speed
        if action == "stop":
            self.stop()
        return self.get_telemetry()

    def stop(self) -> None:
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self._thread = None

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._telemetry)

    def wait_next_frame(self, last_id: int, timeout: float = 1.0) -> Tuple[int, Optional[bytes]]:
        with self._frame_cond:
            if self._frame_id == last_id:
                self._frame_cond.wait(timeout=timeout)
            return self._frame_id, self._frame_bytes


class BatchEvaluator:
    """Runs multi-difficulty batch evaluations on random terrains in the background."""

    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._state: Dict[str, Any] = {
            "status": "idle",
            "model_name": "",
            "model_path": "",
            "pass_threshold": 300.0,
            "completed": 0,
            "total": 0,
            "current_difficulty": "",
            "elapsed_sec": 0.0,
            "overall": {},
            "by_difficulty": [],
            "episodes": [],
            "error": "",
        }

    def start(
        self,
        model_path: str,
        difficulties: List[str],
        custom_config: Optional[Dict[str, Any]] = None,
        maps_per_difficulty: int = 10,
        pass_threshold: float = 300.0,
        pass_mode: str = "score",
        seed_mode: str = "random",
        base_seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        agent, meta = self.registry.load(model_path)
        diffs = [d for d in difficulties if d in DIFFICULTY_PRESETS or d == "custom"]
        if not diffs:
            raise ValueError("请至少选择一个地图难度。")
        n_maps = int(np.clip(maps_per_difficulty, 1, 100))
        mode = "goal" if pass_mode == "goal" else "score"

        self.stop()
        self._stop_event = threading.Event()

        # Generate terrain seeds for every difficulty
        rng = random.Random(int(base_seed)) if (seed_mode == "fixed" and base_seed is not None) else random.Random()
        plan: List[Tuple[str, int]] = []
        for d in diffs:
            if seed_mode == "fixed" and base_seed is not None:
                seeds = [int(base_seed) + i for i in range(n_maps)]
            else:
                seeds = rng.sample(range(1, 99999), k=n_maps)
            for s in seeds:
                plan.append((d, s))

        with self._lock:
            self._state = {
                "status": "running",
                "model_name": meta["name"],
                "model_path": meta["path"],
                "pass_mode": mode,
                "pass_threshold": float(pass_threshold),
                "completed": 0,
                "total": len(plan),
                "current_difficulty": diffs[0],
                "elapsed_sec": 0.0,
                "overall": {
                    "count": 0,
                    "passed": 0,
                    "reached_goal": 0,
                    "score_passed": 0,
                    "success_rate": 0.0,
                    "goal_rate": 0.0,
                    "score_rate": 0.0,
                    "mean": 0.0,
                    "std": 0.0,
                    "min": 0.0,
                    "max": 0.0,
                },
                "by_difficulty": [],
                "episodes": [],
                "error": "",
            }

        self._thread = threading.Thread(
            target=self._run_batch,
            args=(agent, diffs, plan, custom_config, float(pass_threshold), mode),
            daemon=True,
        )
        self._thread.start()
        return {"ok": True, "total": len(plan), "model": meta, "pass_mode": mode}

    def _compute_stats(
        self,
        diffs: List[str],
        episodes: List[Dict[str, Any]],
        pass_threshold: float,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        if not episodes:
            return (
                {
                    "count": 0,
                    "passed": 0,
                    "reached_goal": 0,
                    "score_passed": 0,
                    "success_rate": 0.0,
                    "goal_rate": 0.0,
                    "score_rate": 0.0,
                    "mean": 0.0,
                    "std": 0.0,
                    "min": 0.0,
                    "max": 0.0,
                },
                [],
            )

        rewards = np.array([e["reward"] for e in episodes], dtype=np.float64)
        passed = int(sum(1 for e in episodes if e["passed"]))
        goals = int(sum(1 for e in episodes if e["reached_goal"]))
        score_p = int(sum(1 for e in episodes if e["reward"] >= pass_threshold))
        overall = {
            "count": len(episodes),
            "passed": passed,
            "reached_goal": goals,
            "score_passed": score_p,
            "success_rate": round(passed / len(episodes) * 100.0, 1),
            "goal_rate": round(goals / len(episodes) * 100.0, 1),
            "score_rate": round(score_p / len(episodes) * 100.0, 1),
            "mean": round(float(rewards.mean()), 2),
            "std": round(float(rewards.std()), 2),
            "min": round(float(rewards.min()), 2),
            "max": round(float(rewards.max()), 2),
        }

        by_diff: List[Dict[str, Any]] = []
        for d in diffs:
            sub = [e for e in episodes if e["difficulty"] == d]
            if not sub:
                continue
            sr = np.array([e["reward"] for e in sub], dtype=np.float64)
            sp = int(sum(1 for e in sub if e["passed"]))
            sg = int(sum(1 for e in sub if e["reached_goal"]))
            cfg_name = DIFFICULTY_PRESETS[d]["short_name"] if d in DIFFICULTY_PRESETS else "自定义地貌"
            by_diff.append(
                {
                    "difficulty": d,
                    "name": cfg_name,
                    "count": len(sub),
                    "passed": sp,
                    "reached_goal": sg,
                    "success_rate": round(sp / len(sub) * 100.0, 1),
                    "goal_rate": round(sg / len(sub) * 100.0, 1),
                    "mean": round(float(sr.mean()), 2),
                    "std": round(float(sr.std()), 2),
                    "min": round(float(sr.min()), 2),
                    "max": round(float(sr.max()), 2),
                }
            )
        return overall, by_diff

    def _run_batch(
        self,
        agent: Any,
        diffs: List[str],
        plan: List[Tuple[str, int]],
        custom_config: Optional[Dict[str, Any]],
        pass_threshold: float,
        pass_mode: str,
    ) -> None:
        t0 = time.perf_counter()
        episodes: List[Dict[str, Any]] = []
        env_cache: Dict[str, Any] = {}

        try:
            for diff, seed in plan:
                if self._stop_event.is_set():
                    break

                if diff not in env_cache:
                    env_cache[diff] = make_custom_env(diff, custom_config, render_mode=None)
                env = env_cache[diff]

                state, _ = env.reset(seed=int(seed))
                tstats = dict(getattr(env.unwrapped, "terrain_stats", {}))
                ep_reward = 0.0
                steps = 0
                outcome = {"x": 0.0, "finish_x": round(FINISH_LINE_X, 2), "progress_pct": 0.0, "reached_goal": False, "fell": False, "timed_out": False}
                while True:
                    if self._stop_event.is_set():
                        break
                    action = agent.select_action(state, eval=True)
                    state, reward, terminated, truncated, _ = env.step(action)
                    ep_reward += float(reward)
                    steps += 1
                    if terminated or truncated:
                        outcome = get_episode_outcome(env, bool(terminated), bool(truncated))
                        break

                if self._stop_event.is_set():
                    break

                passed = outcome["reached_goal"] if pass_mode == "goal" else bool(ep_reward >= pass_threshold)
                if passed:
                    outcome_label = "官方达标" if pass_mode == "score" else "抵达终点"
                elif outcome["reached_goal"]:
                    outcome_label = f"过线未达{int(pass_threshold)}"
                elif outcome["timed_out"]:
                    outcome_label = "超时未达"
                else:
                    outcome_label = "摔倒"

                cfg_name = DIFFICULTY_PRESETS[diff]["short_name"] if diff in DIFFICULTY_PRESETS else "自定义地貌"
                episodes.append(
                    {
                        "index": len(episodes) + 1,
                        "difficulty": diff,
                        "difficulty_name": cfg_name,
                        "seed": int(seed),
                        "reward": round(ep_reward, 2),
                        "steps": int(steps),
                        "passed": bool(passed),
                        "reached_goal": bool(outcome["reached_goal"]),
                        "fell": bool(outcome["fell"]),
                        "timed_out": bool(outcome["timed_out"]),
                        "progress_pct": outcome["progress_pct"],
                        "outcome_label": outcome_label,
                        "landforms": tstats.get("landforms", []),
                        "total_obstacles": tstats.get("total_obstacles", 0),
                    }
                )
                overall, by_diff = self._compute_stats(diffs, episodes, pass_threshold)
                with self._lock:
                    self._state.update(
                        {
                            "completed": len(episodes),
                            "current_difficulty": cfg_name,
                            "elapsed_sec": round(time.perf_counter() - t0, 1),
                            "overall": overall,
                            "by_difficulty": by_diff,
                            "episodes": list(episodes),
                        }
                    )

            with self._lock:
                self._state["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                self._state["status"] = "stopped" if self._stop_event.is_set() else "done"
        except Exception as exc:
            with self._lock:
                self._state["status"] = "error"
                self._state["error"] = str(exc)
        finally:
            for e in env_cache.values():
                try:
                    e.close()
                except Exception:
                    pass

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        self._thread = None
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._state)


class PlatformState:
    def __init__(self, workspace_dir: str):
        self.registry = ModelRegistry(workspace_dir)
        self.visual = VisualRunner(self.registry)
        self.batch = BatchEvaluator(self.registry)


def make_handler(platform: PlatformState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output concise
            pass

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                if not os.path.isfile(UI_HTML_PATH):
                    self._send_json({"error": "platform_ui.html not found"}, status=404)
                    return
                with open(UI_HTML_PATH, "rb") as f:
                    self._send_bytes(f.read(), "text/html; charset=utf-8")
                return

            if path == "/api/presets":
                self._send_json({"presets": list(DIFFICULTY_PRESETS.values())})
                return

            if path == "/api/models":
                dir_param = query.get("dir", [None])[0]
                self._send_json(platform.registry.scan(dir_param))
                return

            if path == "/api/showcase/info":
                gif_path = os.path.join(RESULTS_DIR, "showcase_success.gif")
                has_gif = os.path.isfile(gif_path)
                self._send_json(
                    {
                        "available": has_gif,
                        "gif_url": "/results/showcase_success.gif" if has_gif else "",
                        "seed": 1,
                        "difficulty": "hardcore",
                        "reward": 318.19,
                        "description": "最终冠军 tqc.model（物理专家+防遗忘监督微调）官方 Hardcore 地形 (Seed=1) 满分通关实录：稳定跨越木桩、上下楼梯与深坑障碍，得分 318.19 分。",
                    }
                )
                return

            if path.startswith("/results/"):
                fname = os.path.basename(path)
                fpath = os.path.join(RESULTS_DIR, fname)
                if not os.path.isfile(fpath):
                    self._send_json({"error": "File not found"}, status=404)
                    return
                ctype = "image/gif" if fname.endswith(".gif") else (
                    "image/png" if fname.endswith(".png") else "application/octet-stream"
                )
                with open(fpath, "rb") as f:
                    self._send_bytes(f.read(), ctype)
                return

            if path == "/api/visual/telemetry":
                self._send_json(platform.visual.get_telemetry())
                return

            if path == "/api/visual/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Connection", "close")
                self.end_headers()
                last_id = -1
                try:
                    while True:
                        fid, jpeg = platform.visual.wait_next_frame(last_id, timeout=1.0)
                        if jpeg is None:
                            continue
                        last_id = fid
                        chunk = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                            + jpeg
                            + b"\r\n"
                        )
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return

            if path == "/api/batch/status":
                self._send_json(platform.batch.get_status())
                return

            self._send_json({"error": f"Unknown endpoint: {path}"}, status=404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, status=400)
                return

            try:
                if path == "/api/models/load":
                    _, meta = platform.registry.load(body["model_path"])
                    self._send_json({"ok": True, "model": meta})
                    return

                if path == "/api/visual/start":
                    res = platform.visual.start(
                        model_path=body["model_path"],
                        difficulty=body.get("difficulty", "hardcore"),
                        custom_config=body.get("custom_config"),
                        seed=body.get("seed"),
                        pass_threshold=float(body.get("pass_threshold", 300.0)),
                        speed=float(body.get("speed", 1.0)),
                    )
                    self._send_json(res)
                    return

                if path == "/api/visual/control":
                    tel = platform.visual.control(
                        action=str(body.get("action", "")),
                        speed=body.get("speed"),
                    )
                    self._send_json({"ok": True, "telemetry": tel})
                    return

                if path == "/api/batch/start":
                    res = platform.batch.start(
                        model_path=body["model_path"],
                        difficulties=body.get("difficulties", ["hardcore"]),
                        custom_config=body.get("custom_config"),
                        maps_per_difficulty=int(body.get("maps_per_difficulty", 10)),
                        pass_threshold=float(body.get("pass_threshold", 300.0)),
                        pass_mode=str(body.get("pass_mode", "score")),
                        seed_mode=str(body.get("seed_mode", "random")),
                        base_seed=body.get("base_seed"),
                    )
                    self._send_json(res)
                    return

                if path == "/api/batch/stop":
                    st = platform.batch.stop()
                    self._send_json({"ok": True, "status": st})
                    return

                self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, status=404)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="BipedalWalker Local Evaluation & Visualization Platform")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8765, help="Bind port")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    platform = PlatformState(WORKSPACE_DIR)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(platform))
    url = f"http://{args.host}:{args.port}"
    print(f"[BipedalWalker Testing Platform] Running at {url} (Ctrl+C to stop)", flush=True)

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down platform...", flush=True)
    finally:
        platform.visual.stop()
        platform.batch.stop()
        server.server_close()


if __name__ == "__main__":
    main()
