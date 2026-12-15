"""
Custom multi-landform & multi-difficulty BipedalWalker environment wrapper.

Supports 8 built-in difficulty/landform presets plus fully customizable landform
combinations while preserving 100% seed-exact physics compatibility with official
Gymnasium `BipedalWalker-v3` on both `normal` (hardcore=False) and `hardcore`
(hardcore=True) presets.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.bipedal_walker import (
    BipedalWalker,
    SCALE,
    TERRAIN_GRASS,
    TERRAIN_HEIGHT,
    TERRAIN_LENGTH,
    TERRAIN_STARTPAD,
    TERRAIN_STEP,
)
from gymnasium.wrappers import TimeLimit


DIFFICULTY_PRESETS: Dict[str, Dict[str, Any]] = {
    "normal": {
        "id": "normal",
        "name": "L1 · 简单标准 (Official Normal)",
        "short_name": "L1 简单标准",
        "category": "梯度难度",
        "description": "100% 等价于官方 BipedalWalker-v3 (hardcore=False)，纯起伏草地地形。",
        "official_mode": True,
        "hardcore": False,
        "max_episode_steps": 1600,
        "roughness": 1.0,
        "obstacles": [],
        "grass_gap": (TERRAIN_GRASS // 2, TERRAIN_GRASS),
        "stump_range": (1, 3),
        "stair_steps_range": (3, 5),
        "stair_width_range": (4, 5),
        "pit_range": (3, 5),
    },
    "medium": {
        "id": "medium",
        "name": "L2 · 进阶综合 (Medium Mixed)",
        "short_name": "L2 进阶综合",
        "category": "梯度难度",
        "description": "包含草地、矮木桩、缓楼梯与窄深坑，障碍间隔更宽，难度介于 Normal 与 Hardcore 之间。",
        "official_mode": False,
        "hardcore": True,
        "max_episode_steps": 2000,
        "roughness": 0.85,
        "obstacles": ["stump", "stairs", "pit"],
        "grass_gap": (10, 16),
        "stump_range": (1, 2),
        "stair_steps_range": (2, 4),
        "stair_width_range": (4, 6),
        "pit_range": (2, 4),
    },
    "hardcore": {
        "id": "hardcore",
        "name": "L3 · 官方困难 (Official Hardcore)",
        "short_name": "L3 官方困难",
        "category": "梯度难度",
        "description": "100% 等价于官方 BipedalWalker-v3 (hardcore=True)，同种子物理与得分与课程评测完全一致。",
        "official_mode": True,
        "hardcore": True,
        "max_episode_steps": 2000,
        "roughness": 1.0,
        "obstacles": ["stump", "stairs", "pit"],
        "grass_gap": (TERRAIN_GRASS // 2, TERRAIN_GRASS),
        "stump_range": (1, 3),
        "stair_steps_range": (3, 5),
        "stair_width_range": (4, 5),
        "pit_range": (3, 5),
    },
    "stumps": {
        "id": "stumps",
        "name": "L4-A · 专项木桩 (Stumps Only)",
        "short_name": "专项·木桩",
        "category": "专项地貌",
        "description": "起伏草地 + 连续随机高度木桩，专项检验抬腿跨越与抗绊倒能力。",
        "official_mode": False,
        "hardcore": True,
        "max_episode_steps": 2000,
        "roughness": 1.0,
        "obstacles": ["stump"],
        "grass_gap": (5, 10),
        "stump_range": (1, 3),
        "stair_steps_range": (3, 5),
        "stair_width_range": (4, 5),
        "pit_range": (3, 5),
    },
    "stairs": {
        "id": "stairs",
        "name": "L4-B · 专项楼梯 (Stairs Only)",
        "short_name": "专项·楼梯",
        "category": "专项地貌",
        "description": "起伏草地 + 连续随机上下楼梯，专项检验台阶攀爬与下梯防前倾能力。",
        "official_mode": False,
        "hardcore": True,
        "max_episode_steps": 2000,
        "roughness": 1.0,
        "obstacles": ["stairs"],
        "grass_gap": (5, 10),
        "stump_range": (1, 3),
        "stair_steps_range": (3, 5),
        "stair_width_range": (4, 5),
        "pit_range": (3, 5),
    },
    "pits": {
        "id": "pits",
        "name": "L4-C · 专项深坑 (Pits Only)",
        "short_name": "专项·深坑",
        "category": "专项地貌",
        "description": "起伏草地 + 连续深坑沟壑，专项检验跨步腾空与坑沿精准落脚能力。",
        "official_mode": False,
        "hardcore": True,
        "max_episode_steps": 2000,
        "roughness": 1.0,
        "obstacles": ["pit"],
        "grass_gap": (5, 10),
        "stump_range": (1, 3),
        "stair_steps_range": (3, 5),
        "stair_width_range": (4, 5),
        "pit_range": (3, 5),
    },
    "hills": {
        "id": "hills",
        "name": "L4-D · 剧烈山地 (Rough Hills)",
        "short_name": "专项·崎岖山地",
        "category": "专项地貌",
        "description": "1.8 倍剧烈起伏山地地形，无人工障碍，专项检验连续陡坡动态平衡。",
        "official_mode": False,
        "hardcore": False,
        "max_episode_steps": 2000,
        "roughness": 1.8,
        "obstacles": [],
        "grass_gap": (5, 10),
        "stump_range": (1, 3),
        "stair_steps_range": (3, 5),
        "stair_width_range": (4, 5),
        "pit_range": (3, 5),
    },
    "extreme": {
        "id": "extreme",
        "name": "L5 · 极限混合 (Extreme)",
        "short_name": "L5 极限混合",
        "category": "梯度难度",
        "description": "全地貌高密度混合 + 更高木桩 + 更宽深坑 + 更长楼梯 + 1.3 倍起伏，极限压力测试。",
        "official_mode": False,
        "hardcore": True,
        "max_episode_steps": 2000,
        "roughness": 1.3,
        "obstacles": ["stump", "stairs", "pit"],
        "grass_gap": (4, 8),
        "stump_range": (2, 4),
        "stair_steps_range": (4, 6),
        "stair_width_range": (4, 5),
        "pit_range": (3, 6),
    },
}


def resolve_terrain_config(
    difficulty: str = "hardcore", custom_config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Resolve preset or custom landform config into a complete normalized dict."""
    if difficulty != "custom" and difficulty in DIFFICULTY_PRESETS:
        return dict(DIFFICULTY_PRESETS[difficulty])

    custom = custom_config or {}
    obstacles: List[str] = []
    if custom.get("enable_stump", True):
        obstacles.append("stump")
    if custom.get("enable_stairs", True):
        obstacles.append("stairs")
    if custom.get("enable_pit", True):
        obstacles.append("pit")

    roughness = float(np.clip(custom.get("roughness", 1.0), 0.0, 2.5))
    density = str(custom.get("density", "standard"))
    if density == "sparse":
        grass_gap = (10, 16)
    elif density == "dense":
        grass_gap = (3, 7)
    else:
        grass_gap = (5, 10)

    intensity = str(custom.get("intensity", "standard"))
    if intensity == "mild":
        stump_range, stair_steps_range, pit_range = (1, 2), (2, 4), (2, 4)
    elif intensity == "hard":
        stump_range, stair_steps_range, pit_range = (2, 4), (4, 6), (3, 6)
    else:
        stump_range, stair_steps_range, pit_range = (1, 3), (3, 5), (3, 5)

    return {
        "id": "custom",
        "name": "自定义地貌组合 (Custom)",
        "short_name": "自定义地貌",
        "category": "自定义",
        "description": "按用户自定义勾选的地貌类型、起伏强度与障碍密度随机生成。",
        "official_mode": False,
        "hardcore": len(obstacles) > 0,
        "max_episode_steps": 2000,
        "roughness": roughness,
        "obstacles": obstacles,
        "grass_gap": grass_gap,
        "stump_range": stump_range,
        "stair_steps_range": stair_steps_range,
        "stair_width_range": (4, 5),
        "pit_range": pit_range,
    }


class CustomBipedalWalker(BipedalWalker):
    """BipedalWalker with configurable landforms, difficulty presets, and obstacle metadata."""

    def __init__(
        self,
        terrain_config: Dict[str, Any],
        render_mode: Optional[str] = None,
    ):
        self.terrain_config = dict(terrain_config)
        self.terrain_stats: Dict[str, Any] = {}
        super().__init__(
            render_mode=render_mode,
            hardcore=bool(self.terrain_config.get("hardcore", True)),
        )

    def _generate_terrain(self, hardcore: bool):
        GRASS, STUMP, STAIRS, PIT, _STATES_ = range(5)
        cfg = self.terrain_config
        official_mode = bool(cfg.get("official_mode", False))

        obs_map = {"stump": STUMP, "stairs": STAIRS, "pit": PIT}
        enabled_obs = [obs_map[k] for k in cfg.get("obstacles", []) if k in obs_map]
        roughness = float(cfg.get("roughness", 1.0))
        gap_low, gap_high = cfg.get("grass_gap", (TERRAIN_GRASS // 2, TERRAIN_GRASS))
        stump_low, stump_high = cfg.get("stump_range", (1, 3))
        stair_s_low, stair_s_high = cfg.get("stair_steps_range", (3, 5))
        stair_w_low, stair_w_high = cfg.get("stair_width_range", (4, 5))
        pit_low, pit_high = cfg.get("pit_range", (3, 5))

        state = GRASS
        velocity = 0.0
        y = TERRAIN_HEIGHT
        counter = TERRAIN_STARTPAD
        oneshot = False
        self.terrain = []
        self.terrain_x = []
        self.terrain_y = []

        stumps_count = 0
        stairs_up_count = 0
        stairs_down_count = 0
        pits_count = 0

        stair_steps, stair_width, stair_height = 0, 0, 0
        original_y = 0.0

        for i in range(TERRAIN_LENGTH):
            x = i * TERRAIN_STEP
            self.terrain_x.append(x)

            if state == GRASS and not oneshot:
                velocity = 0.8 * velocity + 0.01 * np.sign(TERRAIN_HEIGHT - y)
                if i > TERRAIN_STARTPAD:
                    velocity += self.np_random.uniform(-1, 1) * roughness / SCALE
                y += velocity

            elif state == PIT and oneshot:
                pits_count += 1
                counter = int(self.np_random.integers(pit_low, pit_high))
                poly = [
                    (x, y),
                    (x + TERRAIN_STEP, y),
                    (x + TERRAIN_STEP, y - 4 * TERRAIN_STEP),
                    (x, y - 4 * TERRAIN_STEP),
                ]
                self.fd_polygon.shape.vertices = poly
                t = self.world.CreateStaticBody(fixtures=self.fd_polygon)
                t.color1, t.color2 = (255, 255, 255), (153, 153, 153)
                self.terrain.append(t)

                self.fd_polygon.shape.vertices = [
                    (p[0] + TERRAIN_STEP * counter, p[1]) for p in poly
                ]
                t = self.world.CreateStaticBody(fixtures=self.fd_polygon)
                t.color1, t.color2 = (255, 255, 255), (153, 153, 153)
                self.terrain.append(t)
                counter += 2
                original_y = y

            elif state == PIT and not oneshot:
                y = original_y
                if counter > 1:
                    y -= 4 * TERRAIN_STEP

            elif state == STUMP and oneshot:
                stumps_count += 1
                counter = int(self.np_random.integers(stump_low, stump_high))
                poly = [
                    (x, y),
                    (x + counter * TERRAIN_STEP, y),
                    (x + counter * TERRAIN_STEP, y + counter * TERRAIN_STEP),
                    (x, y + counter * TERRAIN_STEP),
                ]
                self.fd_polygon.shape.vertices = poly
                t = self.world.CreateStaticBody(fixtures=self.fd_polygon)
                t.color1, t.color2 = (255, 255, 255), (153, 153, 153)
                self.terrain.append(t)

            elif state == STAIRS and oneshot:
                stair_height = +1 if self.np_random.random() > 0.5 else -1
                if stair_height > 0:
                    stairs_up_count += 1
                else:
                    stairs_down_count += 1
                stair_width = int(self.np_random.integers(stair_w_low, stair_w_high))
                stair_steps = int(self.np_random.integers(stair_s_low, stair_s_high))
                original_y = y
                for s in range(stair_steps):
                    poly = [
                        (
                            x + (s * stair_width) * TERRAIN_STEP,
                            y + (s * stair_height) * TERRAIN_STEP,
                        ),
                        (
                            x + ((1 + s) * stair_width) * TERRAIN_STEP,
                            y + (s * stair_height) * TERRAIN_STEP,
                        ),
                        (
                            x + ((1 + s) * stair_width) * TERRAIN_STEP,
                            y + (-1 + s * stair_height) * TERRAIN_STEP,
                        ),
                        (
                            x + (s * stair_width) * TERRAIN_STEP,
                            y + (-1 + s * stair_height) * TERRAIN_STEP,
                        ),
                    ]
                    self.fd_polygon.shape.vertices = poly
                    t = self.world.CreateStaticBody(fixtures=self.fd_polygon)
                    t.color1, t.color2 = (255, 255, 255), (153, 153, 153)
                    self.terrain.append(t)
                counter = stair_steps * stair_width

            elif state == STAIRS and not oneshot:
                s = stair_steps * stair_width - counter - stair_height
                n = s / stair_width
                y = original_y + (n * stair_height) * TERRAIN_STEP

            oneshot = False
            self.terrain_y.append(y)
            counter -= 1
            if counter == 0:
                if official_mode:
                    # Exact RNG call sequence of official Gymnasium BipedalWalker-v3
                    counter = int(self.np_random.integers(TERRAIN_GRASS // 2, TERRAIN_GRASS))
                    if state == GRASS and hardcore:
                        state = int(self.np_random.integers(1, _STATES_))
                        oneshot = True
                    else:
                        state = GRASS
                        oneshot = True
                else:
                    counter = int(self.np_random.integers(gap_low, gap_high))
                    if state == GRASS and len(enabled_obs) > 0:
                        pick_idx = int(self.np_random.integers(0, len(enabled_obs)))
                        state = enabled_obs[pick_idx]
                        oneshot = True
                    else:
                        state = GRASS
                        oneshot = True

        self.terrain_poly = []
        for i in range(TERRAIN_LENGTH - 1):
            poly = [
                (self.terrain_x[i], self.terrain_y[i]),
                (self.terrain_x[i + 1], self.terrain_y[i + 1]),
            ]
            self.fd_edge.shape.vertices = poly
            t = self.world.CreateStaticBody(fixtures=self.fd_edge)
            color = (76, 255 if i % 2 == 0 else 204, 76)
            t.color1 = color
            t.color2 = color
            self.terrain.append(t)
            color = (102, 153, 76)
            poly += [(poly[1][0], 0), (poly[0][0], 0)]
            self.terrain_poly.append((poly, color))
        self.terrain.reverse()

        landforms = ["起伏草地" if roughness > 0.05 else "平坦草地"]
        if roughness >= 1.5:
            landforms = ["剧烈崎岖山地"]
        if stumps_count > 0:
            landforms.append(f"木桩×{stumps_count}")
        if stairs_up_count > 0:
            landforms.append(f"上楼梯×{stairs_up_count}")
        if stairs_down_count > 0:
            landforms.append(f"下楼梯×{stairs_down_count}")
        if pits_count > 0:
            landforms.append(f"深坑×{pits_count}")

        self.terrain_stats = {
            "difficulty": cfg.get("id", "custom"),
            "difficulty_name": cfg.get("short_name", cfg.get("name", "Custom")),
            "roughness": round(roughness, 2),
            "stumps": stumps_count,
            "stairs_up": stairs_up_count,
            "stairs_down": stairs_down_count,
            "pits": pits_count,
            "total_obstacles": stumps_count + stairs_up_count + stairs_down_count + pits_count,
            "landforms": landforms,
        }


def make_custom_env(
    difficulty: str = "hardcore",
    custom_config: Optional[Dict[str, Any]] = None,
    render_mode: Optional[str] = None,
) -> gym.Env:
    """Create a TimeLimit-wrapped CustomBipedalWalker environment."""
    cfg = resolve_terrain_config(difficulty, custom_config)
    base_env = CustomBipedalWalker(terrain_config=cfg, render_mode=render_mode)
    return TimeLimit(base_env, max_episode_steps=int(cfg.get("max_episode_steps", 2000)))


FINISH_LINE_X = float((TERRAIN_LENGTH - TERRAIN_GRASS) * TERRAIN_STEP)


def get_episode_outcome(
    env: gym.Env,
    terminated: bool,
    truncated: bool,
) -> Dict[str, Any]:
    """Extract ground-truth physical outcome (reached finish line vs fell vs timed out)."""
    raw = env.unwrapped
    pos_x = float(raw.hull.position.x) if getattr(raw, "hull", None) is not None else 0.0
    game_over = bool(getattr(raw, "game_over", False))
    reached_goal = bool((not game_over) and (pos_x >= FINISH_LINE_X - 1e-3))
    fell = bool(game_over or pos_x < 0.0)
    timed_out = bool(truncated and (not reached_goal) and (not fell))
    progress_pct = round(float(np.clip(pos_x / FINISH_LINE_X * 100.0, 0.0, 100.0)), 1)
    return {
        "x": round(pos_x, 2),
        "finish_x": round(FINISH_LINE_X, 2),
        "progress_pct": progress_pct,
        "reached_goal": reached_goal,
        "fell": fell,
        "timed_out": timed_out,
    }
