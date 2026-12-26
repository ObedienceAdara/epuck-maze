"""Configuration loading for the e-puck maze Q-learning controller.

The controller is training-first by default and world-aware: the active Webots
world (or ``world`` in config / ``EPUCK_MAZE_WORLD``) is parsed for its grid
size, start pose, goal cell, walls and pillars, so the same controller works on
every maze world in ``worlds/``. Explicit fixed geometry keys are still accepted
for old configs, but the resolved ``cfg["maze"]`` always comes from the world.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from pathlib import Path

from world_geometry import (
    DEFAULT_PITCH,
    DEFAULT_WORLD_REL,
    load_world_geometry,
    load_world_manifest,
)

DEFAULT_CONFIG = {
    "seed": 42,
    "mode": "train",
    "world": DEFAULT_WORLD_REL,
    "run_tag": "auto",
    "policy_run_tag": None,
    "policy_path": None,
    "output": {"runs_dir": "data/runs"},
    "maze": {
        "cell_pitch": DEFAULT_PITCH,
        "start_heading_deg": 0.0,
    },
    "robot": {
        "wheel_radius": 0.0201,
        "track_width": 0.052,
        "max_wheel_rad_s": 6.28,
        "max_wheel_accel_rad_s2": 40.0,
        "wheel_steps_per_rev": 1000,
        "motor_command_scale_left": 1.015,
        "motor_command_scale_right": 0.985,
        "camera_period_steps": 8,
        "encoder_velocity_alpha": 0.45,
        "gyro_bias_samples": 25,
        "teleport_settle_steps": 8,
    },
    "sensors": {
        "ps_wall_slow_raw": 95.0,
        "ps_wall_stop_raw": 160.0,
        "ps_side_context_raw": 82.0,
        "front_ema_alpha": 0.65,
        "light_band_thresholds": [0.80, 0.93],
        "vision_dark_brightness": 45.0,
        "cam_green_min_px": 25,
        "cam_green_min_frac": 0.012,
        "accel_impact_threshold": 0.20,
    },
    "drive": {
        "cruise_speed": 0.110,
        "creep_speed": 0.025,
        "forward_decel_accel": 0.5,
        "yaw_kp": 3.0,
        "yaw_ki": 7.0,
        "yaw_kd": 0.20,
        "yaw_integral_limit": 0.10,
        "max_yaw_correction": 0.7,
        "forward_tolerance_m": 0.0004,
        "backoff_speed": 0.065,
        "backoff_tolerance_m": 0.010,
        "turn_max_rate": 1.9,
        "turn_kp": 5.5,
        "turn_tolerance_rad": 0.004,
        "turn_settle_rate": 0.10,
        "settle_steps": 8,
        "forward_timeout_s": 14.0,
        "turn_timeout_s": 7.0,
        "backoff_timeout_s": 10.0,
        "stop_speed_epsilon": 0.012,
        "side_steer_gain": 0.004,
        "side_steer_deadband_raw": 72.0,
        "side_ema_alpha": 0.3,
    },
    "qlearning": {
        "alpha_start": 0.35,
        "alpha_end": 0.12,
        "gamma": 0.98,
        "epsilon_start": 0.95,
        "epsilon_end": 0.20,
        "epsilon_decay_episodes": "auto",
        "reward_step": -0.05,
        "reward_collision": -1.5,
        "reward_goal": 60.0,
        "reward_progress": 0.10,
        "max_macro_steps_train": "auto",
        "max_macro_steps_eval": "auto",
        "q_init": 0.0,
        "ambient_bands": 3,
        "vision_bands": 3,
        "replay_capacity": 4000,
        "replay_batch_size": 4,
        "replay_updates_per_step": 24,
        "terminal_replay_passes": 2,
        "context_min_visits": 5,
    },
    "training": {
        "episodes": "auto",
        "eval_episodes": 3,
        "checkpoint_every": 1,
        "flush_every": 50,
    },
    "eval": {"episodes": 1, "max_macro_steps": "auto"},
}

ACTIONS = ("forward", "left", "right", "back")
ACTION_SHORT = ("F", "L", "R", "B")

# Training-first automatic scaling. For the baseline 36-cell 6 x 6 world these
# reproduce the original verified settings exactly: 55 episodes, epsilon decay
# over 35 episodes, 75 train steps and 160 eval steps.
BASE_ACCESSIBLE_CELLS = 36.0
BASE_TRAIN_EPISODES = 55
BASE_EPSILON_DECAY = 35.0
BASE_TRAIN_STEPS = 75
BASE_EVAL_STEPS = 160


def _deep_merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _is_auto(value) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in ("", "auto"))


def _as_int(value, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Config value {name!r} must be an integer or 'auto', got {value!r}") from exc


def _resolve_auto_training(cfg: dict, geom: dict) -> dict:
    """Resolve 'auto' schedules from the maze size and shortest route."""
    accessible = max(1, int(geom["accessible_cells"]))
    shortest = max(1, int(geom["shortest_plan"]["macro_steps"]))

    raw_episodes = cfg["training"].get("episodes", "auto")
    episodes = (
        max(BASE_TRAIN_EPISODES, int(round(BASE_TRAIN_EPISODES * accessible / BASE_ACCESSIBLE_CELLS)))
        if _is_auto(raw_episodes)
        else _as_int(raw_episodes, "training.episodes")
    )
    if episodes < 1:
        raise ValueError("training.episodes must be >= 1")
    cfg["training"]["episodes"] = episodes

    raw_decay = cfg["qlearning"].get("epsilon_decay_episodes", "auto")
    if _is_auto(raw_decay):
        decay = max(1, int(round(episodes * BASE_EPSILON_DECAY / BASE_TRAIN_EPISODES)))
    else:
        decay = _as_int(raw_decay, "qlearning.epsilon_decay_episodes")
    if decay < 1:
        raise ValueError("qlearning.epsilon_decay_episodes must be >= 1")
    cfg["qlearning"]["epsilon_decay_episodes"] = decay

    raw_train_steps = cfg["qlearning"].get("max_macro_steps_train", "auto")
    train_steps = (
        max(BASE_TRAIN_STEPS, int(math.ceil(shortest * 2.0)))
        if _is_auto(raw_train_steps)
        else _as_int(raw_train_steps, "qlearning.max_macro_steps_train")
    )
    if train_steps < 1:
        raise ValueError("qlearning.max_macro_steps_train must be >= 1")
    cfg["qlearning"]["max_macro_steps_train"] = train_steps

    raw_q_eval = cfg["qlearning"].get("max_macro_steps_eval", "auto")
    raw_e_eval = cfg["eval"].get("max_macro_steps", "auto")
    if not _is_auto(raw_e_eval):
        eval_steps = _as_int(raw_e_eval, "eval.max_macro_steps")
    elif not _is_auto(raw_q_eval):
        eval_steps = _as_int(raw_q_eval, "qlearning.max_macro_steps_eval")
    else:
        eval_steps = max(BASE_EVAL_STEPS, int(math.ceil(shortest * 2.0)))
    if eval_steps < 1:
        raise ValueError("eval max macro steps must be >= 1")
    cfg["qlearning"]["max_macro_steps_eval"] = eval_steps
    cfg["eval"]["max_macro_steps"] = eval_steps

    post_eval = cfg["training"].get("eval_episodes", 3)
    cfg["training"]["eval_episodes"] = _as_int(post_eval, "training.eval_episodes")
    cfg["eval"]["episodes"] = _as_int(cfg["eval"].get("episodes", 1), "eval.episodes")
    return cfg


def _resolve_config_path(controller_dir: Path, config_path: str | None) -> Path:
    if not config_path:
        return controller_dir / "config.json"
    candidate = Path(config_path)
    if candidate.is_absolute():
        return candidate
    project_root = controller_dir.parents[1]
    for base in (controller_dir, project_root, Path.cwd()):
        resolved = base / candidate
        if resolved.is_file():
            return resolved.resolve()
    return (project_root / candidate).resolve()


def load_config(controller_dir: Path, active_world_path: str | Path | None = None) -> dict:
    """Load defaults, config.json, world geometry and environment overrides.

    World precedence:
      1. ``EPUCK_MAZE_WORLD`` environment variable (explicit override)
      2. the world currently loaded in Webots (``active_world_path``)
      3. ``world`` in config.json (unless ``"auto"``)
      4. ``worlds/epuck_maze.wbt``

    Environment variables:
      EPUCK_MAZE_CONFIG              path to an alternative JSON config
      EPUCK_MAZE_WORLD               world path, file name, stem or manifest id
      EPUCK_MAZE_MODE                train | eval
      EPUCK_MAZE_RUN_TAG             output folder name under runs_dir (default auto)
      EPUCK_MAZE_POLICY_RUN_TAG      run folder to load q_table.npz from (eval fallback)
      EPUCK_MAZE_POLICY_PATH         saved Q-table .npz to load in eval mode
      EPUCK_MAZE_RUNS_DIR            override output.runs_dir
      EPUCK_MAZE_TRAIN_EPISODES      override training.episodes
      EPUCK_MAZE_EVAL_EPISODES       override training.eval_episodes and eval.episodes
      EPUCK_MAZE_MAX_TRAIN_STEPS     override qlearning.max_macro_steps_train
      EPUCK_MAZE_MAX_EVAL_STEPS      override qlearning.max_macro_steps_eval and eval.max_macro_steps
    """
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    config_path = _resolve_config_path(controller_dir, os.environ.get("EPUCK_MAZE_CONFIG"))
    if config_path.is_file():
        with open(config_path, "r", encoding="utf-8") as handle:
            _deep_merge(cfg, json.load(handle))
    # Old configs had fixed 6 x 6 geometry keys. Geometry now always comes from
    # the resolved world file, so drop stale keys before applying env overrides.
    for stale in ("cells", "cells_x", "cells_y", "start_xy", "goal_cell"):
        cfg.get("maze", {}).pop(stale, None)

    env = os.environ
    if env.get("EPUCK_MAZE_MODE"):
        cfg["mode"] = env["EPUCK_MAZE_MODE"].strip().lower()
    if env.get("EPUCK_MAZE_RUN_TAG"):
        cfg["run_tag"] = env["EPUCK_MAZE_RUN_TAG"].strip()
    if env.get("EPUCK_MAZE_POLICY_RUN_TAG"):
        cfg["policy_run_tag"] = env["EPUCK_MAZE_POLICY_RUN_TAG"].strip()
    if env.get("EPUCK_MAZE_POLICY_PATH"):
        cfg["policy_path"] = env["EPUCK_MAZE_POLICY_PATH"].strip()
    if env.get("EPUCK_MAZE_RUNS_DIR"):
        cfg["output"]["runs_dir"] = env["EPUCK_MAZE_RUNS_DIR"].strip()
    if env.get("EPUCK_MAZE_WORLD"):
        cfg["world"] = env["EPUCK_MAZE_WORLD"].strip()
    if env.get("EPUCK_MAZE_TRAIN_EPISODES"):
        cfg["training"]["episodes"] = int(env["EPUCK_MAZE_TRAIN_EPISODES"])
    if env.get("EPUCK_MAZE_EVAL_EPISODES"):
        count = int(env["EPUCK_MAZE_EVAL_EPISODES"])
        cfg["training"]["eval_episodes"] = count
        cfg["eval"]["episodes"] = count
    if env.get("EPUCK_MAZE_MAX_TRAIN_STEPS"):
        cfg["qlearning"]["max_macro_steps_train"] = int(env["EPUCK_MAZE_MAX_TRAIN_STEPS"])
    if env.get("EPUCK_MAZE_MAX_EVAL_STEPS"):
        steps = int(env["EPUCK_MAZE_MAX_EVAL_STEPS"])
        cfg["qlearning"]["max_macro_steps_eval"] = steps
        cfg["eval"]["max_macro_steps"] = steps

    if cfg["mode"] not in ("train", "eval"):
        raise ValueError(f"Unsupported mode: {cfg['mode']!r}")

    project_root = controller_dir.parents[1]
    manifest = load_world_manifest(project_root)
    env_world = env.get("EPUCK_MAZE_WORLD")
    active_world = str(active_world_path).strip() if active_world_path else ""
    config_world = cfg.get("world")
    if env_world:
        world_ref = env_world.strip()
    elif active_world:
        world_ref = active_world
    elif config_world and not _is_auto(config_world):
        world_ref = str(config_world).strip()
    else:
        world_ref = DEFAULT_WORLD_REL

    pitch = float(cfg["maze"].get("cell_pitch", DEFAULT_PITCH))
    if pitch <= 0:
        raise ValueError("maze.cell_pitch must be positive")
    geom = load_world_geometry(world_ref, project_root, manifest=manifest, cell_pitch=pitch)
    heading_deg = float(cfg["maze"].get("start_heading_deg", 0.0))
    shortest = geom["shortest_plan"]
    cfg["maze"] = {
        "world": geom["world_rel"],
        "world_id": geom["id"],
        "family": geom["family"],
        "cells": int(geom["cells_x"]),
        "cells_x": int(geom["cells_x"]),
        "cells_y": int(geom["cells_y"]),
        "cell_pitch": float(geom["cell_pitch"]),
        "grid_origin_xy": [float(v) for v in geom["grid_origin_xy"]],
        "start_xy": [float(v) for v in geom["start_xy"]],
        "start_cell": [int(v) for v in geom["start_cell"]],
        "start_heading_deg": heading_deg,
        "goal_cell": [int(v) for v in geom["goal_cell"]],
        "goal_xy": [float(v) for v in geom["goal_xy"]],
        "blocked_cells": [list(c) for c in geom["blocked_cells"]],
        "floor_size_m": [float(v) for v in geom["floor_size_m"]],
        "accessible_cells": int(geom["accessible_cells"]),
        "shortest_macro_steps": int(shortest["macro_steps"]),
        "shortest_forward_moves": int(shortest["forward_moves"]),
        "shortest_turn_actions": int(shortest["turn_steps"]),
    }
    cfg["world"] = geom["world_rel"]

    cfg = _resolve_auto_training(cfg, geom)

    runs_dir = Path(cfg["output"]["runs_dir"])
    if not runs_dir.is_absolute():
        runs_dir = (project_root / runs_dir).resolve()

    raw_tag = cfg.get("run_tag")
    if _is_auto(raw_tag):
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        base_tag = f"{cfg['mode']}_{geom['id']}_{stamp}"
        tag = base_tag
        suffix = 2
        while (runs_dir / tag).exists():
            tag = f"{base_tag}_{suffix}"
            suffix += 1
        cfg["run_tag"] = tag
        run_tag_auto = True
    else:
        cfg["run_tag"] = str(raw_tag).strip()
        run_tag_auto = False
    if not cfg["run_tag"] or any(sep in cfg["run_tag"] for sep in ("/", "\\")):
        raise ValueError(f"Invalid run_tag: {cfg['run_tag']!r}")

    policy_path = cfg.get("policy_path")
    if policy_path:
        policy_path = Path(str(policy_path))
        if not policy_path.is_absolute():
            policy_path = (project_root / policy_path).resolve()
        policy_path = str(policy_path)
    else:
        policy_path = None
    cfg["policy_path"] = policy_path
    policy_run_tag = cfg.get("policy_run_tag")
    if policy_run_tag is not None:
        policy_run_tag = str(policy_run_tag).strip() or None
    cfg["policy_run_tag"] = policy_run_tag

    cfg["_meta"] = {
        "controller_dir": str(controller_dir),
        "project_root": str(project_root),
        "runs_dir": str(runs_dir),
        "run_dir": str(runs_dir / cfg["run_tag"]),
        "policy_path": policy_path,
        "config_path": str(config_path),
        "active_webots_world": active_world or None,
        "requested_world": world_ref,
        "world_path": geom["world_path"],
        "world_rel": geom["world_rel"],
        "world_id": geom["id"],
        "world_sha256": geom["world_sha256"],
        "geometry_source": "wbt+manifest" if geom["manifest_matched"] else "wbt",
        "run_tag_auto": run_tag_auto,
        "max_macro_steps_train": cfg["qlearning"]["max_macro_steps_train"],
        "max_macro_steps_eval": cfg["qlearning"]["max_macro_steps_eval"],
        "epsilon_decay_episodes": cfg["qlearning"]["epsilon_decay_episodes"],
        "training_episodes": cfg["training"]["episodes"],
    }
    return cfg
