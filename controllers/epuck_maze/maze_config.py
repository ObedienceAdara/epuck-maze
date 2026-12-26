"""Configuration loading for the e-puck maze Q-learning controller."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

DEFAULT_CONFIG = {
    "seed": 42,
    "mode": "eval",
    "run_tag": "eval_demo",
    "policy_run_tag": "train_qlearning",
    "policy_path": "data/policies/epuck_maze_6x6_qlearning_best.npz",
    "output": {"runs_dir": "data/runs"},
    "maze": {
        "cells": 6,
        "cell_pitch": 0.34,
        "start_xy": [-0.85, -0.85],
        "start_heading_deg": 0.0,
        "goal_cell": [5, 5],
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
        "epsilon_decay_episodes": 35,
        "reward_step": -0.05,
        "reward_collision": -1.5,
        "reward_goal": 60.0,
        "reward_progress": 0.10,
        "max_macro_steps_train": 75,
        "max_macro_steps_eval": 160,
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
        "episodes": 55,
        "eval_episodes": 3,
        "checkpoint_every": 1,
        "flush_every": 50,
    },
    "eval": {"episodes": 1, "max_macro_steps": 160},
}

ACTIONS = ("forward", "left", "right", "back")
ACTION_SHORT = ("F", "L", "R", "B")


def _deep_merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(controller_dir: Path) -> dict:
    """Load default config, then config.json, then optional environment overrides.

    Environment variables:
      EPUCK_MAZE_CONFIG           path to an alternative JSON config
      EPUCK_MAZE_MODE             train | eval
      EPUCK_MAZE_RUN_TAG          output folder name under runs_dir
      EPUCK_MAZE_POLICY_RUN_TAG   run folder to load q_table.npz from (eval mode fallback)
      EPUCK_MAZE_POLICY_PATH      saved Q-table .npz to load (eval mode; overrides policy_path)
      EPUCK_MAZE_RUNS_DIR         override output.runs_dir
      EPUCK_MAZE_TRAIN_EPISODES   override training.episodes
      EPUCK_MAZE_EVAL_EPISODES    override training.eval_episodes and eval.episodes
      EPUCK_MAZE_MAX_TRAIN_STEPS  override qlearning.max_macro_steps_train
      EPUCK_MAZE_MAX_EVAL_STEPS   override qlearning.max_macro_steps_eval and eval.max_macro_steps
    """
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    config_path = os.environ.get("EPUCK_MAZE_CONFIG")
    if config_path:
        path = Path(config_path)
    else:
        path = controller_dir / "config.json"
    if path.is_file():
        with open(path, "r", encoding="utf-8") as handle:
            _deep_merge(cfg, json.load(handle))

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
    runs_dir = Path(cfg["output"]["runs_dir"])
    if not runs_dir.is_absolute():
        runs_dir = (project_root / runs_dir).resolve()
    policy_path = cfg.get("policy_path")
    if policy_path:
        policy_path = Path(str(policy_path))
        if not policy_path.is_absolute():
            policy_path = (project_root / policy_path).resolve()
        policy_path = str(policy_path)
    cfg["_meta"] = {
        "controller_dir": str(controller_dir),
        "project_root": str(project_root),
        "runs_dir": str(runs_dir),
        "policy_path": policy_path,
        "config_path": str(path),
    }
    return cfg
