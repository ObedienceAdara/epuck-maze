"""CSV / JSON telemetry and dataset writers for the e-puck maze controller.

Files written inside ``<project>/data/runs/<run_tag>/``:
    telemetry.csv      one row per 32 ms control tick (sensors, motors, pose)
    transitions.csv    one row per macro action / Q-learning transition
    episodes.csv       one row per episode
    q_table.csv/.npz   final Q-table (training mode)
    q_snapshots/*.npz  per-episode Q-table checkpoints (training mode)
    config_used.json, device_inventory.json, calibration.json, run_meta.json

``telemetry.csv`` batches its rows in memory and flushes periodically to keep
the 32 ms control loop fast.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path

from q_agent import odom_cell, wrap_heading


def _f(value, digits: int = 5) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(v):
        return ""
    return f"{v:.{digits}f}"


TELEMETRY_COLUMNS = [
    "episode", "episode_phase", "macro_step", "action_idx", "action_name",
    "tick", "episode_time_s", "sim_time_s",
    "mode", "des_v", "des_omega", "des_wheel_l", "des_wheel_r",
    "cmd_wheel_l", "cmd_wheel_r", "cmd_steps_l", "cmd_steps_r", "yaw_error",
    "enc_left_rad", "enc_right_rad", "enc_left_step", "enc_right_step",
    "enc_left_speed", "enc_right_speed", "enc_left_raw_speed", "enc_right_raw_speed",
    "meas_v", "meas_omega",
    "ps0", "ps1", "ps2", "ps3", "ps4", "ps5", "ps6", "ps7",
    "ls0", "ls1", "ls2", "ls3", "ls4", "ls5", "ls6", "ls7", "ls_mean",
    "accel_x", "accel_y", "accel_z", "accel_norm", "accel_impact",
    "gyro_raw_x", "gyro_raw_y", "gyro_raw_z", "gyro_x", "gyro_y", "gyro_z",
    "front_prox_raw", "front_prox_filt",
    "cam_updated", "cam_goal_visible", "cam_green_px", "cam_green_frac",
    "cam_brightness", "cam_mean_r", "cam_mean_g", "cam_mean_b",
    "odom_x", "odom_y", "odom_theta", "odom_cell_x", "odom_cell_y", "odom_heading",
    "gt_x", "gt_y", "gt_theta", "gt_cell_x", "gt_cell_y", "gt_heading",
    "odom_err_x", "odom_err_y", "odom_err_theta", "odom_err_xy_m",
]

TRANSITION_COLUMNS = [
    "episode", "episode_phase", "macro_step", "global_step", "action_idx",
    "action_name", "selected_greedy", "epsilon", "alpha",
    "state_cx", "state_cy", "state_h", "vision_band", "light_band", "side_context",
    "odom_start_x", "odom_start_y", "odom_start_theta",
    "gt_start_x", "gt_start_y", "gt_start_theta", "gt_start_cell_x", "gt_start_cell_y", "gt_start_heading",
    "next_state_cx", "next_state_cy", "next_state_h", "next_vision_band",
    "next_light_band", "next_side_context",
    "odom_end_x", "odom_end_y", "odom_end_theta",
    "gt_end_x", "gt_end_y", "gt_end_theta", "gt_end_cell_x", "gt_end_cell_y", "gt_end_heading",
    "primitive_status", "collision", "wall_hit", "impact_hit", "distance_m", "ticks",
    "start_time_s", "end_time_s", "duration_s", "peak_speed_mps", "peak_turn_rate_rad_s",
    "side_max_l", "side_max_r", "side_steer_ticks",
    "final_yaw_error_rad", "final_gt_yaw_error_rad",
    "manhattan_before", "manhattan_after",
    "reward_step", "reward_collision", "reward_progress", "reward_goal", "reward_total",
    "goal_reached", "gt_goal_reached", "episode_done",
    "q_f", "q_l", "q_r", "q_b", "q_before_action", "q_max_state",
    "td_target", "td_error", "q_after_action", "next_q_max",
    "replay_updates", "replay_td_abs_mean", "terminal_sweeps",
]

EPISODE_COLUMNS = [
    "episode", "episode_phase", "epsilon", "alpha", "success", "success_gt",
    "terminal_reason", "macro_steps", "ticks", "collisions", "wall_hits", "impact_hits",
    "total_reward", "sim_time_start_s", "sim_time_end_s", "duration_sim_s", "wall_clock_s",
    "replay_updates_total", "td_abs_mean", "td_abs_final",
    "q_start_f", "q_start_l", "q_start_r", "q_start_b", "q_start_best",
    "end_odom_x", "end_odom_y", "end_odom_theta",
    "end_gt_x", "end_gt_y", "end_gt_theta", "end_gt_cell_x", "end_gt_cell_y", "end_gt_heading",
    "odom_gt_final_xy_err_m", "odom_gt_final_theta_err_rad",
    "cells_visited", "goal_camera_frames", "goal_camera_first_step",
    "total_distance_m", "state_count", "replay_buffer_size",
]


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def gt_cell_heading(gt_x: float, gt_y: float, gt_theta: float, cfg: dict):
    cx, cy = odom_cell(gt_x, gt_y, cfg)
    return cx, cy, wrap_heading(gt_theta)


class Telemetry:
    def __init__(self, cfg: dict, append: bool = False):
        self.cfg = cfg
        meta = cfg["_meta"]
        self.runs_dir = Path(meta["runs_dir"])
        self.run_dir = self.runs_dir / str(cfg["run_tag"])
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir = self.run_dir / "q_snapshots"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self.telemetry_path = self.run_dir / "telemetry.csv"
        self.transitions_path = self.run_dir / "transitions.csv"
        self.episodes_path = self.run_dir / "episodes.csv"
        self._telemetry_buffer: list[str] = []
        self._flush_every = int(cfg["training"].get("flush_every", 50))
        self._telemetry_count_since_flush = 0
        self._closed = False

        mode = "a" if append else "w"
        need_header = not append
        if append and self.telemetry_path.is_file():
            need_header = False

        self._telemetry_file = open(self.telemetry_path, mode, encoding="utf-8", newline="")
        if need_header or not self.transitions_path.is_file():
            self._telemetry_file.write(",".join(TELEMETRY_COLUMNS) + "\n")
        self._transitions_file = open(self.transitions_path, mode, encoding="utf-8", newline="")
        if need_header or self.transitions_path.stat().st_size == 0:
            self._transitions_file.write(",".join(TRANSITION_COLUMNS) + "\n")
        self._episodes_file = open(self.episodes_path, mode, encoding="utf-8", newline="")
        if need_header or self.episodes_path.stat().st_size == 0:
            self._episodes_file.write(",".join(EPISODE_COLUMNS) + "\n")

    # ------------------------------------------------------------------
    def write_json(self, name: str, data) -> str:
        path = self.run_dir / name
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=False, default=str)
            handle.write("\n")
        return str(path)

    # ------------------------------------------------------------------
    def _write_telemetry_line(self, line: str) -> None:
        self._telemetry_buffer.append(line)
        self._telemetry_count_since_flush += 1
        if self._telemetry_count_since_flush >= self._flush_every:
            self.flush_telemetry()

    def flush_telemetry(self) -> None:
        if self._telemetry_buffer:
            self._telemetry_file.write("\n".join(self._telemetry_buffer) + "\n")
            self._telemetry_buffer = []
        self._telemetry_file.flush()
        self._telemetry_count_since_flush = 0

    # ------------------------------------------------------------------
    def log_tick(self, ctx: dict, tick: dict, cmd: dict, robot_cfg: dict) -> None:
        r = float(robot_cfg["wheel_radius"])
        b = float(robot_cfg["track_width"])
        meas_v = 0.5 * (tick["enc_left_speed"] + tick["enc_right_speed"]) * r
        meas_omega = (tick["enc_right_speed"] - tick["enc_left_speed"]) * r / b
        odom_cx, odom_cy = odom_cell(tick["odom_x"], tick["odom_y"], self.cfg)
        odom_h = wrap_heading(tick["odom_theta"])
        gt_cx, gt_cy, gt_h = gt_cell_heading(tick["gt_x"], tick["gt_y"], tick["gt_theta"], self.cfg)
        err_x = tick["odom_x"] - tick["gt_x"]
        err_y = tick["odom_y"] - tick["gt_y"]
        err_theta = wrap_angle(tick["odom_theta"] - tick["gt_theta"])
        err_xy = math.hypot(err_x, err_y)
        episode = ctx["episode"]
        phase = ctx["episode_phase"]
        macro_step = ctx["macro_step"]
        action_idx = ctx["action_idx"]
        action_name = ("F", "L", "R", "B", "I")[action_idx] if 0 <= action_idx <= 4 else "I"
        ps = tick["ps_raw"]
        ls = tick["ls_raw"]
        acc = tick["accel"]
        graw = tick["gyro_raw"]
        grad = tick["gyro_rad"]
        ls_mean = sum(float(v) for v in ls) / len(ls)
        fields = [
            str(episode), str(phase), str(macro_step), str(action_idx), action_name,
            str(tick["tick_count"]), _f(ctx["episode_time_s"], 4), _f(tick["sim_time_s"], 4),
            str(cmd["mode"]), _f(cmd["des_v"], 5), _f(cmd["des_omega"], 5),
            _f(cmd["des_wheel_l"], 4), _f(cmd["des_wheel_r"], 4),
            _f(cmd["cmd_wheel_l"], 4), _f(cmd["cmd_wheel_r"], 4),
            str(int(cmd["cmd_steps_l"])), str(int(cmd["cmd_steps_r"])), _f(cmd["yaw_error"], 5),
            _f(tick["enc_left_rad"], 5), _f(tick["enc_right_rad"], 5),
            _f(tick["enc_left_step"], 3), _f(tick["enc_right_step"], 3),
            _f(tick["enc_left_speed"], 4), _f(tick["enc_right_speed"], 4),
            _f(tick["enc_left_raw_speed"], 4), _f(tick["enc_right_raw_speed"], 4),
            _f(meas_v, 5), _f(meas_omega, 5),
        ]
        fields.extend(_f(v, 2) for v in ps)
        fields.extend(_f(v, 1) for v in ls)
        fields.append(_f(ls_mean, 2))
        fields.extend([
            _f(acc[0], 4), _f(acc[1], 4), _f(acc[2], 4),
            _f(tick["accel_norm"], 4), _f(tick["accel_impact"], 4),
            _f(graw[0], 2), _f(graw[1], 2), _f(graw[2], 2),
            _f(grad[0], 5), _f(grad[1], 5), _f(tick["gyro_z"], 6),
            _f(tick["front_prox_raw"], 2), _f(tick["front_prox_filt"], 2),
            str(int(tick["cam_updated"])), str(int(tick["cam_goal_visible"])),
            str(int(tick["cam_green_px"])), _f(tick["cam_green_frac"], 5),
            _f(tick["cam_brightness"], 2), _f(tick["cam_mean_r"], 2),
            _f(tick["cam_mean_g"], 2), _f(tick["cam_mean_b"], 2),
            _f(tick["odom_x"], 5), _f(tick["odom_y"], 5), _f(tick["odom_theta"], 5),
            str(odom_cx), str(odom_cy), str(odom_h),
            _f(tick["gt_x"], 5), _f(tick["gt_y"], 5), _f(tick["gt_theta"], 5),
            str(gt_cx), str(gt_cy), str(gt_h),
            _f(err_x, 5), _f(err_y, 5), _f(err_theta, 5), _f(err_xy, 5),
        ])
        if len(fields) != len(TELEMETRY_COLUMNS):
            raise RuntimeError(
                f"telemetry row has {len(fields)} fields, expected {len(TELEMETRY_COLUMNS)}"
            )
        self._write_telemetry_line(",".join(fields))

    # ------------------------------------------------------------------
    def _stringify(self, row: dict, columns: list[str]) -> str:
        fields = []
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, float):
                fields.append(_f(value, 6))
            elif isinstance(value, bool):
                fields.append("1" if value else "0")
            else:
                fields.append(str(value))
        return ",".join(fields)

    def log_transition(self, row: dict) -> None:
        self._transitions_file.write(self._stringify(row, TRANSITION_COLUMNS) + "\n")
        self._transitions_file.flush()

    def log_episode(self, row: dict) -> None:
        self._episodes_file.write(self._stringify(row, EPISODE_COLUMNS) + "\n")
        self._episodes_file.flush()

    # ------------------------------------------------------------------
    def log_meta(self, update: dict) -> None:
        path = self.run_dir / "run_meta.json"
        current = {}
        if path.is_file():
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    current = json.load(handle)
            except Exception:
                current = {}
        current.update(update)
        self.write_json("run_meta.json", current)

    def mark_done(self, data: dict) -> None:
        self.flush_telemetry()
        self.write_json("done.json", data)

    def close(self) -> None:
        if self._closed:
            return
        self.flush_telemetry()
        self._telemetry_file.close()
        self._transitions_file.close()
        self._episodes_file.close()
        self._closed = True
