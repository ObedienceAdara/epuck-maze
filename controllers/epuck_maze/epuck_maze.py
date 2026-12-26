"""Tabular Q-learning maze controller for the Webots e-puck.

The robot learns with macro actions (forward one cell, turn left, turn right,
U-turn) executed by encoder/gyro/IR closed-loop primitives. The Q-table state
is derived only from onboard sensors and wheel/gyro odometry:

    (cell_x, cell_y, heading, vision_band, light_band, side_context)

Sensor usage summary:
    ps0..ps7  front pair stops/aborts at walls, side pairs keep the robot
              centred and provide side_context, rear pair guards back-off
    ls0..ls7  ambient light reference and light_band state feature
    accel.    3-axis acceleration, impact detection in the forward primitive
    gyro      yaw rate for heading control, odometry and turn control
    camera    green goal-pad detection (vision_band) + logged RGB statistics
    encoders  distance travelled, wheel speed, differential-drive odometry
    motors    velocity-controlled stepper motors with saturation, slew-rate
              limit, gain mismatch and 1000 steps/rev quantisation

The Supervisor is used only to teleport the robot to the start pose between
episodes and to log/evaluate the hidden ground-truth pose. It is never used
as control input.

Run configuration comes from config.json (see maze_config.py) and can be
overridden with environment variables (EPUCK_MAZE_MODE, EPUCK_MAZE_RUN_TAG,
EPUCK_MAZE_POLICY_RUN_TAG, EPUCK_MAZE_TRAIN_EPISODES, ...).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from maze_config import ACTIONS, load_config
from navigation import MacroController
from q_agent import QLearningAgent, build_state, odom_cell, wrap_heading
from robot_io import RobotHardware, SimulationEnded, wrap_angle
from telemetry import Telemetry, gt_cell_heading


class MazeRunner:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.controller_dir = Path(__file__).resolve().parent
        self.log_lines: list[str] = []

        # RobotHardware creates the one allowed Robot/Supervisor instance.
        # The active Webots world is only known after that, so resolve the
        # world-aware configuration again before creating any run artifacts.
        self.hw = RobotHardware(cfg)
        active_world = None
        try:
            active_world = self.hw.robot.getWorldPath()
        except Exception:
            active_world = None
        if active_world:
            cfg = load_config(self.controller_dir, active_world_path=active_world)
        self.cfg = cfg
        self.tele = Telemetry(cfg)
        self.run_dir = self.tele.run_dir
        self.tele.write_json("config_used.json", cfg)
        self.tele.write_json("device_inventory.json", self.hw.inventory)

        cal = self.hw.calibrate_gyro(int(cfg["robot"]["gyro_bias_samples"]))
        self.light_ref = float(cal["light_reference_mean"])
        cal["light_band_thresholds"] = cfg["sensors"]["light_band_thresholds"]
        cal["ps_wall_slow_raw"] = cfg["sensors"]["ps_wall_slow_raw"]
        cal["ps_wall_stop_raw"] = cfg["sensors"]["ps_wall_stop_raw"]
        cal["ps_side_context_raw"] = cfg["sensors"]["ps_side_context_raw"]
        cal["vision_dark_brightness"] = cfg["sensors"]["vision_dark_brightness"]
        cal["accel_impact_threshold"] = cfg["sensors"]["accel_impact_threshold"]
        cal["context_min_visits"] = cfg["qlearning"]["context_min_visits"]
        cal["start_camera_features"] = dict(self.hw.cam_features)
        cal["start_light_vector"] = [float(v) for v in self.hw.last_tick["ls_raw"]]
        cal["start_ps_vector"] = [float(v) for v in self.hw.last_tick["ps_raw"]]
        cal["start_accel"] = [float(v) for v in self.hw.last_tick["accel"]]
        self.calibration = cal
        self.tele.write_json("calibration.json", cal)

        self.rng = np.random.default_rng(int(cfg["seed"]) + _run_seed_offset(cfg))
        self.agent = QLearningAgent(cfg, self.rng)
        self.mode = cfg["mode"]
        self.policy_source = None
        if self.mode == "eval":
            # Prefer the saved standalone policy checkpoint; fall back to the
            # legacy per-run q_table.npz when no saved policy is present.
            policy_path = None
            run_policy = None
            if cfg.get("policy_run_tag"):
                run_policy = (
                    Path(cfg["_meta"]["runs_dir"]) / str(cfg["policy_run_tag"]) / "q_table.npz"
                )
                policy_path = run_policy
            saved_policy = cfg["_meta"].get("policy_path")
            if saved_policy:
                candidate = Path(saved_policy)
                if candidate.is_file():
                    policy_path = candidate
            if policy_path is None or not policy_path.is_file():
                fallback_note = f" (fallback {run_policy})" if run_policy else ""
                raise FileNotFoundError(
                    f"Eval mode needs a trained Q-table at "
                    f"{saved_policy or policy_path or '<policy_path not set>'}{fallback_note}. "
                    "Run training first or set policy_path / policy_run_tag / "
                    "EPUCK_MAZE_POLICY_PATH."
                )
            info = self.agent.load(str(policy_path))
            self.policy_source = str(policy_path)
            self.log(f"loaded Q-table {policy_path} ({info['n_states']} states)")

        self.nav = MacroController(self.hw, cfg)
        self.global_step = 0
        self.wall_start = time.time()
        self.run_started_sim = float(self.hw.last_tick["sim_time_s"])
        self.episodes_done = 0
        self.episode_rows: list[dict] = []

        self.tele.log_meta({
            "mode": self.mode,
            "run_tag": cfg["run_tag"],
            "world": cfg.get("world"),
            "world_id": cfg["maze"].get("world_id"),
            "grid": [int(cfg["maze"]["cells_x"]), int(cfg["maze"]["cells_y"])],
            "accessible_cells": int(cfg["maze"]["accessible_cells"]),
            "world_sha256": cfg["_meta"].get("world_sha256"),
            "active_webots_world": cfg["_meta"].get("active_webots_world"),
            "policy_run_tag": cfg.get("policy_run_tag"),
            "policy_source": self.policy_source,
            "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "config_path": cfg["_meta"]["config_path"],
            "run_dir": str(self.run_dir),
            "seed": int(cfg["seed"]),
            "q_states_loaded": len(self.agent.q),
        })

    # ------------------------------------------------------------------
    def log(self, message: str) -> None:
        stamp = time.strftime("%H:%M:%S", time.gmtime())
        line = f"[{stamp}] {message}"
        self.log_lines.append(line)
        try:
            with open(self.run_dir / "controller.log", "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except Exception:
            pass

    # ------------------------------------------------------------------
    def run_episode(self, episode_id: int, phase: str, max_macro_steps: int,
                    epsilon: float, alpha: float, learn: bool) -> dict:
        cfg = self.cfg
        hw = self.hw
        agent = self.agent
        maze = cfg["maze"]
        pitch = float(maze["cell_pitch"])
        start_x = float(maze["start_xy"][0])
        start_y = float(maze["start_xy"][1])
        start_theta = math.radians(float(maze["start_heading_deg"]))
        goal_cell = (int(maze["goal_cell"][0]), int(maze["goal_cell"][1]))
        qcfg = cfg["qlearning"]
        r_step = float(qcfg["reward_step"])
        r_collision = float(qcfg["reward_collision"])
        r_progress = float(qcfg["reward_progress"])
        r_goal = float(qcfg["reward_goal"])

        hw.teleport_robot(start_x, start_y, start_theta)
        hw.start_odometry_tracking(start_x, start_y, start_theta)
        ep_sim_start = float(hw.last_tick["sim_time_s"])
        wall_start = time.time()

        state = build_state(hw.last_tick, cfg, self.light_ref)
        q_start = agent.q_values(state)
        start_gt = (hw.last_tick["gt_x"], hw.last_tick["gt_y"], hw.last_tick["gt_theta"])
        start_gt_cx, start_gt_cy, start_gt_h = gt_cell_heading(*start_gt, cfg)

        visited_cells = {state[:2]}
        counts = {
            "ticks": 0,
            "collisions": 0,
            "wall_hits": 0,
            "impact_hits": 0,
            "reward": 0.0,
            "replay_updates": 0,
            "td_abs_sum": 0.0,
            "td_abs_last": float("nan"),
            "td_count": 0,
            "goal_camera_frames": 0,
            "goal_camera_first_step": -1,
            "total_distance_m": 0.0,
        }
        success = False
        success_gt = False
        terminal_reason = "max_steps"
        macro_done = 0
        episode_start_cells: list[tuple] = []

        for macro_step in range(max_macro_steps):
            if learn:
                action, greedy = agent.select_action(state, epsilon)
            else:
                # Evaluation: greedy action from the frozen Q-table; visit
                # counters used by the robust-greedy fallback are not modified.
                action, greedy = agent.greedy_action(state), True
            q_vals = agent.q_values(state)
            start_tick = hw.last_tick
            start_odom = (start_tick["odom_x"], start_tick["odom_y"], start_tick["odom_theta"])
            start_gt_cell = gt_cell_heading(start_tick["gt_x"], start_tick["gt_y"], start_tick["gt_theta"], cfg)

            ctx = {
                "episode": episode_id,
                "episode_phase": phase,
                "macro_step": macro_step,
                "action_idx": action,
                "episode_time_s": 0.0,
            }
            step_holder = {"step": macro_step}
            # Peak left/right side-IR proximity during this macro step; feeds
            # the near-wall side_context bits and is logged in transitions.csv.
            side_max = {"l": 0.0, "r": 0.0}

            def on_tick(tick: dict, cmd: dict, context: dict) -> None:
                counts["ticks"] += 1
                ps_raw = tick["ps_raw"]
                side_max["l"] = max(side_max["l"], float(ps_raw[5]), float(ps_raw[6]))
                side_max["r"] = max(side_max["r"], float(ps_raw[1]), float(ps_raw[2]))
                local = dict(context)
                local["episode_time_s"] = tick["sim_time_s"] - ep_sim_start
                self.tele.log_tick(local, tick, cmd, cfg["robot"])
                if int(tick["cam_goal_visible"]):
                    counts["goal_camera_frames"] += 1
                    if counts["goal_camera_first_step"] < 0:
                        counts["goal_camera_first_step"] = step_holder["step"]

            result = self.nav.execute(action, on_tick, ctx)
            macro_done = macro_step + 1
            end_tick = hw.last_tick
            next_state = build_state(
                end_tick, cfg, self.light_ref,
                side_max=(side_max["l"], side_max["r"]),
            )

            dist_before = abs(state[0] - goal_cell[0]) + abs(state[1] - goal_cell[1])
            dist_after = abs(next_state[0] - goal_cell[0]) + abs(next_state[1] - goal_cell[1])
            goal_reached = (next_state[0], next_state[1]) == goal_cell
            gt_end_cell = gt_cell_heading(end_tick["gt_x"], end_tick["gt_y"], end_tick["gt_theta"], cfg)
            gt_goal_reached = (gt_end_cell[0], gt_end_cell[1]) == goal_cell

            rew_collision = r_collision if result["collision"] else 0.0
            rew_progress = r_progress * float(dist_before - dist_after)
            rew_goal = r_goal if goal_reached else 0.0
            reward = r_step + rew_collision + rew_progress + rew_goal

            last_step = (macro_step == max_macro_steps - 1)
            end_episode = goal_reached or last_step
            terminal_reason = "goal" if goal_reached else ("max_steps" if last_step else "")

            if learn:
                info = agent.learn(
                    state, action, reward, next_state, goal_reached, alpha,
                    replay=True, end_episode=end_episode,
                )
                counts["replay_updates"] += int(info["replay_updates"]) + int(info["terminal_sweeps"])
                counts["td_abs_sum"] += abs(float(info["td_error"]))
                counts["td_abs_last"] = abs(float(info["td_error"]))
                counts["td_count"] += 1
            else:
                info = {
                    "q_before": q_vals[action],
                    "target": float("nan"),
                    "td_error": float("nan"),
                    "q_after": q_vals[action],
                    "next_max": float("nan"),
                    "replay_updates": 0,
                    "replay_td_abs_mean": float("nan"),
                    "terminal_sweeps": 0,
                }

            self.global_step += 1
            counts["reward"] += reward
            counts["collisions"] += int(bool(result["collision"]))
            counts["wall_hits"] += int(bool(result["wall_hit"]))
            counts["impact_hits"] += int(bool(result["impact_hit"]))
            counts["total_distance_m"] += float(result["distance_m"])
            visited_cells.add(next_state[:2])
            episode_start_cells.append(state[:2])

            row = {
                "episode": episode_id,
                "episode_phase": phase,
                "macro_step": macro_step,
                "global_step": self.global_step,
                "action_idx": action,
                "action_name": ACTIONS[action],
                "selected_greedy": int(greedy),
                "epsilon": epsilon,
                "alpha": alpha,
                "state_cx": state[0], "state_cy": state[1], "state_h": state[2],
                "vision_band": state[3], "light_band": state[4], "side_context": state[5],
                "odom_start_x": start_odom[0], "odom_start_y": start_odom[1],
                "odom_start_theta": start_odom[2],
                "gt_start_x": start_tick["gt_x"], "gt_start_y": start_tick["gt_y"],
                "gt_start_theta": start_tick["gt_theta"],
                "gt_start_cell_x": start_gt_cell[0], "gt_start_cell_y": start_gt_cell[1],
                "gt_start_heading": start_gt_cell[2],
                "next_state_cx": next_state[0], "next_state_cy": next_state[1],
                "next_state_h": next_state[2], "next_vision_band": next_state[3],
                "next_light_band": next_state[4], "next_side_context": next_state[5],
                "odom_end_x": end_tick["odom_x"], "odom_end_y": end_tick["odom_y"],
                "odom_end_theta": end_tick["odom_theta"],
                "gt_end_x": end_tick["gt_x"], "gt_end_y": end_tick["gt_y"],
                "gt_end_theta": end_tick["gt_theta"],
                "gt_end_cell_x": gt_end_cell[0], "gt_end_cell_y": gt_end_cell[1],
                "gt_end_heading": gt_end_cell[2],
                "primitive_status": result["status"],
                "collision": int(bool(result["collision"])),
                "wall_hit": int(bool(result["wall_hit"])),
                "impact_hit": int(bool(result["impact_hit"])),
                "distance_m": result["distance_m"],
                "ticks": result["ticks"],
                "start_time_s": result["start_time"],
                "end_time_s": result["end_time"],
                "duration_s": float(result["end_time"] - result["start_time"]),
                "peak_speed_mps": result["peak_speed_mps"],
                "peak_turn_rate_rad_s": result.get("peak_turn_rate_rad_s", 0.0),
                "side_max_l": side_max["l"],
                "side_max_r": side_max["r"],
                "side_steer_ticks": int(result.get("side_steer_ticks", 0)),
                "final_yaw_error_rad": result["final_yaw_error_rad"],
                "final_gt_yaw_error_rad": result.get("final_gt_yaw_error_rad",
                                                       wrap_angle((start_gt_cell[2] * math.pi / 2.0) - end_tick["gt_theta"])),
                "manhattan_before": dist_before,
                "manhattan_after": dist_after,
                "reward_step": r_step,
                "reward_collision": rew_collision,
                "reward_progress": rew_progress,
                "reward_goal": rew_goal,
                "reward_total": reward,
                "goal_reached": int(goal_reached),
                "gt_goal_reached": int(gt_goal_reached),
                "episode_done": int(end_episode),
                "q_f": q_vals[0], "q_l": q_vals[1], "q_r": q_vals[2], "q_b": q_vals[3],
                "q_before_action": info["q_before"],
                "q_max_state": max(q_vals),
                "td_target": info["target"],
                "td_error": info["td_error"],
                "q_after_action": info["q_after"],
                "next_q_max": info["next_max"],
                "replay_updates": info["replay_updates"],
                "replay_td_abs_mean": info["replay_td_abs_mean"],
                "terminal_sweeps": info["terminal_sweeps"],
            }
            self.tele.log_transition(row)
            state = next_state
            if goal_reached:
                success = True
                success_gt = gt_goal_reached
                break

        end_tick = hw.last_tick
        ep_sim_end = float(end_tick["sim_time_s"])
        end_gt_cell = gt_cell_heading(end_tick["gt_x"], end_tick["gt_y"], end_tick["gt_theta"], cfg)
        if success and not success_gt:
            terminal_reason = "goal_odom_only"
        err_x = end_tick["odom_x"] - end_tick["gt_x"]
        err_y = end_tick["odom_y"] - end_tick["gt_y"]
        err_xy = math.hypot(err_x, err_y)
        err_theta = wrap_angle(end_tick["odom_theta"] - end_tick["gt_theta"])
        wall_s = time.time() - wall_start
        td_mean = (counts["td_abs_sum"] / counts["td_count"]) if counts["td_count"] else float("nan")

        ep_row = {
            "episode": episode_id,
            "episode_phase": phase,
            "epsilon": epsilon,
            "alpha": alpha,
            "success": int(success),
            "success_gt": int(success and success_gt),
            "terminal_reason": terminal_reason if terminal_reason else "max_steps",
            "macro_steps": macro_done,
            "ticks": counts["ticks"],
            "collisions": counts["collisions"],
            "wall_hits": counts["wall_hits"],
            "impact_hits": counts["impact_hits"],
            "total_reward": counts["reward"],
            "sim_time_start_s": ep_sim_start,
            "sim_time_end_s": ep_sim_end,
            "duration_sim_s": ep_sim_end - ep_sim_start,
            "wall_clock_s": wall_s,
            "replay_updates_total": counts["replay_updates"],
            "td_abs_mean": td_mean,
            "td_abs_final": counts["td_abs_last"],
            "q_start_f": q_start[0], "q_start_l": q_start[1],
            "q_start_r": q_start[2], "q_start_b": q_start[3],
            "q_start_best": max(q_start),
            "end_odom_x": end_tick["odom_x"], "end_odom_y": end_tick["odom_y"],
            "end_odom_theta": end_tick["odom_theta"],
            "end_gt_x": end_tick["gt_x"], "end_gt_y": end_tick["gt_y"],
            "end_gt_theta": end_tick["gt_theta"],
            "end_gt_cell_x": end_gt_cell[0], "end_gt_cell_y": end_gt_cell[1],
            "end_gt_heading": end_gt_cell[2],
            "odom_gt_final_xy_err_m": err_xy,
            "odom_gt_final_theta_err_rad": err_theta,
            "cells_visited": len(visited_cells),
            "goal_camera_frames": counts["goal_camera_frames"],
            "goal_camera_first_step": counts["goal_camera_first_step"],
            "total_distance_m": counts["total_distance_m"],
            "state_count": len(agent.q),
            "replay_buffer_size": len(agent.replay),
        }
        self.tele.log_episode(ep_row)
        self.episode_rows.append(ep_row)
        self.episodes_done += 1

        self.log(
            f"episode {episode_id} [{phase}] success={int(success)} gt={int(success and success_gt)} "
            f"macro_steps={macro_done} collisions={counts['collisions']} "
            f"reward={counts['reward']:.2f} sim={ep_sim_end - ep_sim_start:.1f}s "
            f"wall={wall_s:.1f}s states={len(agent.q)}"
        )
        return ep_row

    # ------------------------------------------------------------------
    def run(self) -> None:
        cfg = self.cfg
        if self.mode == "train":
            n_eps = int(cfg["training"]["episodes"])
            post_eval = int(cfg["training"].get("eval_episodes", 0))
            max_train = int(cfg["qlearning"]["max_macro_steps_train"])
            max_eval = int(cfg["qlearning"]["max_macro_steps_eval"])
            checkpoint_every = max(1, int(cfg["training"].get("checkpoint_every", 1)))
            self.log(f"start training: episodes={n_eps} post_eval={post_eval} max_train={max_train}")
            for ep in range(n_eps):
                eps = self.agent.epsilon_for_episode(ep)
                alpha = self.agent.alpha_for_episode(ep, n_eps)
                self.run_episode(ep, "train", max_train, eps, alpha, learn=True)
                if (ep + 1) % checkpoint_every == 0 or ep == n_eps - 1:
                    snap = self.tele.snapshots_dir / f"q_ep_{ep + 1:03d}.npz"
                    self.agent.save(str(snap))

            q_save = self.agent.save(
                str(self.run_dir / "q_table.npz"),
                str(self.run_dir / "q_table.csv"),
            )
            self.log(f"saved Q-table: {q_save}")

            for i in range(post_eval):
                self.run_episode(n_eps + i, "post_eval", max_eval, 0.0, 0.0, learn=False)
        elif self.mode == "eval":
            n_eps = int(cfg["eval"]["episodes"])
            max_steps = int(cfg["eval"]["max_macro_steps"])
            self.log(f"start eval: episodes={n_eps} max_steps={max_steps} gamma={self.agent.gamma}")
            for i in range(n_eps):
                self.run_episode(i, "eval", max_steps, 0.0, 0.0, learn=False)
        else:
            raise ValueError(f"Unknown mode {self.mode!r}")

    def finish(self) -> dict:
        wall_s = time.time() - self.wall_start
        sim_s = float(self.hw.last_tick["sim_time_s"]) - self.run_started_sim if self.hw.last_tick else 0.0
        train_rows = [r for r in self.episode_rows if r["episode_phase"] == "train"]
        post_rows = [r for r in self.episode_rows if r["episode_phase"] == "post_eval"]
        eval_rows = [r for r in self.episode_rows if r["episode_phase"] == "eval"]
        training_rows = train_rows or eval_rows
        summary = {
            "mode": self.mode,
            "run_tag": self.cfg["run_tag"],
            "world": self.cfg.get("world"),
            "world_id": self.cfg["maze"].get("world_id"),
            "grid": [int(self.cfg["maze"]["cells_x"]), int(self.cfg["maze"]["cells_y"])],
            "accessible_cells": int(self.cfg["maze"]["accessible_cells"]),
            "shortest_macro_steps": int(self.cfg["maze"]["shortest_macro_steps"]),
            "finished_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "wall_s": wall_s,
            "sim_s": sim_s,
            "real_time_factor": (sim_s / wall_s) if wall_s > 0 else 0.0,
            "episodes_logged": len(self.episode_rows),
            "training_episodes": len(train_rows),
            "training_successes": sum(int(r["success"]) for r in train_rows),
            "training_successes_gt": sum(int(r["success_gt"]) for r in train_rows),
            "last10_training_successes": sum(int(r["success"]) for r in train_rows[-10:]),
            "post_eval_episodes": len(post_rows),
            "post_eval_successes": sum(int(r["success"]) for r in post_rows),
            "post_eval_successes_gt": sum(int(r["success_gt"]) for r in post_rows),
            "post_eval_macro_steps": [int(r["macro_steps"]) for r in post_rows],
            "eval_episodes": len(eval_rows),
            "eval_successes": sum(int(r["success"]) for r in eval_rows),
            "eval_successes_gt": sum(int(r["success_gt"]) for r in eval_rows),
            "eval_macro_steps": [int(r["macro_steps"]) for r in eval_rows],
            "eval_duration_sim_s": [float(r["duration_sim_s"]) for r in eval_rows],
            "q_states": len(self.agent.q),
            "total_q_updates": int(self.agent.total_updates),
            "replay_buffer_size": len(self.agent.replay),
            "fallback_lookups": int(self.agent.fallback_lookups),
            "bootstrap_backoffs": int(self.agent.bootstrap_backoffs),
            "policy_source": self.policy_source,
        }
        self.tele.log_meta(summary)
        self.tele.mark_done({"finished": True, **summary})
        self.tele.close()
        return summary


def _run_seed_offset(cfg: dict) -> int:
    # Training and evaluation use independent but reproducible action streams.
    mode = cfg["mode"]
    return 0 if mode == "train" else 100003


def main() -> int:
    controller_dir = Path(__file__).resolve().parent
    cfg = load_config(controller_dir)
    runner = None
    try:
        runner = MazeRunner(cfg)
        runner.run()
        summary = runner.finish()
        print(
            f"epuck_maze: finished mode={summary['mode']} episodes={summary['episodes_logged']} "
            f"wall_s={summary['wall_s']:.1f} rtf={summary['real_time_factor']:.2f}",
            flush=True,
        )
        try:
            runner.hw.robot.simulationQuit(0)
        except Exception:
            pass
        return 0
    except SimulationEnded:
        print("epuck_maze: Webots ended the simulation", flush=True)
        return 0
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        try:
            if runner is not None:
                runner.log("CONTROLLER ERROR:\n" + tb)
                runner.tele.mark_done({"finished": False, "error": tb})
                runner.tele.close()
            else:
                runs_dir = Path(cfg["_meta"]["runs_dir"]) / str(cfg["run_tag"])
                runs_dir.mkdir(parents=True, exist_ok=True)
                with open(runs_dir / "controller_error.log", "w", encoding="utf-8") as handle:
                    handle.write(tb)
        except Exception:
            pass
        raise


if __name__ == "__main__":
    sys.exit(main())
