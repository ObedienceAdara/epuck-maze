"""Closed-loop macro actions for the e-puck: drive one cell, turn in place.

The high-level Q-learning agent selects one option at each cell:
    forward : drive one cell (0.34 m) straight, or probe a wall and back out
    left    : rotate +90 degrees (counter-clockwise)
    right   : rotate -90 degrees (clockwise)
    back    : rotate 180 degrees (counter-clockwise)

Each option is implemented with encoder/gyro feedback and IR / accelerometer
safety checks. Telemetry is emitted through ``on_tick`` for every control step.
"""

from __future__ import annotations

import math

import numpy as np

from robot_io import SimulationEnded, wrap_angle


TURN_ANGLES = {
    1: math.pi / 2.0,    # left
    2: -math.pi / 2.0,   # right
    3: math.pi,          # back (U-turn)
}


def _clip(value: float, limit: float) -> float:
    return float(np.clip(value, -limit, limit))


class MacroController:
    def __init__(self, hardware, cfg: dict):
        self.hw = hardware
        self.cfg = cfg
        self.drive = cfg["drive"]
        self.sensors = cfg["sensors"]
        self.r = float(cfg["robot"]["wheel_radius"])
        self.b = float(cfg["robot"]["track_width"])
        self.pitch = float(cfg["maze"]["cell_pitch"])

    # ------------------------------------------------------------------
    def execute(self, action_idx: int, on_tick, ctx: dict) -> dict:
        if action_idx == 0:
            return self._run_forward(on_tick, ctx)
        return self._run_turn(TURN_ANGLES[action_idx], on_tick, ctx)

    # ------------------------------------------------------------------
    def _pose_snapshot(self, tick: dict, yaw_target: float | None = None) -> dict:
        out = {
            "odom": (tick["odom_x"], tick["odom_y"], tick["odom_theta"]),
            "gt": (tick["gt_x"], tick["gt_y"], tick["gt_theta"]),
        }
        if yaw_target is not None:
            out["yaw_error"] = yaw_target - tick["odom_theta"]
        return out

    # ------------------------------------------------------------------
    def _run_forward(self, on_tick, ctx: dict) -> dict:
        hw = self.hw
        d = self.drive
        s = self.sensors
        r, b = self.r, self.b
        target = self.pitch
        tol = float(d["forward_tolerance_m"])
        cruise = float(d["cruise_speed"])
        creep = float(d["creep_speed"])
        backoff_speed = float(d["backoff_speed"])
        backoff_tol = float(d["backoff_tolerance_m"])
        decel = float(d["forward_decel_accel"])
        kp, kd = float(d["yaw_kp"]), float(d["yaw_kd"])
        ki = float(d.get("yaw_ki", 7.0))
        integral_limit = float(d.get("yaw_integral_limit", 0.1))
        max_corr = float(d["max_yaw_correction"])
        slow_thr = float(s["ps_wall_slow_raw"])
        stop_thr = float(s["ps_wall_stop_raw"])
        impact_thr = float(s["accel_impact_threshold"])
        settle_n = int(d["settle_steps"])
        timeout = float(d["forward_timeout_s"])
        backoff_timeout = float(d["backoff_timeout_s"])
        side_gain = float(d.get("side_steer_gain", 0.003))
        side_deadband = float(d.get("side_steer_deadband_raw", 72.0))
        side_alpha = float(d.get("side_ema_alpha", 0.3))
        side_l_filt = None
        side_r_filt = None
        side_steer_ticks = 0

        first = hw.last_tick
        start_l = float(first["enc_left_rad"])
        start_r = float(first["enc_right_rad"])
        start_odom = (float(first["odom_x"]), float(first["odom_y"]), float(first["odom_theta"]))
        start_gt = (float(first["gt_x"]), float(first["gt_y"]), float(first["gt_theta"]))
        start_time = float(first["sim_time_s"])
        yaw0 = start_odom[2]

        phase = "forward"
        phase_start = start_time
        collision = False
        wall_hit = False
        impact_hit = False
        status = "success"
        progress = 0.0
        peak_v = 0.0
        max_abs_yaw_err = 0.0
        last_cmd = None
        n_ticks = 0
        stop_ready = False
        yaw_integral = 0.0

        def read_and_command_forward(tick, cmd, mode):
            nonlocal n_ticks, max_abs_yaw_err, peak_v
            on_tick(tick, cmd, ctx)
            n_ticks += 1

        while True:
            try:
                tick = hw.step_read()
            except SimulationEnded:
                raise
            n_ticks += 1
            progress = 0.5 * ((tick["enc_left_rad"] - start_l) + (tick["enc_right_rad"] - start_r)) * r
            yaw_err = yaw0 - float(tick["odom_theta"])
            max_abs_yaw_err = max(max_abs_yaw_err, abs(yaw_err))
            v_body = 0.5 * (tick["enc_left_speed"] + tick["enc_right_speed"]) * r
            peak_v = max(peak_v, abs(v_body))
            impact_event = float(tick["accel_impact"]) > impact_thr

            if phase == "forward":
                remaining = target - progress
                if impact_event and progress > 0.02 and v_body > 0.03:
                    # Physical shock while driving: treat as a bump, back out.
                    collision = True
                    impact_hit = True
                    phase = "brake"
                    phase_start = tick["sim_time_s"]
                    cmd = hw.apply_motors(0.0, 0.0, desired_v=0.0, desired_omega=0.0,
                                          mode="brake", yaw_error=yaw_err)
                elif tick["front_prox_filt"] > stop_thr and progress > 0.015:
                    collision = True
                    wall_hit = True
                    phase = "brake"
                    phase_start = tick["sim_time_s"]
                    cmd = hw.apply_motors(0.0, 0.0, desired_v=0.0, desired_omega=0.0,
                                          mode="brake", yaw_error=yaw_err)
                elif remaining <= tol:
                    phase = "stop_done"
                    status = "success"
                    cmd = hw.apply_motors(0.0, 0.0, desired_v=0.0, desired_omega=0.0,
                                          mode="stop", yaw_error=yaw_err)
                elif tick["sim_time_s"] - start_time > timeout:
                    phase = "stop_done"
                    status = "forward_timeout"
                    cmd = hw.apply_motors(0.0, 0.0, desired_v=0.0, desired_omega=0.0,
                                          mode="stop", yaw_error=yaw_err)
                else:
                    if tick["front_prox_filt"] > slow_thr:
                        v_cmd = creep
                    else:
                        # Decelerate along a constant-deceleration profile; the end
                        # offset equals half the position tolerance so the robot can
                        # finish the governed profile without stalling.
                        v_cmd = min(cruise, math.sqrt(2.0 * decel * max(remaining - 0.5 * tol, 0.0)))
                    # PI yaw control removes the steady-state heading error caused by
                    # the realistic left/right wheel gain mismatch (and floor friction).
                    yaw_integral = _clip(yaw_integral + yaw_err * hw.dt_s, integral_limit)
                    # Side IR (ps1/ps2 right, ps5/ps6 left), EMA filtered: if
                    # lateral drift brings a corridor wall within IR range, the
                    # filtered side reading rises above the baseline dead-band
                    # and the yaw-rate command steers gently away from it.
                    left_raw = max(float(tick["ps_raw"][5]), float(tick["ps_raw"][6]))
                    right_raw = max(float(tick["ps_raw"][1]), float(tick["ps_raw"][2]))
                    if side_l_filt is None:
                        side_l_filt, side_r_filt = left_raw, right_raw
                    else:
                        side_l_filt += side_alpha * (left_raw - side_l_filt)
                        side_r_filt += side_alpha * (right_raw - side_r_filt)
                    side_excess_l = max(0.0, side_l_filt - side_deadband)
                    side_excess_r = max(0.0, side_r_filt - side_deadband)
                    if side_excess_l > 0.0 or side_excess_r > 0.0:
                        side_steer_ticks += 1
                    omega_cmd = _clip(
                        kp * yaw_err + ki * yaw_integral - kd * float(tick["gyro_z"])
                        - side_gain * (side_excess_l - side_excess_r),
                        max_corr,
                    )
                    if abs(yaw_err) > 0.30:
                        v_cmd *= max(0.35, 1.0 - 1.2 * abs(yaw_err))
                    wl_des = (v_cmd - omega_cmd * b / 2.0) / r
                    wr_des = (v_cmd + omega_cmd * b / 2.0) / r
                    cmd = hw.apply_motors(wl_des, wr_des, desired_v=v_cmd, desired_omega=omega_cmd,
                                          mode="forward", yaw_error=yaw_err)

            elif phase == "brake":
                # Physical contact: wall detection (front IR) usually starts the
                # brake a tick or two earlier; the accelerometer spike during
                # braking confirms the actual bump and is recorded as impact.
                if impact_event:
                    impact_hit = True
                cmd = hw.apply_motors(0.0, 0.0, desired_v=0.0, desired_omega=0.0,
                                      mode="brake", yaw_error=yaw_err)
                if abs(v_body) < 0.008 or tick["sim_time_s"] - phase_start > 0.8:
                    phase = "backoff"
                    phase_start = tick["sim_time_s"]

            elif phase == "backoff":
                if progress <= backoff_tol:
                    phase = "stop_done"
                    status = "wall_aborted" if wall_hit else "impact_aborted"
                    cmd = hw.apply_motors(0.0, 0.0, desired_v=0.0, desired_omega=0.0,
                                          mode="stop", yaw_error=yaw_err)
                elif max(float(tick["ps_raw"][3]), float(tick["ps_raw"][4])) > stop_thr:
                    # Rear IR pair (ps3/ps4) would hit something behind us.
                    phase = "stop_done"
                    status = "rear_blocked"
                    cmd = hw.apply_motors(0.0, 0.0, desired_v=0.0, desired_omega=0.0,
                                          mode="stop", yaw_error=yaw_err)
                elif tick["sim_time_s"] - phase_start > backoff_timeout:
                    phase = "stop_done"
                    status = "backoff_timeout"
                    cmd = hw.apply_motors(0.0, 0.0, desired_v=0.0, desired_omega=0.0,
                                          mode="stop", yaw_error=yaw_err)
                else:
                    v_cmd = -backoff_speed
                    yaw_integral = _clip(yaw_integral + yaw_err * hw.dt_s, integral_limit)
                    omega_cmd = _clip(
                        kp * yaw_err + ki * yaw_integral - kd * float(tick["gyro_z"]), max_corr
                    )
                    wl_des = (v_cmd - omega_cmd * b / 2.0) / r
                    wr_des = (v_cmd + omega_cmd * b / 2.0) / r
                    cmd = hw.apply_motors(wl_des, wr_des, desired_v=v_cmd, desired_omega=omega_cmd,
                                          mode="backoff", yaw_error=yaw_err)

            elif phase == "stop_done":
                cmd = hw.apply_motors(0.0, 0.0, desired_v=0.0, desired_omega=0.0,
                                      mode="stop", yaw_error=yaw_err)
                on_tick(tick, cmd, ctx)
                # Settle at rest (slew-limited motors come to a stop).
                for _ in range(settle_n):
                    tick = hw.step_read()
                    n_ticks += 1
                    yaw_err = yaw0 - float(tick["odom_theta"])
                    cmd = hw.apply_motors(0.0, 0.0, desired_v=0.0, desired_omega=0.0,
                                          mode="stop", yaw_error=yaw_err)
                    on_tick(tick, cmd, ctx)
                stop_ready = True
                break

            on_tick(tick, cmd, ctx)

        last = hw.last_tick
        final_progress = 0.5 * ((last["enc_left_rad"] - start_l) + (last["enc_right_rad"] - start_r)) * r
        return {
            "status": status,
            "collision": bool(collision),
            "wall_hit": bool(wall_hit),
            "impact_hit": bool(impact_hit),
            "distance_m": float(final_progress),
            "start_time": start_time,
            "end_time": float(last["sim_time_s"]),
            "start_odom": start_odom,
            "end_odom": (float(last["odom_x"]), float(last["odom_y"]), float(last["odom_theta"])),
            "start_gt": start_gt,
            "end_gt": (float(last["gt_x"]), float(last["gt_y"]), float(last["gt_theta"])),
            "ticks": n_ticks,
            "peak_speed_mps": float(peak_v),
            "max_abs_yaw_error_rad": float(max_abs_yaw_err),
            "final_yaw_error_rad": float(yaw0 - last["odom_theta"]),
            "final_speed_mps": float(0.5 * (last["enc_left_speed"] + last["enc_right_speed"]) * r),
            "side_steer_ticks": int(side_steer_ticks),
        }

    # ------------------------------------------------------------------
    def _run_turn(self, delta: float, on_tick, ctx: dict) -> dict:
        hw = self.hw
        d = self.drive
        r, b = self.r, self.b
        tol = float(d["turn_tolerance_rad"])
        max_rate = float(d["turn_max_rate"])
        kp = float(d["turn_kp"])
        settle_rate = float(d["turn_settle_rate"])
        settle_n = int(d["settle_steps"])
        timeout = float(d["turn_timeout_s"])

        first = hw.last_tick
        start_odom = (float(first["odom_x"]), float(first["odom_y"]), float(first["odom_theta"]))
        start_gt = (float(first["gt_x"]), float(first["gt_y"]), float(first["gt_theta"]))
        start_time = float(first["sim_time_s"])
        target = start_odom[2] + delta

        status = "success"
        n_ticks = 0
        peak_rate = 0.0
        max_abs_rate_cmd = 0.0
        phase_start = start_time

        # Up to two correction passes: main pass plus a trim if residual > 2*tol.
        for attempt in range(2):
            phase_start = float(hw.last_tick["sim_time_s"])
            while True:
                tick = hw.step_read()
                n_ticks += 1
                remaining = target - float(tick["odom_theta"])
                gyro_z = float(tick["gyro_z"])
                peak_rate = max(peak_rate, abs(gyro_z))
                if abs(remaining) <= tol and abs(gyro_z) <= settle_rate:
                    cmd = hw.apply_motors(0.0, 0.0, desired_v=0.0, desired_omega=0.0,
                                          mode="stop", yaw_error=remaining)
                    on_tick(tick, cmd, ctx)
                    break
                if tick["sim_time_s"] - phase_start > timeout:
                    status = "turn_timeout"
                    cmd = hw.apply_motors(0.0, 0.0, desired_v=0.0, desired_omega=0.0,
                                          mode="stop", yaw_error=remaining)
                    on_tick(tick, cmd, ctx)
                    break
                omega_cmd = _clip(kp * remaining, max_rate)
                max_abs_rate_cmd = max(max_abs_rate_cmd, abs(omega_cmd))
                wl_des = (-omega_cmd * b / 2.0) / r
                wr_des = (omega_cmd * b / 2.0) / r
                cmd = hw.apply_motors(wl_des, wr_des, desired_v=0.0, desired_omega=omega_cmd,
                                      mode="turn", yaw_error=remaining)
                on_tick(tick, cmd, ctx)

            # Settle at rest, logging the deceleration ticks.
            for _ in range(settle_n):
                tick = hw.step_read()
                n_ticks += 1
                remaining = target - float(tick["odom_theta"])
                peak_rate = max(peak_rate, abs(float(tick["gyro_z"])))
                cmd = hw.apply_motors(0.0, 0.0, desired_v=0.0, desired_omega=0.0,
                                      mode="stop", yaw_error=remaining)
                on_tick(tick, cmd, ctx)
            residual = target - float(hw.last_tick["odom_theta"])
            if abs(residual) <= 2.0 * tol or status != "success" or attempt == 1:
                break

        last = hw.last_tick
        final_target_yaw = start_odom[2] + delta
        final_gt_target = start_gt[2] + delta
        return {
            "status": status,
            "collision": False,
            "wall_hit": False,
            "impact_hit": False,
            "distance_m": 0.0,
            "start_time": start_time,
            "end_time": float(last["sim_time_s"]),
            "start_odom": start_odom,
            "end_odom": (float(last["odom_x"]), float(last["odom_y"]), float(last["odom_theta"])),
            "start_gt": start_gt,
            "end_gt": (float(last["gt_x"]), float(last["gt_y"]), float(last["gt_theta"])),
            "ticks": n_ticks,
            "peak_speed_mps": 0.0,
            "max_abs_yaw_error_rad": float(abs(delta)),
            "final_yaw_error_rad": float(final_target_yaw - last["odom_theta"]),
            "final_gt_yaw_error_rad": float(wrap_angle(final_gt_target - last["gt_theta"])),
            "peak_turn_rate_rad_s": float(peak_rate),
            "final_speed_mps": float(0.5 * (last["enc_left_speed"] + last["enc_right_speed"]) * r),
            "side_steer_ticks": 0,
        }
