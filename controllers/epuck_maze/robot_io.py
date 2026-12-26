"""Hardware interface for the Webots e-puck.

Owns all device handles, sensor sampling, sensor models, wheel odometry and
the stepper-motor command layer. Nothing in this module uses the Supervisor
pose as control input: the Supervisor is used only for episode reset (teleport)
and for ground-truth logging/evaluation.
"""

from __future__ import annotations

import math
import numpy as np

from controller import Supervisor


class SimulationEnded(RuntimeError):
    """Raised when Webots asks the controller to terminate."""


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _invert_lookup(table, raw_value: float) -> float:
    """Invert a Webots lookup table [input, output, noise, ...]."""
    if table is None or len(table) < 6:
        return raw_value
    t = np.asarray(table, dtype=float).reshape(-1, 3)
    outputs = t[:, 1]
    inputs = t[:, 0]
    order = np.argsort(outputs)
    return float(np.interp(raw_value, outputs[order], inputs[order]))


class RobotHardware:
    """All robot I/O, sensor processing and the calibrated motor layer."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.robot = Supervisor()
        self.dt = int(self.robot.getBasicTimeStep())
        self.dt_s = self.dt / 1000.0
        self.tick_count = 0
        self.last_tick = None
        self.last_cmd = None

        # Robot geometry and motor model.
        robot_cfg = cfg["robot"]
        self.wheel_radius = float(robot_cfg["wheel_radius"])
        self.track_width = float(robot_cfg["track_width"])
        self.max_wheel_accel = float(robot_cfg["max_wheel_accel_rad_s2"])
        self.wheel_steps_per_rev = int(robot_cfg["wheel_steps_per_rev"])
        self.step_rad_s = 2.0 * math.pi / self.wheel_steps_per_rev
        self.camera_period = max(1, int(robot_cfg["camera_period_steps"]))
        self.encoder_alpha = float(robot_cfg["encoder_velocity_alpha"])
        self.gyro_fusion_encoder = float(robot_cfg.get("gyro_fusion_encoder", 0.0))
        self.teleport_settle_steps = int(robot_cfg["teleport_settle_steps"])
        self.motor_scale_l = float(robot_cfg["motor_command_scale_left"])
        self.motor_scale_r = float(robot_cfg["motor_command_scale_right"])

        # Devices.
        self.ps = [self._dev(f"ps{i}") for i in range(8)]
        self.ls = [self._dev(f"ls{i}") for i in range(8)]
        self.acc = self._dev("accelerometer")
        self.gyro = self._dev("gyro")
        self.camera = self._dev("camera")
        self.enc_l = self._dev("left wheel sensor")
        self.enc_r = self._dev("right wheel sensor")
        self.motor_l = self._dev("left wheel motor")
        self.motor_r = self._dev("right wheel motor")
        self.self_node = self.robot.getSelf()
        self._translation_field = self.self_node.getField("translation")
        self._rotation_field = self.self_node.getField("rotation")

        period = self.dt
        for dev in self.ps + self.ls + [self.acc, self.gyro, self.enc_l, self.enc_r]:
            dev.enable(period)
        self.camera.enable(period * self.camera_period)

        # Motors: velocity control mode.
        for motor in (self.motor_l, self.motor_r):
            motor.setPosition(float("inf"))
            motor.setVelocity(0.0)
        self.motor_max_velocity = min(
            float(robot_cfg["max_wheel_rad_s"]),
            float(self.motor_l.getMaxVelocity()),
            float(self.motor_r.getMaxVelocity()),
        )
        self.prev_target_l = 0.0
        self.prev_target_r = 0.0

        # Gyro lookup table: raw counts -> rad/s.
        self.gyro_table = self.gyro.getLookupTable()
        self.gyro_bias = np.zeros(3, dtype=float)

        # Sensor filters.
        self.front_filt = None
        self.accel_lowpass = None
        self.cam_ready = False
        self.cam_features = {
            "cam_mean_r": 0.0,
            "cam_mean_g": 0.0,
            "cam_mean_b": 0.0,
            "cam_brightness": 0.0,
            "cam_green_px": 0,
            "cam_green_frac": 0.0,
            "cam_goal_visible": 0,
        }
        self.cam_width = int(self.camera.getWidth())
        self.cam_height = int(self.camera.getHeight())

        # Encoder state.
        self.prev_enc_l = None
        self.prev_enc_r = None
        self.enc_l_raw_speed = 0.0
        self.enc_r_raw_speed = 0.0
        self.enc_l_filt_speed = 0.0
        self.enc_r_filt_speed = 0.0
        self.enc_l_step = 0
        self.enc_r_step = 0
        self.prev_gyro_corrected = np.zeros(3, dtype=float)

        # Odometry state (sensor-estimated pose).
        self.odom_tracking = False
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_theta = 0.0
        self.odom_theta_enc = 0.0

        self.inventory = self._build_inventory()

    def _dev(self, name: str):
        device = self.robot.getDevice(name)
        if device is None:
            raise RuntimeError(f"Missing Webots device: {name}")
        return device

    def _build_inventory(self) -> dict:
        names = []
        try:
            count = self.robot.getNumberOfDevices()
            for idx in range(count):
                names.append(self.robot.getDeviceByIndex(idx).getName())
        except Exception:
            names = []
        return {
            "devices": names,
            "sampling_period_ms": self.dt,
            "camera_period_ms": self.dt * self.camera_period,
            "camera_width": self.cam_width,
            "camera_height": self.cam_height,
            "wheel_radius_m": self.wheel_radius,
            "track_width_m": self.track_width,
            "motor_max_velocity_rad_s": self.motor_max_velocity,
            "motor_max_accel_rad_s2": self.max_wheel_accel,
            "encoder_steps_per_rev": self.wheel_steps_per_rev,
            "gyro_lookup_table": [float(v) for v in self.gyro_table],
            "supervisor": bool(self.robot.getSupervisor()),
        }

    # ------------------------------------------------------------------
    # Time, camera and sensor reads
    # ------------------------------------------------------------------
    def _update_camera(self) -> bool:
        raw = self.camera.getImage()
        if not raw:
            return False
        arr = np.frombuffer(raw, dtype=np.uint8)
        expected = self.cam_width * self.cam_height * 4
        if arr.size != expected:
            return False
        # Webots returns BGRA bytes.
        img = arr.reshape(self.cam_height, self.cam_width, 4)
        b = img[:, :, 0].astype(np.float32)
        g = img[:, :, 1].astype(np.float32)
        r = img[:, :, 2].astype(np.float32)

        mean_r = float(r.mean())
        mean_g = float(g.mean())
        mean_b = float(b.mean())
        brightness = (mean_r + mean_g + mean_b) / 3.0

        green_mask = (g > 1.3 * r + 15.0) & (g > 1.25 * b + 10.0) & (g > 55.0)
        green_px = int(green_mask.sum())
        green_frac = green_px / float(self.cam_width * self.cam_height)
        sensor_cfg = self.cfg["sensors"]
        goal_visible = int(
            green_px >= int(sensor_cfg["cam_green_min_px"])
            and green_frac >= float(sensor_cfg["cam_green_min_frac"])
        )
        self.cam_features = {
            "cam_mean_r": mean_r,
            "cam_mean_g": mean_g,
            "cam_mean_b": mean_b,
            "cam_brightness": brightness,
            "cam_green_px": green_px,
            "cam_green_frac": green_frac,
            "cam_goal_visible": goal_visible,
        }
        self.cam_ready = True
        return True

    def step_read(self) -> dict:
        """Advance physics one basic timestep and read all sensors."""
        if self.robot.step(self.dt) == -1:
            raise SimulationEnded()
        self.tick_count += 1
        dt = self.dt_s

        ps_raw = np.array([d.getValue() for d in self.ps], dtype=float)
        ls_raw = np.array([d.getValue() for d in self.ls], dtype=float)
        acc = np.array(self.acc.getValues(), dtype=float)
        gyro_raw = np.array(self.gyro.getValues(), dtype=float)
        gyro_rad = np.array(
            [_invert_lookup(self.gyro_table, float(v)) for v in gyro_raw],
            dtype=float,
        )
        gyro_corrected = gyro_rad - self.gyro_bias

        # Encoders and wheel velocity estimates (1000-step encoders are quantized).
        enc_l = float(self.enc_l.getValue())
        enc_r = float(self.enc_r.getValue())
        if self.prev_enc_l is None:
            d_l = d_r = 0.0
        else:
            d_l = enc_l - self.prev_enc_l
            d_r = enc_r - self.prev_enc_r
        raw_l = d_l / dt
        raw_r = d_r / dt
        if self.prev_enc_l is None:
            self.enc_l_filt_speed = 0.0
            self.enc_r_filt_speed = 0.0
        else:
            a = self.encoder_alpha
            self.enc_l_filt_speed += a * (raw_l - self.enc_l_filt_speed)
            self.enc_r_filt_speed += a * (raw_r - self.enc_r_filt_speed)
        self.enc_l_raw_speed = raw_l
        self.enc_r_raw_speed = raw_r
        self.enc_l_step = enc_l / (2.0 * math.pi / self.wheel_steps_per_rev)
        self.enc_r_step = enc_r / (2.0 * math.pi / self.wheel_steps_per_rev)

        # Camera is sampled at camera_period_steps (e-puck-like ~7.8 fps here).
        cam_updated = False
        if self.tick_count % self.camera_period == 0:
            cam_updated = self._update_camera()

        # Front proximity: pair ps0 (front-right) / ps7 (front-left), EMA filtered.
        front_raw = 0.5 * (float(ps_raw[0]) + float(ps_raw[7]))
        if self.front_filt is None:
            self.front_filt = front_raw
        else:
            a = float(self.cfg["sensors"]["front_ema_alpha"])
            self.front_filt += a * (front_raw - self.front_filt)

        # Accelerometer: dynamic acceleration = high-pass of |a|.
        acc_norm = float(np.linalg.norm(acc))
        if self.accel_lowpass is None:
            self.accel_lowpass = acc_norm
        self.accel_lowpass += 0.08 * (acc_norm - self.accel_lowpass)
        accel_impact = abs(acc_norm - self.accel_lowpass)

        # Odometry integration from encoders with gyro yaw. This is the pose
        # used by the Q-learning state (never the Supervisor ground truth).
        if self.odom_tracking:
            gyro_z_prev = float(self.prev_gyro_corrected[2])
            gyro_z_now = float(gyro_corrected[2])
            dtheta_g = 0.5 * (gyro_z_prev + gyro_z_now) * dt
            dtheta_e = (d_r - d_l) * self.wheel_radius / self.track_width
            dtheta = dtheta_g + self.gyro_fusion_encoder * (dtheta_e - dtheta_g)
            ds = 0.5 * (d_l + d_r) * self.wheel_radius
            mid = self.odom_theta + 0.5 * dtheta
            self.odom_x += ds * math.cos(mid)
            self.odom_y += ds * math.sin(mid)
            self.odom_theta += dtheta
            self.odom_theta_enc += dtheta_e

        # Ground truth, for logging and evaluation only.
        pos = self.self_node.getPosition()
        ori = self.self_node.getOrientation()
        gt_theta = math.atan2(float(ori[3]), float(ori[0]))

        self.prev_enc_l = enc_l
        self.prev_enc_r = enc_r
        self.prev_gyro_corrected = gyro_corrected.copy()

        tick = {
            "tick_count": self.tick_count,
            "sim_time_s": float(self.robot.getTime()),
            "ps_raw": ps_raw,
            "ls_raw": ls_raw,
            "accel": acc,
            "accel_norm": acc_norm,
            "accel_impact": accel_impact,
            "gyro_raw": gyro_raw,
            "gyro_rad": gyro_corrected,
            "gyro_raw_z": float(gyro_raw[2]),
            "gyro_z": float(gyro_corrected[2]),
            "enc_left_rad": enc_l,
            "enc_right_rad": enc_r,
            "enc_delta_left_rad": d_l,
            "enc_delta_right_rad": d_r,
            "enc_left_raw_speed": raw_l,
            "enc_right_raw_speed": raw_r,
            "enc_left_speed": float(self.enc_l_filt_speed),
            "enc_right_speed": float(self.enc_r_filt_speed),
            "enc_left_step": self.enc_l_step,
            "enc_right_step": self.enc_r_step,
            "cam_updated": int(cam_updated),
            "front_prox_raw": front_raw,
            "front_prox_filt": float(self.front_filt),
            "odom_x": float(self.odom_x),
            "odom_y": float(self.odom_y),
            "odom_theta": float(self.odom_theta),
            "odom_theta_enc": float(self.odom_theta_enc),
            "gt_x": float(pos[0]),
            "gt_y": float(pos[1]),
            "gt_z": float(pos[2]),
            "gt_theta": float(gt_theta),
        }
        tick.update(self.cam_features)
        self.last_tick = tick
        return tick

    # ------------------------------------------------------------------
    # Motor command layer
    # ------------------------------------------------------------------
    def _zero_command(self, mode: str = "idle") -> dict:
        return {
            "mode": mode,
            "des_v": 0.0,
            "des_omega": 0.0,
            "des_wheel_l": 0.0,
            "des_wheel_r": 0.0,
            "cmd_wheel_l": 0.0,
            "cmd_wheel_r": 0.0,
            "cmd_steps_l": 0,
            "cmd_steps_r": 0,
            "yaw_error": 0.0,
        }

    def stop_now(self) -> dict:
        """Immediate zero velocity command (used before teleporting)."""
        self.motor_l.setVelocity(0.0)
        self.motor_r.setVelocity(0.0)
        self.prev_target_l = 0.0
        self.prev_target_r = 0.0
        self.last_cmd = self._zero_command("stop")
        return self.last_cmd

    def apply_motors(
        self,
        wheel_left: float,
        wheel_right: float,
        desired_v: float | None = None,
        desired_omega: float | None = None,
        mode: str = "idle",
        yaw_error: float = 0.0,
    ) -> dict:
        """Command wheel angular speeds with saturation, gain, slew and quantization.

        Inputs are desired physical wheel speeds in rad/s. The model applies a
        small per-wheel calibration scale, an acceleration limit and 1000-step
        stepper resolution before writing the target velocity to Webots.
        """
        max_w = self.motor_max_velocity
        des_l = float(np.clip(wheel_left, -max_w, max_w))
        des_r = float(np.clip(wheel_right, -max_w, max_w))
        target_l = float(np.clip(des_l * self.motor_scale_l, -max_w, max_w))
        target_r = float(np.clip(des_r * self.motor_scale_r, -max_w, max_w))

        limit = self.max_wheel_accel * self.dt_s

        def slew(prev: float, target: float) -> float:
            delta = target - prev
            if delta > limit:
                return prev + limit
            if delta < -limit:
                return prev - limit
            return target

        slewed_l = slew(self.prev_target_l, target_l)
        slewed_r = slew(self.prev_target_r, target_r)

        def quantize(value: float):
            steps = int(round(value / self.step_rad_s))
            q = float(np.clip(steps * self.step_rad_s, -max_w, max_w))
            return q, steps

        cmd_l, steps_l = quantize(slewed_l)
        cmd_r, steps_r = quantize(slewed_r)
        self.motor_l.setVelocity(cmd_l)
        self.motor_r.setVelocity(cmd_r)
        self.prev_target_l = cmd_l
        self.prev_target_r = cmd_r

        if desired_v is None:
            desired_v = 0.5 * (des_l + des_r) * self.wheel_radius
        if desired_omega is None:
            desired_omega = (des_r - des_l) * self.wheel_radius / self.track_width
        cmd = {
            "mode": mode,
            "des_v": float(desired_v),
            "des_omega": float(desired_omega),
            "des_wheel_l": des_l,
            "des_wheel_r": des_r,
            "cmd_wheel_l": cmd_l,
            "cmd_wheel_r": cmd_r,
            "cmd_steps_l": int(steps_l),
            "cmd_steps_r": int(steps_r),
            "yaw_error": float(yaw_error),
        }
        self.last_cmd = cmd
        return cmd

    # ------------------------------------------------------------------
    # Reset / calibration helpers
    # ------------------------------------------------------------------
    def calibrate_gyro(self, samples: int) -> dict:
        """Average gyro readings while the robot is stationary."""
        values = []
        ls_means = []
        ps_means = []
        for _ in range(max(samples, 2)):
            tick = self.step_read()
            values.append(tick["gyro_rad"])
            ls_means.append(float(np.mean(tick["ls_raw"])))
            ps_means.append(float(np.mean(tick["ps_raw"])))
        raw = np.asarray(values, dtype=float)
        self.gyro_bias = raw.mean(axis=0)
        # Reset the filtered rotation estimate to zero after calibration.
        self.prev_gyro_corrected = np.zeros(3, dtype=float)
        return {
            "samples": int(len(values)),
            "gyro_bias_rad_s": [float(v) for v in self.gyro_bias],
            "gyro_bias_std_rad_s": [float(v) for v in raw.std(axis=0)],
            "light_reference_mean": float(np.mean(ls_means)),
            "light_reference_std": float(np.std(ls_means)),
            "ps_baseline_mean": float(np.mean(ps_means)),
        }

    def teleport_robot(self, x: float, y: float, theta: float) -> None:
        """Supervisor teleport used only between episodes (not for control)."""
        self.stop_now()
        for _ in range(2):
            self.step_read()
        self._translation_field.setSFVec3f([float(x), float(y), 0.0])
        self._rotation_field.setSFRotation([0.0, 0.0, 1.0, float(theta)])
        self.self_node.resetPhysics()
        self.odom_tracking = False
        for _ in range(self.teleport_settle_steps):
            self.step_read()

    def start_odometry_tracking(self, x: float, y: float, theta: float) -> None:
        """Zero odometry at the known episode start after teleport has settled."""
        if self.last_tick is None:
            raise RuntimeError("Cannot start odometry before reading the first tick")
        self.odom_x = float(x)
        self.odom_y = float(y)
        self.odom_theta = float(theta)
        self.odom_theta_enc = 0.0
        self.prev_enc_l = self.last_tick["enc_left_rad"]
        self.prev_enc_r = self.last_tick["enc_right_rad"]
        self.prev_gyro_corrected = np.asarray(self.last_tick["gyro_rad"], dtype=float).copy()
        self.enc_l_raw_speed = 0.0
        self.enc_r_raw_speed = 0.0
        self.enc_l_filt_speed = 0.0
        self.enc_r_filt_speed = 0.0
        self.odom_tracking = True
        # Keep the cached last tick consistent for the initial observation.
        self.last_tick["odom_x"] = float(x)
        self.last_tick["odom_y"] = float(y)
        self.last_tick["odom_theta"] = float(theta)
        self.last_tick["odom_theta_enc"] = 0.0

    def world_state(self) -> dict:
        """Latest toe/odometry/ground-truth summary."""
        if self.last_tick is None:
            raise RuntimeError("No sensor tick has been read yet")
        t = self.last_tick
        return {
            "odom_x": t["odom_x"],
            "odom_y": t["odom_y"],
            "odom_theta": t["odom_theta"],
            "gt_x": t["gt_x"],
            "gt_y": t["gt_y"],
            "gt_theta": t["gt_theta"],
            "sim_time_s": t["sim_time_s"],
        }
