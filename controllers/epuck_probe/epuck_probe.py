"""Temporary sensor / physics probe for the e-puck maze project."""
import os
import time

import numpy as np
from controller import Supervisor

OUT = r"C:\Users\HP\AppData\Local\Temp\opencode\probe"
os.makedirs(OUT, exist_ok=True)
import sys
LOG = os.path.join(OUT, "probe_log.txt")
_logf = open(LOG, "w", buffering=1)
sys.stdout = _logf
sys.stderr = _logf


def camera_features(camera, width, height):
    raw = camera.getImage()
    img = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
    # Webots BGRA -> RGB
    rgb = img[:, :, [2, 1, 0]].astype(np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    green = (g > 1.25 * r + 8) & (g > 1.25 * b + 8) & (g > 50)
    blue = (b > 1.25 * r + 8) & (b > 1.10 * g + 8) & (b > 50)
    return {
        "mean_r": float(r.mean()), "mean_g": float(g.mean()), "mean_b": float(b.mean()),
        "green_px": int(green.sum()), "blue_px": int(blue.sum()),
        "green_frac": float(green.mean()), "blue_frac": float(blue.mean()),
        "max_g_minus_r": float((g - r).max()),
    }


def main():
    robot = Supervisor()
    dt = int(robot.getBasicTimeStep())
    print("basic timestep", dt, "robot time", robot.getTime(), flush=True)
    names = [f"ps{i}" for i in range(8)] + [f"ls{i}" for i in range(8)]
    dev = {n: robot.getDevice(n) for n in names}
    for d in dev.values():
        d.enable(dt)
    acc = robot.getDevice("accelerometer"); acc.enable(dt)
    gyro = robot.getDevice("gyro"); gyro.enable(dt)
    cam = robot.getDevice("camera"); cam.enable(dt)
    w, h = cam.getWidth(), cam.getHeight()
    lw = robot.getDevice("left wheel sensor"); lw.enable(dt)
    rw = robot.getDevice("right wheel sensor"); rw.enable(dt)
    lm = robot.getDevice("left wheel motor"); rm = robot.getDevice("right wheel motor")
    lm.setPosition(float("inf")); rm.setPosition(float("inf"))
    lm.setVelocity(0.0); rm.setVelocity(0.0)
    me = robot.getSelf()
    print("self type", me.getTypeName(), "def", me.getDef(), flush=True)
    tf = me.getField("translation"); rf = me.getField("rotation")

    def step():
        return robot.step(dt)

    def teleport(x, y, theta):
        lm.setVelocity(0.0); rm.setVelocity(0.0)
        tf.setSFVec3f([x, y, 0.0])
        rf.setSFRotation([0.0, 0.0, 1.0, theta])
        me.resetPhysics()
        for _ in range(4):
            step()

    step(); step()
    print("initial pos", me.getPosition(), "ori", me.getOrientation(), flush=True)
    print("ps raw", {n: round(dev[n].getValue(), 1) for n in names[:8]}, flush=True)
    print("ls raw", {n: round(dev[n].getValue(), 1) for n in names[8:]}, flush=True)
    print("accel", acc.getValues(), "gyro", gyro.getValues(), flush=True)
    print("encoders", lw.getValue(), rw.getValue(), "cam", w, h, flush=True)
    print("cam features start", camera_features(cam, w, h), flush=True)
    cam.saveImage(os.path.join(OUT, "cam_start.png"), 90)

    # Camera at adjacent-to-goal cell facing north, then goal cell.
    goal_x, goal_y = 0.85, 0.85
    for tag, cx, cy, th in [
        ("cell_5_4_north", 0.85, 0.51, np.pi / 2),
        ("cell_4_5_east", 0.51, 0.85, 0.0),
        ("goal_north", 0.85, 0.85, np.pi / 2),
        ("goal_east", 0.85, 0.85, 0.0),
        ("start_east", -0.85, -0.85, 0.0),
        ("start_north", -0.85, -0.85, np.pi / 2),
    ]:
        teleport(cx, cy, th)
        print("at", tag, "pos", [round(v, 3) for v in me.getPosition()], "cam", camera_features(cam, w, h), flush=True)
        cam.saveImage(os.path.join(OUT, f"cam_{tag}.png"), 90)

    # IR calibration: start at cell (0,0) facing north into the wall, inch forward.
    teleport(-0.85, -0.85, np.pi / 2)
    lm.setVelocity(0.0); rm.setVelocity(0.0)
    print("IR approach: front wall is at y=-0.68; cell center y=-0.85", flush=True)
    for k in range(120):
        # ~0.092 m/s
        lm.setVelocity(4.6); rm.setVelocity(4.6)
        step()
        y = me.getPosition()[1]
        ps = [dev[f"ps{i}"].getValue() for i in range(8)]
        if k % 5 == 0 or max(ps[0], ps[7]) > 90 or k > 70:
            print(f"k={k:03d} y={y:+.4f} gap_to_wall={(-0.68-y-0.037):.4f} front=({ps[0]:.0f},{ps7 if False else ps[7]:.0f}) all={[round(v) for v in ps]}", flush=True)
        if max(ps[0], ps[7]) > 3000:
            print("HIT at k", k, flush=True)
            break
    lm.setVelocity(0.0); rm.setVelocity(0.0)
    for _ in range(5):
        step()
    print("after stop pos", [round(v, 4) for v in me.getPosition()], "rot", [round(v, 3) for v in me.getOrientation()], flush=True)

    # Gyro test: spin left for ~1 s at w=1.5 rad/s, read gyro and encoders.
    teleport(-0.85, -0.85, 0.0)
    z0 = lw.getValue(); zr0 = rw.getValue()
    gyro_z = []
    times = []
    for k in range(40):
        lm.setVelocity(-1.5 * 0.052 / (2 * 0.0201)); rm.setVelocity(1.5 * 0.052 / (2 * 0.0201))
        step()
        gyro_z.append(gyro.getValues()[2]); times.append(robot.getTime())
        if k % 8 == 0:
            print(f"spin k={k} gyro={np.round(gyro.getValues(), 4).tolist()} enc_d=({lw.getValue()-z0:.3f},{rw.getValue()-zr0:.3f})", flush=True)
    lm.setVelocity(0.0); rm.setVelocity(0.0)
    for _ in range(2):
        step()
    print("after spin ori", [round(v, 4) for v in me.getOrientation()], "pos", [round(v, 4) for v in me.getPosition()], flush=True)
    print("gyro z mean", float(np.mean(gyro_z)), "trapz", float(np.trapezoid(gyro_z, times)), flush=True)

    # Throughput: camera enabled at 32 ms vs 128 ms vs camera disabled.
    t0 = time.time()
    for _ in range(100):
        step()
    wall = time.time() - t0
    print(f"throughput camera 32ms: 100 steps, sim {100*dt/1000:.2f}s, wall {wall:.2f}s, rtf {100*dt/1000/max(wall,1e-9):.1f}", flush=True)
    cam.disable(); cam.enable(4 * dt)
    for _ in range(4):
        step()
    t0 = time.time()
    for _ in range(200):
        step()
    wall = time.time() - t0
    print(f"throughput camera 128ms: 200 steps, sim {200*dt/1000:.2f}s, wall {wall:.2f}s, rtf {200*dt/1000/max(wall,1e-9):.1f}", flush=True)
    cam.disable()
    t0 = time.time()
    for _ in range(200):
        step()
    wall = time.time() - t0
    print(f"throughput camera off: 200 steps, sim {200*dt/1000:.2f}s, wall {wall:.2f}s, rtf {200*dt/1000/max(wall,1e-9):.1f}", flush=True)
    print("PROBE_DONE", flush=True)
    robot.simulationQuit(0)


if __name__ == "__main__":
    main()
