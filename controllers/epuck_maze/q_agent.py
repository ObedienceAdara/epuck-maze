"""Tabular Q-learning agent with experience replay (no neural networks).

State (discrete, sensor-derived):
    (cell_x, cell_y, heading, vision_band, light_band, side_context)

* cell_x/cell_y/heading come from wheel-encoder + gyro odometry (never from
  the Supervisor ground-truth pose).
* vision_band comes from the camera: 2 = green goal pad visible, 0 = dark
  view, 1 = normal view.
* light_band comes from the mean of the 8 light sensors relative to the light
  reference measured at the start pose.
* side_context is a 2-bit flag describing whether the left / right side
  proximity sensors currently detect a nearby wall.

Actions are the four macro actions F / L / R / B implemented in navigation.py.
The Q-table is a dictionary of state -> 4 Q-values. Learning is standard
tabular Q-learning, accelerated with an experience-replay buffer and a short
backward sweep at the end of each episode. Every update is still a tabular
one-step Q-learning update; no function approximation is used anywhere.
"""

from __future__ import annotations

import math
import os
from collections import deque

import numpy as np

from maze_config import ACTIONS


class QLearningAgent:
    def __init__(self, cfg: dict, rng: np.random.Generator, logger=None):
        self.cfg = cfg
        self.qcfg = cfg["qlearning"]
        self.rng = rng
        self.log = logger or (lambda *a, **k: None)

        self.gamma = float(self.qcfg["gamma"])
        self.alpha_start = float(self.qcfg["alpha_start"])
        self.alpha_end = float(self.qcfg["alpha_end"])
        self.epsilon_start = float(self.qcfg["epsilon_start"])
        self.epsilon_end = float(self.qcfg["epsilon_end"])
        self.epsilon_decay_episodes = max(1, int(self.qcfg["epsilon_decay_episodes"]))
        self.q_init = float(self.qcfg.get("q_init", 0.0))

        self.replay_capacity = int(self.qcfg.get("replay_capacity", 4000))
        self.replay_batch_size = int(self.qcfg.get("replay_batch_size", 4))
        self.replay_updates_per_step = int(self.qcfg.get("replay_updates_per_step", 6))
        self.terminal_replay_passes = int(self.qcfg.get("terminal_replay_passes", 2))
        # Minimum number of real visits before a context-conditioned Q-row is
        # trusted on its own. Under-visited rows (e.g. a pose seen once with an
        # unusual near-wall side_context bit) borrow strength from the
        # well-visited contexts of the same (cell_x, cell_y, heading) pose for
        # both greedy action selection and TD bootstrapping.
        self.context_min_visits = int(self.qcfg.get("context_min_visits", 5))

        self.q: dict[tuple, np.ndarray] = {}
        self.state_visits: dict[tuple, int] = {}
        self.state_updates: dict[tuple, int] = {}
        self.replay: deque = deque(maxlen=self.replay_capacity)
        self.episode_buffer: list[tuple] = []
        self.total_updates = 0
        self.fallback_lookups = 0
        self.bootstrap_backoffs = 0

    # ------------------------------------------------------------------
    # Schedules
    # ------------------------------------------------------------------
    def epsilon_for_episode(self, episode_index: int) -> float:
        frac = min(1.0, max(0.0, episode_index / float(self.epsilon_decay_episodes)))
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def alpha_for_episode(self, episode_index: int, total_episodes: int) -> float:
        if total_episodes <= 1:
            return self.alpha_start
        frac = min(1.0, max(0.0, episode_index / float(total_episodes - 1)))
        return self.alpha_start + frac * (self.alpha_end - self.alpha_start)

    # ------------------------------------------------------------------
    # Q-table access
    # ------------------------------------------------------------------
    def row(self, state: tuple) -> np.ndarray:
        q = self.q.get(state)
        if q is None:
            q = np.full(len(ACTIONS), self.q_init, dtype=np.float64)
            self.q[state] = q
        return q

    def peek(self, state: tuple) -> np.ndarray:
        q = self.q.get(state)
        if q is None:
            return np.full(len(ACTIONS), self.q_init, dtype=np.float64)
        return q

    def q_values(self, state: tuple) -> list[float]:
        return [float(v) for v in self.peek(state)]

    def _effective_q(self, state: tuple) -> tuple[np.ndarray, bool]:
        """Q-row used for decisions and bootstrapping, with pose-level backoff.

        A context-conditioned state that has been visited at least
        ``context_min_visits`` times is trusted as-is (plain tabular row).
        Otherwise its row is shrunk toward the visit-weighted mean of the
        well-visited rows at the same (cell_x, cell_y, heading) pose:
            q_eff = w * q_own + (1 - w) * q_pose,  w = n / (n + k)
        with k = context_min_visits. If the pose has no well-visited row yet,
        every row of the pose is used as the prior. Returns (q_eff, backed_off).
        """
        k = self.context_min_visits
        n = int(self.state_visits.get(state, 0))
        own = self.q.get(state)
        if own is not None and n >= k:
            return own, False
        reliable_rows: list[np.ndarray] = []
        reliable_weights: list[float] = []
        other_rows: list[np.ndarray] = []
        other_weights: list[float] = []
        pose = state[:3]
        for key, qrow in self.q.items():
            if key == state or key[0] != pose[0] or key[1] != pose[1] or key[2] != pose[2]:
                continue
            visits = max(1, int(self.state_visits.get(key, 0)))
            other_rows.append(qrow)
            other_weights.append(float(visits))
            if visits >= k:
                reliable_rows.append(qrow)
                reliable_weights.append(float(visits))
        rows, weights = ((reliable_rows, reliable_weights) if reliable_rows
                         else (other_rows, other_weights))
        if not rows:
            return (own if own is not None else self.peek(state)), False
        prior = np.average(np.asarray(rows), axis=0, weights=np.asarray(weights, dtype=float))
        if own is None:
            return prior, True
        w = n / float(n + k)
        return w * own + (1.0 - w) * prior, True

    def greedy_action(self, state: tuple, use_fallback: bool = True) -> int:
        """Greedy action from the effective Q-row (see ``_effective_q``)."""
        if use_fallback:
            q, backed_off = self._effective_q(state)
            if backed_off:
                self.fallback_lookups += 1
        else:
            q = self.peek(state)
        best = float(q.max())
        ties = np.flatnonzero(q >= best - 1e-12)
        if len(ties) == 1:
            return int(ties[0])
        return int(self.rng.choice(ties))

    def select_action(self, state: tuple, epsilon: float) -> tuple[int, bool]:
        """Epsilon-greedy action selection. Returns (action, was_greedy)."""
        self.state_visits[state] = self.state_visits.get(state, 0) + 1
        if epsilon > 0.0 and self.rng.random() < epsilon:
            return int(self.rng.integers(len(ACTIONS))), False
        return self.greedy_action(state), True

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------
    def _apply_update(self, s: tuple, a: int, r: float, s2: tuple | None,
                      terminal: bool, alpha: float) -> dict:
        q = self.row(s)
        before = float(q[a])
        if terminal:
            next_max = 0.0
        else:
            s2_eff, backed_off = self._effective_q(s2)
            if backed_off:
                self.bootstrap_backoffs += 1
            next_max = float(s2_eff.max())
        target = r + self.gamma * next_max
        td = target - before
        q[a] = before + alpha * td
        self.total_updates += 1
        self.state_updates[s] = self.state_updates.get(s, 0) + 1
        return {
            "q_before": before,
            "target": target,
            "td_error": td,
            "q_after": float(q[a]),
            "next_max": next_max,
        }

    def learn(self, s: tuple, a: int, r: float, s2: tuple | None, terminal: bool,
              alpha: float, replay: bool = True, end_episode: bool = False) -> dict:
        """Real transition update + replay updates from the buffer.

        ``terminal`` is True only when the task truly ends (goal reached) and
        the bootstrap value is zero. ``end_episode`` additionally triggers the
        backward sweep over this episode's transitions (also used for timeouts).
        """
        info = self._apply_update(s, a, r, s2, terminal, alpha)
        info["replay_updates"] = 0
        info["replay_td_abs_mean"] = 0.0
        info["terminal_sweeps"] = 0
        if not replay:
            return info

        transition = (s, a, float(r), s2, bool(terminal))
        self.replay.append(transition)
        self.episode_buffer.append(transition)

        replay_td = []
        if self.replay_updates_per_step > 0 and len(self.replay) >= self.replay_batch_size:
            n = len(self.replay)
            for _ in range(self.replay_updates_per_step):
                idxs = self.rng.integers(0, n, size=self.replay_batch_size)
                for idx in idxs:
                    rs, ra, rr, rs2, rterm = self.replay[int(idx)]
                    upd = self._apply_update(rs, ra, rr, rs2, rterm, alpha)
                    replay_td.append(abs(upd["td_error"]))
        info["replay_updates"] = len(replay_td)
        if replay_td:
            info["replay_td_abs_mean"] = float(np.mean(replay_td))

        # At the end of an episode, sweep backward over this episode's
        # transitions so the terminal (or timeout) value propagates quickly
        # through the visited trajectory. Still one-step tabular Q-learning.
        if end_episode and self.terminal_replay_passes > 0:
            terminal_td = []
            for _ in range(self.terminal_replay_passes):
                for ts, ta, tr, ts2, tterminal in reversed(self.episode_buffer):
                    upd = self._apply_update(ts, ta, tr, ts2, tterminal, alpha)
                    terminal_td.append(abs(upd["td_error"]))
            info["terminal_sweeps"] = len(terminal_td)
            if terminal_td:
                info["replay_td_abs_mean"] = float(
                    max(info["replay_td_abs_mean"], float(np.mean(terminal_td)))
                )
        if end_episode:
            self.episode_buffer = []
        return info

    # ------------------------------------------------------------------
    # Persistence / export
    # ------------------------------------------------------------------
    def _sorted_keys(self):
        return sorted(self.q.keys())

    def save(self, npz_path: str, csv_path: str | None = None) -> dict:
        keys = self._sorted_keys()
        n = len(keys)
        states = np.zeros((n, 6), dtype=np.int32)
        qvals = np.zeros((n, 4), dtype=np.float64)
        visits = np.zeros(n, dtype=np.int64)
        updates = np.zeros(n, dtype=np.int64)
        for i, key in enumerate(keys):
            states[i] = key
            qvals[i] = self.q[key]
            visits[i] = self.state_visits.get(key, 0)
            updates[i] = self.state_updates.get(key, 0)
        os.makedirs(os.path.dirname(npz_path), exist_ok=True)
        np.savez(
            npz_path,
            states=states,
            q_values=qvals,
            state_visits=visits,
            state_updates=updates,
            gamma=np.float64(self.gamma),
            alpha_start=np.float64(self.alpha_start),
            alpha_end=np.float64(self.alpha_end),
        )
        if csv_path:
            with open(csv_path, "w", encoding="utf-8", newline="") as handle:
                header = (
                    "state_id,cell_x,cell_y,heading,vision_band,light_band,"
                    "side_context,state_visits,state_updates,"
                    "q_forward,q_left,q_right,q_back,best_action,best_q,margin"
                )
                handle.write(header + "\n")
                for i, key in enumerate(keys):
                    q = qvals[i]
                    order = np.argsort(-q, kind="stable")
                    best = int(order[0])
                    margin = float(q[order[0]] - q[order[1]]) if len(q) > 1 else 0.0
                    handle.write(
                        f"{i},{key[0]},{key[1]},{key[2]},{key[3]},{key[4]},{key[5]},"
                        f"{int(visits[i])},{int(updates[i])},"
                        f"{q[0]:.6f},{q[1]:.6f},{q[2]:.6f},{q[3]:.6f},"
                        f"{ACTIONS[best]},{q[best]:.6f},{margin:.6f}\n"
                    )
        return {"n_states": n, "total_updates": int(self.total_updates)}

    def load(self, npz_path: str) -> dict:
        data = np.load(npz_path)
        states = data["states"]
        qvals = data["q_values"]
        visits = data["state_visits"] if "state_visits" in data else np.zeros(len(states), dtype=np.int64)
        updates = data["state_updates"] if "state_updates" in data else np.zeros(len(states), dtype=np.int64)
        self.q = {}
        self.state_visits = {}
        self.state_updates = {}
        for i in range(len(states)):
            key = tuple(int(v) for v in states[i])
            self.q[key] = np.asarray(qvals[i], dtype=np.float64).copy()
            self.state_visits[key] = int(visits[i])
            self.state_updates[key] = int(updates[i])
        return {"n_states": len(states)}

    def export_csv(self, csv_path: str) -> None:
        keys = self._sorted_keys()
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", encoding="utf-8", newline="") as handle:
            handle.write(
                "state_id,cell_x,cell_y,heading,vision_band,light_band,"
                "side_context,state_visits,state_updates,"
                "q_forward,q_left,q_right,q_back,best_action,best_q,margin\n"
            )
            for i, key in enumerate(keys):
                q = self.q[key]
                order = np.argsort(-q, kind="stable")
                best = int(order[0])
                margin = float(q[order[0]] - q[order[1]])
                handle.write(
                    f"{i},{key[0]},{key[1]},{key[2]},{key[3]},{key[4]},{key[5]},"
                    f"{self.state_visits.get(key, 0)},{self.state_updates.get(key, 0)},"
                    f"{q[0]:.6f},{q[1]:.6f},{q[2]:.6f},{q[3]:.6f},"
                    f"{ACTIONS[best]},{q[best]:.6f},{margin:.6f}\n"
                )


# ----------------------------------------------------------------------
# State derivation from odometry + sensors (shared by controller and tools)
# ----------------------------------------------------------------------
def wrap_heading(theta: float) -> int:
    return int(round(theta / (math.pi / 2.0))) % 4


def odom_cell(x: float, y: float, cfg: dict) -> tuple[int, int]:
    """Clamp a world position to the configured grid cell (odometry cell)."""
    maze = cfg["maze"]
    pitch = float(maze.get("cell_pitch", maze.get("pitch", 0.34)))
    sx, sy = float(maze["start_xy"][0]), float(maze["start_xy"][1])
    cells_x = int(maze.get("cells_x", maze.get("cells", 6)))
    cells_y = int(maze.get("cells_y", maze.get("cells", cells_x)))
    cx = int(round((x - sx) / pitch))
    cy = int(round((y - sy) / pitch))
    return max(0, min(cells_x - 1, cx)), max(0, min(cells_y - 1, cy))


def _blocked_cells(cfg: dict) -> set[tuple[int, int]]:
    raw = cfg["maze"].get("blocked_cells") or ()
    out: set[tuple[int, int]] = set()
    for item in raw:
        try:
            out.add((int(item[0]), int(item[1])))
        except (TypeError, ValueError, IndexError):
            continue
    return out


def state_cell(x: float, y: float, cfg: dict) -> tuple[int, int]:
    """Odometry cell used in the Q-state; never a blocked pillar cell.

    A pillar cell is physically inaccessible; if odometry drift ever rounds
    into one, snap to the nearest accessible cell (deterministic tie-break by
    Manhattan distance, then y, then x).
    """
    cx, cy = odom_cell(x, y, cfg)
    blocked = _blocked_cells(cfg)
    if (cx, cy) not in blocked:
        return cx, cy
    maze = cfg["maze"]
    cells_x = int(maze.get("cells_x", maze.get("cells", 6)))
    cells_y = int(maze.get("cells_y", maze.get("cells", cells_x)))
    candidates = [
        (abs(bx - cx) + abs(by - cy), by, bx)
        for by in range(cells_y)
        for bx in range(cells_x)
        if (bx, by) not in blocked
    ]
    if not candidates:
        return cx, cy
    _, by, bx = min(candidates)
    return bx, by


def linear_to_heading(theta_deg: float) -> int:
    """Convert a compass-like angle (0=east, 90=north) to discrete heading."""
    return wrap_heading(math.radians(theta_deg))


def light_band(ls_mean: float, light_reference: float, thresholds) -> int:
    if light_reference <= 1e-6:
        return 1
    ratio = float(ls_mean) / float(light_reference)
    if ratio < float(thresholds[0]):
        return 0
    if ratio < float(thresholds[1]):
        return 1
    return 2


def vision_band(cam_features: dict, cfg: dict) -> int:
    """Camera context band: 2 = green goal pad visible, 0 = dark, 1 = normal.

    The camera frame is refreshed at every decision boundary (settle_steps is
    a multiple of camera_period_steps), so the per-pose brightness is stable
    and a plain threshold in the gap between the dark (~25-39) and normal
    (~51-120) brightness clusters classifies each pose deterministically.
    """
    if int(cam_features.get("cam_goal_visible", 0)):
        return 2
    thr = float(cfg["sensors"]["vision_dark_brightness"])
    b = float(cam_features.get("cam_brightness", 0.0))
    return 0 if b < thr else 1


def side_context(left_max: float, right_max: float, cfg: dict) -> tuple[int, int]:
    """Left/right near-wall event flags from ps5/ps6 (left) and ps1/ps2 (right).

    In the 0.30 m maze corridor the side IR pair sits out of range while the
    robot is centred (baseline ~69 raw, noise ~3 raw), so a reading above
    ``ps_side_context_raw`` (82 raw) means the robot came genuinely close to a
    lateral wall during the macro step (e.g. drift, corner cutting, back-off
    after a bump). The runner passes the maximum side reading observed during
    the step; a decision boundary without motion history falls back to the
    instantaneous side readings.
    """
    s = cfg["sensors"]
    thr = float(s["ps_side_context_raw"])
    left = int(float(left_max) > thr)
    right = int(float(right_max) > thr)
    return left, right


def build_state(tick: dict, cfg: dict, light_reference: float,
                side_max: tuple[float, float] | None = None) -> tuple:
    """Discrete Q-state (cx, cy, heading, vision_band, light_band, side_ctx)."""
    cx, cy = state_cell(float(tick["odom_x"]), float(tick["odom_y"]), cfg)
    heading = wrap_heading(float(tick["odom_theta"]))
    vb = vision_band(tick, cfg)
    ls_mean = float(np.mean(tick["ls_raw"]))
    lb = light_band(ls_mean, light_reference, cfg["sensors"]["light_band_thresholds"])
    if side_max is None:
        ps_raw = tick["ps_raw"]
        left_max = max(float(ps_raw[5]), float(ps_raw[6]))
        right_max = max(float(ps_raw[1]), float(ps_raw[2]))
    else:
        left_max, right_max = float(side_max[0]), float(side_max[1])
    left, right = side_context(left_max, right_max, cfg)
    side = left | (right << 1)
    return (cx, cy, heading, vb, lb, side)


def state_to_dict(state: tuple) -> dict:
    return {
        "state_cx": int(state[0]),
        "state_cy": int(state[1]),
        "state_h": int(state[2]),
        "vision_band": int(state[3]),
        "light_band": int(state[4]),
        "side_context": int(state[5]),
    }
