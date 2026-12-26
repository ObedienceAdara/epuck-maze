#!/usr/bin/env python
"""Post-run analysis for the e-puck maze Q-learning project.

Reads CSV/JSON artifacts produced by the Webots controller and writes plots
(``report/plots``), a machine-readable ``report/metrics.json`` and a
``report/summary.md``. Everything plotted comes from the recorded run data.

Usage (from the project root, with the regular Python environment):
    python tools/analyze_run.py
    python tools/analyze_run.py --train data/runs/train_qlearning --eval data/runs/eval_demo --out report
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONTROLLER_DIR = PROJECT_ROOT / "controllers" / "epuck_maze"
if str(CONTROLLER_DIR) not in sys.path:
    sys.path.insert(0, str(CONTROLLER_DIR))

from world_geometry import (  # noqa: E402
    DEFAULT_WORLD_REL,
    geometry_from_run,
    load_world_geometry,
)

WORLD_PATH = PROJECT_ROOT / DEFAULT_WORLD_REL

ACTION_NAMES = {0: "F", 1: "L", 2: "R", 3: "B"}
ACTION_LONG = {"F": "forward", "L": "left", "R": "right", "B": "back"}
HEADING_NAMES = {0: "East", 1: "North", 2: "West", 3: "South"}
ACTION_COLORS = {"F": "#2b8cbe", "L": "#7b3294", "R": "#e08214", "B": "#b2182b"}

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 140,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})


# ----------------------------------------------------------------------
# World / maze geometry
# ----------------------------------------------------------------------
def _normalize_geom(geom: dict) -> dict:
    geom = dict(geom)
    geom.setdefault("pitch", geom.get("cell_pitch", 0.34))
    geom.setdefault("cell_pitch", geom.get("pitch", 0.34))
    geom.setdefault("cells_x", geom.get("cells", 6))
    geom.setdefault("cells_y", geom.get("cells", geom.get("cells_x", 6)))
    geom.setdefault("cells", geom.get("cells_x", 6))
    geom.setdefault("dt_ms", geom.get("basic_time_step_ms", 32))
    geom.setdefault("blocked_cells", [])
    if "accessible_cells" not in geom:
        geom["accessible_cells"] = int(geom["cells_x"]) * int(geom["cells_y"]) - len(geom["blocked_cells"])
    return geom


def grid_dims(geom: dict) -> tuple[int, int]:
    nx = int(geom.get("cells_x", geom.get("cells", 6)))
    ny = int(geom.get("cells_y", geom.get("cells", nx)))
    return nx, ny


def parse_world(world_path: Path) -> dict:
    """Load world geometry from any generated ``.wbt`` maze world."""
    return _normalize_geom(load_world_geometry(Path(world_path), PROJECT_ROOT))


def geom_for_run(run_dir: Path, explicit_world: str | None = None) -> dict:
    """Resolve the world geometry recorded by a run (or an explicit override)."""
    return _normalize_geom(geometry_from_run(run_dir, PROJECT_ROOT, explicit_world))


def cell_center(cx: float, cy: float, geom: dict) -> tuple[float, float]:
    ox, oy = geom.get("grid_origin_xy", geom["start_xy"])
    p = float(geom.get("cell_pitch", geom.get("pitch", 0.34)))
    return float(ox) + p * cx, float(oy) + p * cy


def world_to_cell(x: float, y: float, geom: dict) -> tuple[int, int]:
    ox, oy = geom.get("grid_origin_xy", geom["start_xy"])
    p = float(geom.get("cell_pitch", geom.get("pitch", 0.34)))
    nx, ny = grid_dims(geom)
    cx = int(round((x - float(ox)) / p))
    cy = int(round((y - float(oy)) / p))
    return max(0, min(nx - 1, cx)), max(0, min(ny - 1, cy))


def wall_sets(geom: dict):
    V, H = set(), set()
    for w in geom["walls"]:
        if w["kind"] == "v":
            V.add((w["a"], w["b"]))
        else:
            H.add((w["a"], w["b"]))
    return V, H


def blocked(cell, d, V, H, nx=6, ny=None, blocked_cells=()):
    if ny is None:
        ny = nx
    cx, cy = cell
    if (cx, cy) in blocked_cells:
        return True
    if d == 0:
        return (cx + 1, cy) in V or cx == nx - 1
    if d == 2:
        return (cx, cy) in V or cx == 0
    if d == 1:
        return (cx, cy + 1) in H or cy == ny - 1
    if d == 3:
        return (cx, cy) in H or cy == 0
    return True


def shortest_plan(geom: dict) -> dict:
    sp = geom.get("shortest_plan")
    if sp:
        moves = [
            ((int(m[0][0]), int(m[0][1])), int(m[1]), (int(m[2][0]), int(m[2][1])))
            for m in sp.get("moves", [])
        ]
        out = {
            "moves": moves,
            "forward_moves": int(sp["forward_moves"]),
            "turn_steps": int(sp["turn_steps"]),
            "macro_steps": int(sp["macro_steps"]),
        }
        for key in ("actions", "route_cells", "final_heading"):
            if key in sp:
                out[key] = sp[key]
        return out
    V, H = wall_sets(geom)
    nx, ny = grid_dims(geom)
    blocked_set = {tuple(int(v) for v in c) for c in geom.get("blocked_cells", [])}
    start = tuple(int(v) for v in geom.get("start_cell", [0, 0]))
    goal = tuple(int(v) for v in geom["goal_cell"])
    prev = {start: (None, None)}
    q = deque([start])
    while q:
        c = q.popleft()
        if c == goal:
            break
        for d in range(4):
            if blocked(c, d, V, H, nx, ny, blocked_set):
                continue
            nxt = [(c[0] + 1, c[1]), (c[0], c[1] + 1), (c[0] - 1, c[1]), (c[0], c[1] - 1)][d]
            if nxt not in prev:
                prev[nxt] = (c, d)
                q.append(nxt)
    if goal not in prev:
        return {"moves": [], "forward_moves": 0, "turn_steps": 0, "macro_steps": 0}
    cells = []
    c = goal
    while prev[c][0] is not None:
        pc, d = prev[c]
        cells.append((pc, d, c))
        c = pc
    cells.reverse()
    heading = 0
    turns = 0
    for _, d, _ in cells:
        diff = (d - heading) % 4
        turns += min(diff, 4 - diff)
        heading = d
    return {"moves": cells, "forward_moves": len(cells), "turn_steps": turns, "macro_steps": len(cells) + turns}


def draw_maze(ax, geom: dict, labels: bool = True, title: str | None = None):
    th = float(geom.get("thickness", 0.04))
    p = float(geom.get("cell_pitch", geom.get("pitch", 0.34)))
    nx, ny = grid_dims(geom)
    # Blocked pillar cells (e.g. 9 x 9 rooms world).
    for cell in geom.get("blocked_cells", []):
        bx, by = float(cell[0]), float(cell[1])
        x, y = cell_center(bx, by, geom)
        ax.add_patch(Rectangle((x - p / 2.0, y - p / 2.0), p, p, facecolor="#3b3b3b",
                               edgecolor="#14212e", linewidth=0.4, alpha=0.85, zorder=3))
    for w in geom["walls"]:
        if w["kind"] == "v":
            ax.add_patch(Rectangle((w["x"] - th / 2, w["y"] - p / 2), th, p,
                                   facecolor="#22364a", edgecolor="#14212e", linewidth=0.5, zorder=3))
        else:
            ax.add_patch(Rectangle((w["x"] - p / 2, w["y"] - th / 2), p, th,
                                   facecolor="#22364a", edgecolor="#14212e", linewidth=0.5, zorder=3))
    # outer arena boundary
    ax.add_patch(Rectangle((geom["x_min"] - th / 2, geom["y_min"] - th / 2),
                           geom["x_max"] - geom["x_min"] + th, geom["y_max"] - geom["y_min"] + th,
                           fill=False, edgecolor="#22364a", linewidth=3, zorder=3))
    sx, sy = cell_center(0, 0, geom)
    gx, gy = cell_center(*geom["goal_cell"], geom)
    ax.add_patch(plt.Circle((sx, sy), 0.085, facecolor="#1f6fd0", alpha=0.35, edgecolor="#1f6fd0", zorder=2))
    ax.add_patch(plt.Circle((gx, gy), 0.085, facecolor="#22a04a", alpha=0.45, edgecolor="#16803a", zorder=2))
    ax.text(sx, sy, "START", ha="center", va="center", fontsize=6.5, color="#0b3d78", weight="bold", zorder=5)
    ax.text(gx, gy, "GOAL", ha="center", va="center", fontsize=6.5, color="#0a5226", weight="bold", zorder=5)
    if labels:
        for cy in range(ny):
            for cx in range(nx):
                x, y = cell_center(cx, cy, geom)
                ax.text(x - p / 2 + 0.012, y - p / 2 + 0.008, f"{cx},{cy}",
                        fontsize=5 if max(nx, ny) <= 8 else 4, color="#8a8a8a", alpha=0.8, zorder=4)
    ax.set_xlim(geom["x_min"] - 0.06, geom["x_max"] + 0.06)
    ax.set_ylim(geom["y_min"] - 0.06, geom["y_max"] + 0.06)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    if title:
        ax.set_title(title)


def shade_actions(ax, transitions: pd.DataFrame, alpha: float = 0.12):
    for _, row in transitions.iterrows():
        name = row.get("action_name", "F")
        ax.axvspan(row["start_time_s"], row["end_time_s"], color=ACTION_COLORS.get(name, "#999999"),
                   alpha=alpha, linewidth=0)


def action_legend_handles():
    from matplotlib.patches import Patch
    return [Patch(facecolor=ACTION_COLORS[a], label=f"{a} = {ACTION_LONG[a]}") for a in ("F", "L", "R", "B")]


# ----------------------------------------------------------------------
# Training plots
# ----------------------------------------------------------------------
def plot_training(metrics: dict, out_dir: Path) -> list[str]:
    paths = []
    ep_path = metrics["train_episodes_path"]
    ep = pd.read_csv(ep_path)
    tr = pd.read_csv(metrics["train_transitions_path"])
    train = ep[ep["episode_phase"] == "train"].copy().reset_index(drop=True)
    if train.empty:
        return paths
    x = train["episode"].to_numpy()

    # 1. Learning curve
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.plot(x, train["total_reward"], color="#9ecae1", marker="o", ms=3.5, lw=1.0, label="episode reward")
    roll = train["total_reward"].rolling(5, min_periods=1).mean()
    ax.plot(x, roll, color="#08519c", lw=2.2, label="5-episode moving average")
    succ = train["success_gt"].astype(int) == 1
    ax.scatter(x[succ], train.loc[succ, "total_reward"], marker="*", s=95, color="#1a9850",
               edgecolor="#0b4f27", zorder=5, label="goal reached (ground truth)")
    ax.set_xlabel("training episode")
    ax.set_ylabel("total episode reward")
    ax.set_title("Q-learning learning curve: episode reward")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    p = out_dir / "training_learning_curve.png"
    fig.savefig(p); plt.close(fig); paths.append(p.name)

    # 2. Episode length / success / epsilon
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.bar(x, train["macro_steps"], color="#c6dbef", edgecolor="#6baed6", label="macro steps")
    ax.set_xlabel("training episode")
    ax.set_ylabel("macro steps per episode")
    ax.set_title("Episode length, collisions and exploration schedule")
    ax2 = ax.twinx()
    ax2.plot(x, train["epsilon"], color="#756bb1", lw=2, marker=".", label="epsilon")
    ax2.plot(x, train["collisions"], color="#d73027", lw=1.4, marker="x", ms=4, label="collisions")
    ax2.set_ylabel("epsilon / collisions")
    ax2.set_ylim(bottom=0)
    ax2.grid(False)
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="upper right", fontsize=7.5)
    fig.tight_layout()
    p = out_dir / "training_episode_steps_epsilon.png"
    fig.savefig(p); plt.close(fig); paths.append(p.name)

    # 3. Cumulative success + collisions
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    cum_success = np.cumsum(succ.to_numpy()) / np.arange(1, len(train) + 1)
    ax.plot(x, 100.0 * cum_success, color="#1a9850", lw=2.2, marker="o", ms=3.5, label="cumulative success rate [%]")
    ax.set_ylim(-5, 105)
    ax.set_xlabel("training episode")
    ax.set_ylabel("cumulative success rate [%]")
    ax.set_title("Training success rate and collisions")
    ax2 = ax.twinx()
    width = 0.38
    ax2.bar(x - width / 2, train["collisions"], width=width, color="#f4a582", label="collisions (all)")
    ax2.bar(x + width / 2, train["wall_hits"], width=width, color="#ca2b21", label="wall IR aborts")
    ax2.set_ylabel("events per episode")
    ax2.grid(False)
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="center right", fontsize=7.5)
    fig.tight_layout()
    p = out_dir / "training_success_collisions.png"
    fig.savefig(p); plt.close(fig); paths.append(p.name)

    # 4. TD error + Q start values
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.plot(x, train["td_abs_mean"], color="#d94801", lw=1.8, marker="o", ms=3.5, label="mean |TD error| per episode")
    ax.set_xlabel("training episode")
    ax.set_ylabel("mean |TD error|")
    ax.set_title("Temporal-difference error and Q-values at the start state")
    ax2 = ax.twinx()
    for col, lab, colr in [("q_start_f", "Q(start, forward)", "#2b8cbe"),
                           ("q_start_l", "Q(start, left)", "#7b3294"),
                           ("q_start_r", "Q(start, right)", "#e08214"),
                           ("q_start_b", "Q(start, back)", "#b2182b")]:
        ax2.plot(x, train[col], lw=1.3, marker=".", ms=3, color=colr, label=lab)
    ax2.set_ylabel("Q value at start state")
    ax2.grid(False)
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="center right", fontsize=7.5)
    fig.tight_layout()
    p = out_dir / "training_td_error_q_start.png"
    fig.savefig(p); plt.close(fig); paths.append(p.name)

    # 5. State / context statistics
    train_tr = tr[tr["episode_phase"] == "train"]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))
    for ax, col, title in zip(
        axes, ["vision_band", "light_band", "side_context"],
        ["camera vision band\n(0 dark, 1 normal, 2 goal visible)", "light-sensor band\n(0 low, 1 mid, 2 high)",
         "side IR context\n(bit0 left, bit1 right)"],
    ):
        vc = train_tr[col].value_counts().sort_index()
        ax.bar([str(i) for i in vc.index], vc.to_numpy(), color="#6baed6", edgecolor="#2171b5")
        ax.set_title(title)
        ax.set_ylabel("transitions")
    fig.suptitle("Sensor-derived Q-state context features encountered during training", y=1.02)
    fig.tight_layout()
    p = out_dir / "training_state_contexts.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig); paths.append(p.name)

    # 6. Visit heatmap
    nx, ny = grid_dims(metrics["geom"])
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    heat = np.zeros((nx, ny), dtype=float)
    for _, row in train_tr.iterrows():
        cx, cy = int(row["next_state_cx"]), int(row["next_state_cy"])
        if 0 <= cx < nx and 0 <= cy < ny:
            heat[cx, cy] += 1
    im = ax.imshow(heat.T, origin="lower", cmap="YlOrRd", alpha=0.75, extent=[
        geom_extent(metrics["geom"], 0), geom_extent(metrics["geom"], 1),
        geom_extent(metrics["geom"], 2), geom_extent(metrics["geom"], 3)])
    heat_font = 8.5 if max(nx, ny) <= 8 else (7.0 if max(nx, ny) <= 10 else 5.8)
    for cy in range(ny):
        for cx in range(nx):
            x, y = cell_center(cx, cy, metrics["geom"])
            ax.text(x, y, str(int(heat[cx, cy])), ha="center", va="center", fontsize=heat_font,
                    color="#222222", weight="bold", zorder=6)
    draw_maze(ax, metrics["geom"], labels=False, title="Training cell-visit heatmap (all training transitions)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("visits (macro-step arrivals)")
    fig.tight_layout()
    p = out_dir / "training_visit_heatmap.png"
    fig.savefig(p); plt.close(fig); paths.append(p.name)

    # 7. Greedy policy maps
    q_path = metrics["train_dir"] / "q_table.csv"
    if q_path.is_file():
        qdf = pd.read_csv(q_path)
        grouped = qdf.groupby(["cell_x", "cell_y", "heading"]).apply(
            lambda g: pd.Series({
                "q_f": np.average(g["q_forward"], weights=np.maximum(g["state_visits"], 1)),
                "q_l": np.average(g["q_left"], weights=np.maximum(g["state_visits"], 1)),
                "q_r": np.average(g["q_right"], weights=np.maximum(g["state_visits"], 1)),
                "q_b": np.average(g["q_back"], weights=np.maximum(g["state_visits"], 1)),
                "visits": g["state_visits"].sum(),
            }), include_groups=False).reset_index()
        fig, axes = plt.subplots(2, 2, figsize=(9.4, 9.0))
        all_q = grouped[["q_f", "q_l", "q_r", "q_b"]].to_numpy()
        vmin, vmax = float(np.nanmin(all_q)), float(np.nanmax(all_q))
        norm = plt.Normalize(vmin=vmin, vmax=vmax)
        cmap = plt.get_cmap("viridis")
        offsets = {0: 0, 1: 1, 2: -1, 3: 2}
        for h, ax in enumerate(axes.flat):
            sub = grouped[grouped["heading"] == h]
            for _, row in sub.iterrows():
                cx, cy = int(row["cell_x"]), int(row["cell_y"])
                x0, y0 = cell_center(cx, cy, metrics["geom"])
                qv = [row["q_f"], row["q_l"], row["q_r"], row["q_b"]]
                best = int(np.argmax(qv))
                ax.add_patch(Rectangle((x0 - 0.17, y0 - 0.17), 0.34, 0.34, facecolor=cmap(norm(qv[best])),
                                       alpha=0.55, edgecolor="none", zorder=1))
                direction = (h + offsets[best]) % 4
                dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][direction]
                ax.arrow(x0 - 0.09 * dx, y0 - 0.09 * dy, 0.17 * dx, 0.17 * dy, head_width=0.045,
                         head_length=0.05, length_includes_head=True, color="#111111", zorder=7, linewidth=1.4)
                ax.text(x0 - 0.115, y0 + 0.095, "LRB"[best - 1] if best > 0 else "F", fontsize=6.5,
                        color="#111111", ha="center", va="center", zorder=8,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.75, edgecolor="none"))
                ax.text(x0, y0 + 0.13, f"{qv[best]:.1f}", fontsize=5.3, color="#222222", ha="center", zorder=8)
            draw_maze(ax, metrics["geom"], labels=False)
            ax.set_title(f"Heading {h}: {HEADING_NAMES[h]}")
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        cb = fig.colorbar(sm, ax=axes, fraction=0.03, pad=0.02)
        cb.set_label("max Q value (best action at this cell/heading)")
        fig.suptitle(f"Learned greedy policy on the {grid_dims(metrics['geom'])[0]}x{grid_dims(metrics['geom'])[1]} maze "
                     "(arrow = chosen action; F/L/R/B label; value = Q)", y=0.995)
        fig.subplots_adjust(wspace=0.08, hspace=0.12, top=0.94)
        p = out_dir / "policy_map.png"
        fig.savefig(p, bbox_inches="tight"); plt.close(fig); paths.append(p.name)

    # 8. Sample training trajectories
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.3))
    eps = [int(train["episode"].iloc[0]), int(train["episode"].iloc[len(train) // 2]), int(train["episode"].iloc[-1])]
    for ax, epi in zip(axes, eps):
        sub = tr[(tr["episode"] == epi) & (tr["episode_phase"] == "train")]
        if sub.empty:
            continue
        plot_trajectory(ax, sub, metrics["geom"], title=f"Training episode {epi}")
    fig.suptitle("Example training trajectories: odometry (solid) vs hidden ground truth (dashed)", y=1.01)
    fig.tight_layout()
    p = out_dir / "training_trajectories.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig); paths.append(p.name)
    return paths


def geom_extent(geom: dict, which: int) -> float:
    if which == 0:
        return geom["x_min"]
    if which == 1:
        return geom["x_max"]
    if which == 2:
        return geom["y_min"]
    return geom["y_max"]


def plot_trajectory(ax, sub: pd.DataFrame, geom: dict, title: str | None = None, show_arrows: bool = True):
    ox = np.concatenate([[sub["odom_start_x"].iloc[0]], sub["odom_end_x"].to_numpy()])
    oy = np.concatenate([[sub["odom_start_y"].iloc[0]], sub["odom_end_y"].to_numpy()])
    gx = np.concatenate([[sub["gt_start_x"].iloc[0]], sub["gt_end_x"].to_numpy()])
    gy = np.concatenate([[sub["gt_start_y"].iloc[0]], sub["gt_end_y"].to_numpy()])
    # inset slightly so odom/gt overplot stays distinguishable
    ax.plot(gx, gy, "--", color="#111111", lw=2.0, alpha=0.55, label="ground truth", zorder=5)
    ax.plot(ox, oy, "-", color="#e6550d", lw=1.8, label="odometry (sensors)", zorder=6)
    if show_arrows:
        for i, row in sub.iterrows():
            if not row["collision"]:
                mx = 0.5 * (row["odom_start_x"] + row["odom_end_x"])
                my = 0.5 * (row["odom_start_y"] + row["odom_end_y"])
                if row["action_name"] == "forward":
                    dx = row["odom_end_x"] - row["odom_start_x"]
                    dy = row["odom_end_y"] - row["odom_start_y"]
                    ax.arrow(mx, my, 0.35 * dx, 0.35 * dy, head_width=0.025, head_length=0.035,
                             length_includes_head=True, color="#08519c", zorder=7, alpha=0.85)
        coll = sub[sub["collision"] == 1]
        if not coll.empty:
            ax.scatter(coll["odom_end_x"], coll["odom_end_y"], marker="x", s=55, color="#d73027",
                       zorder=8, label="wall abort")
    success = int(sub["gt_goal_reached"].max()) if "gt_goal_reached" in sub else 0
    ax.scatter([ox[0]], [oy[0]], marker="o", s=50, color="#1f6fd0", zorder=9)
    ax.scatter([ox[-1]], [oy[-1]], marker="*" if success else "s", s=120,
               color="#1a9850" if success else "#d73027", zorder=9)
    draw_maze(ax, geom, labels=False)
    ax.legend(loc="lower left", fontsize=6.5, framealpha=0.85)
    if title:
        ax.set_title(title)


# ----------------------------------------------------------------------
# Evaluation plots
# ----------------------------------------------------------------------
def load_eval(run_dir: Path):
    te = pd.read_csv(run_dir / "telemetry.csv")
    tr = pd.read_csv(run_dir / "transitions.csv")
    ep = pd.read_csv(run_dir / "episodes.csv")
    return te, tr, ep


def load_thresholds(run_dir: Path) -> dict:
    """Sensor thresholds actually used by a run (from config_used.json)."""
    thr = {
        "ps_wall_slow_raw": 95.0,
        "ps_wall_stop_raw": 160.0,
        "accel_impact_threshold": 0.20,
        "vision_dark_brightness": 45.0,
        "ps_side_context_raw": 82.0,
    }
    path = run_dir / "config_used.json"
    if path.is_file():
        try:
            sensors = json.loads(path.read_text(encoding="utf-8")).get("sensors", {})
            for key in list(thr):
                if key in sensors:
                    thr[key] = float(sensors[key])
        except Exception:
            pass
    return thr


def plot_eval(run_dir: Path, out_dir: Path, geom: dict, prefix: str = "eval") -> list[str]:
    paths = []
    te, tr, ep = load_eval(run_dir)
    thr = load_thresholds(run_dir)
    # first eval episode only (the dedicated demo run has exactly one)
    ep0 = ep.iloc[0]
    te0 = te[te["episode"] == ep0["episode"]].copy()
    tr0 = tr[tr["episode"] == ep0["episode"]].copy().reset_index(drop=True)
    t = te0["episode_time_s"].to_numpy()

    # 1. Trajectory map
    fig, ax = plt.subplots(figsize=(6.2, 5.8))
    plot_trajectory(ax, tr0, geom, title=None)
    plan = shortest_plan(geom)
    if not plan["moves"]:
        pass
    ax.set_title(
        f"Eval episode: {'GOAL REACHED' if int(ep0['success_gt']) else 'not solved'} | "
        f"{int(ep0['macro_steps'])} macro steps, {int(ep0['collisions'])} collisions, "
        f"{ep0['duration_sim_s']:.1f} s sim | odom error {ep0['odom_gt_final_xy_err_m']*1000:.1f} mm, "
        f"{math.degrees(ep0['odom_gt_final_theta_err_rad']):.2f} deg"
    )
    fig.tight_layout()
    p = out_dir / f"{prefix}_trajectory.png"
    fig.savefig(p); plt.close(fig); paths.append(p.name)

    # 2. Proximity sensors
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    shade_actions(ax, tr0, alpha=0.10)
    front_colors = {"ps0": "#d73027", "ps7": "#1f78b4"}
    for i in range(8):
        col = f"ps{i}"
        ax.plot(t, te0[col], lw=1.8 if col in front_colors else 0.9,
                color=front_colors.get(col, "#7f7f7f"), alpha=0.95 if col in front_colors else 0.6,
                label=f"{col} ({'front' if col in front_colors else 'side/rear'})")
    ax.plot(t, te0["front_prox_filt"], color="#111111", lw=1.3, ls="--", label="front EMA filter")
    ax.axhline(thr["ps_wall_slow_raw"], color="#e08214", lw=1.0, ls=":",
               label=f"slow threshold ({thr['ps_wall_slow_raw']:.0f})")
    ax.axhline(thr["ps_wall_stop_raw"], color="#b2182b", lw=1.0, ls=":",
               label=f"stop threshold ({thr['ps_wall_stop_raw']:.0f})")
    ax.axhline(thr["ps_side_context_raw"], color="#1f78b4", lw=0.9, ls="-.",
               label=f"side-context threshold ({thr['ps_side_context_raw']:.0f})")
    for _, row in tr0[tr0["collision"] == 1].iterrows():
        ax.axvspan(row["end_time_s"] - 2.4, row["end_time_s"], color="#d73027", alpha=0.09)
    ax.set_xlabel("episode time [s] (simulated)")
    ax.set_ylabel("IR proximity raw value")
    ax.set_title("All 8 IR proximity sensors during the eval run (shaded = wall-abort macro step)")
    ax.legend(loc="upper right", ncol=4, fontsize=6.5)
    ax.set_ylim(-10, max(380, float(te0[["ps0", "ps1", "ps2", "ps3", "ps4", "ps5", "ps6", "ps7"]].to_numpy().max()) + 30))
    fig.tight_layout()
    p = out_dir / f"{prefix}_sensors_proximity.png"
    fig.savefig(p); plt.close(fig); paths.append(p.name)

    # 3. Motor tracking: wheel speeds + body speed + yaw rate
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.6), sharex=True)
    ax = axes[0]
    shade_actions(ax, tr0)
    ax.step(t, te0["cmd_wheel_l"], where="post", color="#1f78b4", lw=1.5, label="commanded wheel L [rad/s]")
    ax.step(t, te0["cmd_wheel_r"], where="post", color="#e31a1c", lw=1.5, ls="--", label="commanded wheel R [rad/s]")
    ax.plot(t, te0["enc_left_speed"], color="#1f78b4", lw=0.9, alpha=0.55, label="measured encoder speed L")
    ax.plot(t, te0["enc_right_speed"], color="#e31a1c", lw=0.9, alpha=0.55, label="measured encoder speed R")
    ax.set_ylabel("wheel speed [rad/s]")
    ax.set_title("Differential-drive motor tracking: commanded (step) vs measured from wheel encoders")
    ax.legend(loc="upper right", ncol=2, fontsize=6.8)
    ax = axes[1]
    shade_actions(ax, tr0)
    ax.step(t, te0["des_v"], where="post", color="#2ca25f", lw=1.5, label="desired linear speed [m/s]")
    ax.plot(t, te0["meas_v"], color="#006d2c", lw=0.9, alpha=0.65, label="measured linear speed (encoders)")
    ax.step(t, te0["des_omega"], where="post", color="#756bb1", lw=1.3, label="desired yaw rate [rad/s]")
    ax.plot(t, te0["gyro_z"], color="#54278f", lw=0.9, alpha=0.65, label="measured yaw rate (gyro z)")
    ax.set_ylabel("body speed / yaw rate")
    ax.legend(loc="upper right", ncol=2, fontsize=6.8)
    ax = axes[2]
    shade_actions(ax, tr0)
    ax.plot(t, te0["odom_theta"], color="#08519c", lw=1.2, label="odometry heading [rad]")
    ax.plot(t, te0["gt_theta"], color="#111111", lw=1.6, ls="--", alpha=0.6, label="ground-truth heading [rad]")
    ax2 = ax.twinx()
    ax2.plot(t, te0["odom_err_xy_m"] * 1000.0, color="#e6550d", lw=1.0, alpha=0.8, label="pose error |odom - gt| [mm]")
    ax2.set_ylabel("position error [mm]", color="#e6550d")
    ax2.grid(False)
    ax.set_xlabel("episode time [s] (simulated)")
    ax.set_ylabel("heading [rad]")
    ax.legend(loc="upper left", fontsize=6.8, ncol=2)
    ax.set_xlim(0, float(t[-1]))
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.legend(handles=action_legend_handles(), loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    p = out_dir / f"{prefix}_motor_tracking.png"
    fig.savefig(p); plt.close(fig); paths.append(p.name)

    # 4. Odometry vs ground truth
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.6), sharex=True)
    ax = axes[0, 0]
    ax.plot(t, te0["odom_x"], color="#e6550d", lw=1.3, label="odometry")
    ax.plot(t, te0["gt_x"], color="#111111", lw=1.2, ls="--", label="ground truth")
    ax.set_ylabel("x [m]"); ax.legend(fontsize=7)
    ax = axes[0, 1]
    ax.plot(t, te0["odom_y"], color="#e6550d", lw=1.3, label="odometry")
    ax.plot(t, te0["gt_y"], color="#111111", lw=1.2, ls="--", label="ground truth")
    ax.set_ylabel("y [m]"); ax.legend(fontsize=7)
    ax = axes[1, 0]
    ax.plot(t, np.unwrap(te0["odom_theta"]), color="#e6550d", lw=1.3, label="odometry")
    ax.plot(t, np.unwrap(te0["gt_theta"]), color="#111111", lw=1.2, ls="--", label="ground truth")
    ax.set_ylabel("heading [rad] (unwrapped)"); ax.set_xlabel("episode time [s]"); ax.legend(fontsize=7)
    ax = axes[1, 1]
    ax.plot(t, te0["odom_err_xy_m"] * 1000.0, color="#d73027", lw=1.4, label="position error [mm]")
    ax2 = ax.twinx()
    ax2.plot(t, te0["odom_err_theta"], color="#756bb1", lw=1.1, label="heading error [rad]")
    ax2.set_ylabel("heading error [rad]", color="#756bb1")
    ax2.grid(False)
    ax.set_ylabel("position error [mm]", color="#d73027"); ax.set_xlabel("episode time [s]")
    lines, labels = ax.get_legend_handles_labels(); lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, fontsize=7, loc="upper left")
    fig.suptitle("Sensor odometry (encoders + gyro) vs hidden ground truth")
    fig.tight_layout()
    p = out_dir / f"{prefix}_odometry_vs_ground_truth.png"
    fig.savefig(p); plt.close(fig); paths.append(p.name)

    # 5. Camera and light sensors
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.8), sharex=True)
    ax = axes[0]
    shade_actions(ax, tr0)
    ax.plot(t, te0["cam_green_px"], color="#238b45", lw=1.4, label="green goal-pad pixels")
    ax2 = ax.twinx()
    ax2.plot(t, te0["cam_brightness"], color="#9e9ac8", lw=1.0, label="camera mean brightness")
    ax2.grid(False)
    ax.set_ylabel("green pixels", color="#238b45"); ax2.set_ylabel("brightness", color="#6a51a3")
    lines, labels = ax.get_legend_handles_labels(); lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="upper right", fontsize=7, ncol=2)
    ax.set_title("Onboard camera: green goal-pad detection and view brightness")
    ax = axes[1]
    for i in range(8):
        ax.plot(t, te0[f"ls{i}"], lw=0.9, alpha=0.8, label=f"ls{i}")
    ax.set_ylabel("light sensor raw")
    ax.legend(loc="upper right", ncol=4, fontsize=6.3)
    ax.set_title("8 directional light sensors")
    ax = axes[2]
    shade_actions(ax, tr0)
    ax.plot(t, te0["accel_norm"], color="#8c510a", lw=1.0, label="|acceleration| [m/s^2]")
    ax.plot(t, te0["accel_impact"], color="#d73027", lw=1.0, label="impact detector (high-pass) [m/s^2]")
    ax.axhline(thr["accel_impact_threshold"], color="#b2182b", ls=":", lw=1.0,
               label=f"impact threshold ({thr['accel_impact_threshold']:.2f})")
    ax.set_ylabel("acceleration [m/s^2]")
    ax.set_xlabel("episode time [s] (simulated)")
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    ax.set_title("3-axis accelerometer norm and impact detector")
    ax.set_xlim(0, float(t[-1]))
    fig.tight_layout()
    p = out_dir / f"{prefix}_camera_light_accel.png"
    fig.savefig(p); plt.close(fig); paths.append(p.name)

    # 6. Macro action timeline
    fig, ax = plt.subplots(figsize=(10.5, 2.7))
    for i, row in tr0.iterrows():
        ax.barh(0, row["end_time_s"] - row["start_time_s"], left=row["start_time_s"], height=0.55,
                color=ACTION_COLORS.get(row["action_name"], "#999999"),
                edgecolor="white" if row["collision"] == 0 else "#d73027", linewidth=1.6 if row["collision"] else 0.4)
        ax.text(0.5 * (row["start_time_s"] + row["end_time_s"]), 0, row["action_name"],
                ha="center", va="center", color="white", fontsize=6.2, weight="bold")
    ax.set_yticks([]); ax.set_xlim(0, float(tr0["end_time_s"].max()) + 0.5)
    ax.set_xlabel("episode time [s] (simulated)")
    ax.set_title(f"Eval macro-action timeline ({len(tr0)} macro steps; red outline = collision/wall abort)")
    ax.legend(handles=action_legend_handles(), loc="upper right", ncol=4, fontsize=7)
    ax.grid(False)
    fig.tight_layout()
    p = out_dir / f"{prefix}_action_timeline.png"
    fig.savefig(p); plt.close(fig); paths.append(p.name)
    return paths


# ----------------------------------------------------------------------
# Metrics and summary
# ----------------------------------------------------------------------
def to_builtin(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {k: to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    return value


def summarize_training(run_dir: Path, geom: dict) -> dict:
    ep = pd.read_csv(run_dir / "episodes.csv")
    tr = pd.read_csv(run_dir / "transitions.csv")
    train = ep[ep["episode_phase"] == "train"].reset_index(drop=True)
    post = ep[ep["episode_phase"] == "post_eval"].reset_index(drop=True)
    tr_train = tr[tr["episode_phase"] == "train"]
    def _counts(frame: pd.DataFrame, col: str) -> dict:
        if frame.empty or col not in frame:
            return {}
        vc = frame[col].value_counts().sort_index()
        return {(str(int(k)) if isinstance(k, (int, np.integer)) else str(k)): int(v)
                for k, v in vc.items()}

    out = {
        "episodes": int(len(train)),
        "grid": list(grid_dims(geom)),
        "accessible_cells": int(geom.get("accessible_cells", 0)),
        "successes_gt": int(train["success_gt"].sum()) if len(train) else 0,
        "successes_odom": int(train["success"].sum()) if len(train) else 0,
        "first_success_episode": int(train.loc[train["success_gt"] == 1, "episode"].iloc[0]) if (len(train) and (train["success_gt"] == 1).any()) else None,
        "last10_successes_gt": int(train["success_gt"].tail(10).sum()) if len(train) else 0,
        "total_macro_steps": int(train["macro_steps"].sum()) if len(train) else 0,
        "total_sim_time_s": float(train["duration_sim_s"].sum()) if len(train) else 0.0,
        "total_wall_time_s": float(train["wall_clock_s"].sum()) if len(train) else 0.0,
        "total_collisions": int(train["collisions"].sum()) if len(train) else 0,
        "total_wall_hits": int(train["wall_hits"].sum()) if len(train) else 0,
        "total_impact_hits": int(train["impact_hits"].sum()) if len(train) else 0,
        "best_reward": float(train["total_reward"].max()) if len(train) else None,
        "mean_reward_last5": float(train["total_reward"].tail(5).mean()) if len(train) else None,
        "replay_updates_total": int(tr_train["replay_updates"].sum()) if len(tr_train) else 0,
        "unique_cells_visited": int(tr_train[["next_state_cx", "next_state_cy"]].drop_duplicates().shape[0]) if len(tr_train) else 0,
        "q_states": int(pd.read_csv(run_dir / "q_table.csv").shape[0]) if (run_dir / "q_table.csv").is_file() else 0,
        "context_counts": {
            "vision_band": _counts(tr_train, "vision_band"),
            "light_band": _counts(tr_train, "light_band"),
            "side_context": _counts(tr_train, "side_context"),
        },
        "side_event_transitions": int((tr_train["side_context"] > 0).sum()) if (len(tr_train) and "side_context" in tr_train) else 0,
        "side_steer_ticks_total": int(tr_train["side_steer_ticks"].sum()) if (len(tr_train) and "side_steer_ticks" in tr_train) else 0,
        "primitive_status_counts": _counts(tr_train, "primitive_status"),
        "post_eval": {
            "episodes": int(len(post)),
            "successes_gt": int(post["success_gt"].sum()) if len(post) else 0,
            "macro_steps": [int(v) for v in post["macro_steps"]] if len(post) else [],
            "sim_duration_s": [float(v) for v in post["duration_sim_s"]] if len(post) else [],
            "collisions": [int(v) for v in post["collisions"]] if len(post) else [],
            "final_odom_xy_err_mm": [float(v) * 1000.0 for v in post["odom_gt_final_xy_err_m"]] if len(post) else [],
        },
    }
    plan = shortest_plan(geom)
    out["optimal_plan"] = plan
    meta_path = run_dir / "run_meta.json"
    if meta_path.is_file():
        out["run_meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
    return out


def summarize_eval(run_dir: Path, geom: dict) -> dict:
    ep = pd.read_csv(run_dir / "episodes.csv")
    tr = pd.read_csv(run_dir / "transitions.csv")
    te = pd.read_csv(run_dir / "telemetry.csv")
    ep0 = ep.iloc[0]
    te0 = te[te["episode"] == ep0["episode"]]
    tr0 = tr[tr["episode"] == ep0["episode"]]
    plan = shortest_plan(geom)

    def _counts(frame: pd.DataFrame, col: str) -> dict:
        if frame.empty or col not in frame:
            return {}
        vc = frame[col].value_counts().sort_index()
        return {(str(int(k)) if isinstance(k, (int, np.integer)) else str(k)): int(v)
                for k, v in vc.items()}

    ps_cols = [f"ps{i}" for i in range(8)]
    ls_cols = [f"ls{i}" for i in range(8)]
    sensor_ranges = {
        "ps_raw_min": [float(te0[c].min()) for c in ps_cols],
        "ps_raw_max": [float(te0[c].max()) for c in ps_cols],
        "ps_raw_std": [float(te0[c].std()) for c in ps_cols],
        "ls_raw_min": [float(te0[c].min()) for c in ls_cols],
        "ls_raw_max": [float(te0[c].max()) for c in ls_cols],
        "ls_mean_min": float(te0["ls_mean"].min()),
        "ls_mean_max": float(te0["ls_mean"].max()),
        "accel_norm_max": float(te0["accel_norm"].max()),
        "accel_impact_max": float(te0["accel_impact"].max()),
        "accel_impact_median": float(te0["accel_impact"].median()),
        "abs_gyro_z_max": float(te0["gyro_z"].abs().max()),
        "cam_brightness_min": float(te0["cam_brightness"].min()),
        "cam_brightness_max": float(te0["cam_brightness"].max()),
        "cam_green_px_max": int(te0["cam_green_px"].max()),
        "cam_measured_fraction": float(te0["cam_updated"].mean()),
        "enc_left_step_min": float(te0["enc_left_step"].min()),
        "enc_left_step_max": float(te0["enc_left_step"].max()),
        "enc_right_step_min": float(te0["enc_right_step"].min()),
        "enc_right_step_max": float(te0["enc_right_step"].max()),
        "side_steer_ticks_total": int(tr0["side_steer_ticks"].sum()) if "side_steer_ticks" in tr0 else 0,
    }
    out = {
        "episode": int(ep0["episode"]),
        "grid": list(grid_dims(geom)),
        "accessible_cells": int(geom.get("accessible_cells", 0)),
        "success_gt": int(ep0["success_gt"]),
        "success_odom_estimate": int(ep0["success"]),
        "macro_steps": int(ep0["macro_steps"]),
        "forward_actions": int((tr0["action_name"] == "forward").sum()),
        "turn_actions": int((tr0["action_name"] != "forward").sum()),
        "ticks": int(ep0["ticks"]),
        "sim_duration_s": float(ep0["duration_sim_s"]),
        "wall_clock_s": float(ep0["wall_clock_s"]),
        "collisions": int(ep0["collisions"]),
        "wall_hits": int(ep0["wall_hits"]),
        "impact_hits": int(ep0["impact_hits"]),
        "cells_visited": int(ep0["cells_visited"]),
        "terminal_reason": str(ep0["terminal_reason"]),
        "odom_final_xy_err_mm": float(ep0["odom_gt_final_xy_err_m"]) * 1000.0,
        "odom_final_theta_err_deg": math.degrees(float(ep0["odom_gt_final_theta_err_rad"])),
        "odom_max_xy_err_mm": float(te0["odom_err_xy_m"].max()) * 1000.0,
        "odom_mean_xy_err_mm": float(te0["odom_err_xy_m"].mean()) * 1000.0,
        "odom_max_abs_theta_err_deg": math.degrees(float(te0["odom_err_theta"].abs().max())),
        "goal_camera_frames": int(ep0["goal_camera_frames"]),
        "goal_camera_first_step": int(ep0["goal_camera_first_step"]),
        "max_forward_wheel_rad_s": float(te0[["enc_left_speed", "enc_right_speed"]].abs().max().max()),
        "max_cmd_wheel_rad_s": float(te0[["cmd_wheel_l", "cmd_wheel_r"]].abs().max().max()),
        "max_linear_speed_mps": float(te0["meas_v"].abs().max()),
        "max_yaw_rate_rad_s": float(te0["gyro_z"].abs().max()),
        "max_front_prox_raw": float(te0["ps0"].max()),
        "max_ps_any": float(te0[ps_cols].max().max()),
        "ps_baseline_mean": float(te0[ps_cols][te0["ps0"] < 90].mean().mean()) if (te0["ps0"] < 90).any() else None,
        "context_counts": {
            "vision_band": _counts(tr0, "vision_band"),
            "light_band": _counts(tr0, "light_band"),
            "side_context": _counts(tr0, "side_context"),
        },
        "sensor_ranges": sensor_ranges,
        "optimal_plan": plan,
    }
    meta_path = run_dir / "run_meta.json"
    if meta_path.is_file():
        out["run_meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
    return out


def fmt(value, nd=2):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{nd}f}"
    return str(value)


def write_summary(out_dir: Path, train_geom: dict | None, eval_geom: dict | None,
                  train_metrics: dict | None, eval_metrics: dict | None,
                  plot_names: list[str]) -> None:
    lines = []
    lines.append("# e-puck maze Q-learning - run summary\n")
    lines.append("Generated by `tools/analyze_run.py` from the CSV/JSON files recorded inside Webots.\n")
    ref_geom = train_geom or eval_geom
    if ref_geom:
        lines.append(
            f"World: `{ref_geom.get('world_rel', ref_geom.get('world_name', 'unknown'))}` "
            f"- {ref_geom['cells_x']} x {ref_geom['cells_y']} grid, "
            f"{ref_geom['accessible_cells']} accessible cells, shortest route "
            f"**{ref_geom['shortest_plan']['macro_steps']} macro steps**.\n"
        )

    if train_metrics:
        t = train_metrics["train_summary"]
        plan = t["optimal_plan"]
        lines.append("## Training run\n")
        lines.append(f"- Run folder: `{train_metrics['train_dir']}`")
        lines.append(f"- Training episodes: **{t['episodes']}**, macro steps: {t['total_macro_steps']}, "
                     f"simulated time: {t['total_sim_time_s']:.1f} s, wall time: {t['total_wall_time_s']:.1f} s")
        lines.append(f"- Goal reached (ground truth): **{t['successes_gt']} / {t['episodes']}** episodes "
                     f"(odometry estimate: {t['successes_odom']}); first success at episode "
                     f"**{t['first_success_episode']}**; last 10 episodes: **{t['last10_successes_gt']} / {min(10, t['episodes'])}**")
        lines.append(f"- Best episode reward: {fmt(t['best_reward'])}; mean reward of last 5 episodes: {fmt(t['mean_reward_last5'])}")
        lines.append(f"- Collisions: {t['total_collisions']} (front IR wall aborts: {t['total_wall_hits']}, "
                     f"accelerometer-confirmed impacts during collisions/braking: {t['total_impact_hits']})")
        lines.append(f"- Replay Q-updates: {t['replay_updates_total']}; Q-table states: {t['q_states']}; "
                     f"cells visited during training: {t['unique_cells_visited']} / {t.get('accessible_cells', train_geom['accessible_cells'])}")
        cc = t.get("context_counts", {})
        lines.append(f"- Sensor-derived Q-state contexts during training (transitions): "
                     f"vision_band {cc.get('vision_band', {})}; light_band {cc.get('light_band', {})}; "
                     f"side_context {cc.get('side_context', {})}; side-IR steering active on "
                     f"{t.get('side_steer_ticks_total', 0)} control ticks")
        lines.append(f"- Forward-primitive outcomes during training: {t.get('primitive_status_counts', {})}")
        lines.append(f"- Reference shortest solution: {plan['forward_moves']} forward + {plan['turn_steps']} turn steps = "
                     f"**{plan['macro_steps']} macro steps**")
        pe = t["post_eval"]
        lines.append(f"- Greedy post-training evaluation ({pe['episodes']} episodes): **{pe['successes_gt']} / {pe['episodes']}** solved; "
                     f"macro steps {pe['macro_steps']}; collisions {pe['collisions']}; "
                     f"sim durations {[round(v, 1) for v in pe['sim_duration_s']]} s")
        metrics = t.get("run_meta", {})
        if metrics:
            lines.append(f"- Recorded real-time factor of the fast headless run: {metrics.get('real_time_factor', 0):.2f}x")
        lines.append("")

    if eval_metrics:
        e = eval_metrics["eval_summary"]
        plan = e["optimal_plan"]
        lines.append("## Greedy evaluation run (dedicated run folder)\n")
        lines.append(f"- Run folder: `{eval_metrics['eval_dir']}`")
        lines.append(f"- Goal reached: **{'YES' if e['success_gt'] else 'NO'}** in **{e['macro_steps']} macro steps** "
                     f"({e['forward_actions']} forward + {e['turn_actions']} turn actions; shortest plan = {plan['macro_steps']})")
        lines.append(f"- Simulated duration: {e['sim_duration_s']:.1f} s ({e['ticks']} ticks at 32 ms); wall-clock: {e['wall_clock_s']:.1f} s")
        lines.append(f"- Collisions: {e['collisions']} (wall IR {e['wall_hits']}, impact {e['impact_hits']}); "
                     f"cells visited: {e['cells_visited']} / {e.get('accessible_cells', eval_geom['accessible_cells'])}")
        lines.append(f"- Terminal reason: `{e['terminal_reason']}`")
        lines.append(f"- Camera: green goal pad detected in {e['goal_camera_frames']} ticks, first at macro step {e['goal_camera_first_step']}")
        lines.append(f"- Odometry vs hidden ground truth: final error {e['odom_final_xy_err_mm']:.1f} mm / {e['odom_final_theta_err_deg']:.2f} deg; "
                     f"max position error {e['odom_max_xy_err_mm']:.1f} mm; max heading error {e['odom_max_abs_theta_err_deg']:.2f} deg")
        lines.append(f"- Motor / motion envelope: max |wheel command| {e['max_cmd_wheel_rad_s']:.2f} rad/s, "
                     f"max |encoder speed| {e['max_forward_wheel_rad_s']:.2f} rad/s, max linear speed {e['max_linear_speed_mps']:.3f} m/s, "
                     f"max |yaw rate| {e['max_yaw_rate_rad_s']:.2f} rad/s")
        lines.append(f"- IR envelope: front max raw {e['max_front_prox_raw']:.1f}, any sensor max {e['max_ps_any']:.1f}, "
                     f"open-space mean {fmt(e['ps_baseline_mean'], 1)}")
        cc = e.get("context_counts", {})
        sr = e.get("sensor_ranges", {})
        lines.append(f"- State sensor contexts in eval: vision_band {cc.get('vision_band', {})}; "
                     f"light_band {cc.get('light_band', {})}; side_context {cc.get('side_context', {})}")
        if sr:
            ps_min = ", ".join(f"{v:.0f}" for v in sr["ps_raw_min"])
            ps_max = ", ".join(f"{v:.0f}" for v in sr["ps_raw_max"])
            lines.append(f"- All 8 IR sensors active: ps0..ps7 min [{ps_min}] max [{ps_max}] raw; side-IR steering active on "
                         f"{sr.get('side_steer_ticks_total', 0)} ticks")
            lines.append(f"- Light sensors: ls mean range {sr['ls_mean_min']:.0f}..{sr['ls_mean_max']:.0f} raw "
                         f"(all 8 channels logged); accelerometer |a| max {sr['accel_norm_max']:.2f} m/s^2, impact detector "
                         f"median {sr['accel_impact_median']:.3f} / max {sr['accel_impact_max']:.3f} m/s^2; "
                         f"|gyro z| max {sr['abs_gyro_z_max']:.2f} rad/s")
            lines.append(f"- Camera: brightness range {sr['cam_brightness_min']:.1f}..{sr['cam_brightness_max']:.1f} grey, "
                         f"max green px {sr['cam_green_px_max']}; camera frame updated on "
                         f"{100.0 * sr['cam_measured_fraction']:.1f}% of ticks; encoder steps L "
                         f"{sr['enc_left_step_min']:.0f}..{sr['enc_left_step_max']:.0f}, R "
                         f"{sr['enc_right_step_min']:.0f}..{sr['enc_right_step_max']:.0f}")
        lines.append("")

    lines.append("## Generated plots\n")
    for name in plot_names:
        lines.append(f"- `plots/{name}`")
    lines.append("")
    lines.append("## Data files\n")
    lines.append("- Training run: `telemetry.csv`, `transitions.csv`, `episodes.csv`, `q_table.csv`, `q_table.npz`, "
                 "`q_snapshots/q_ep_*.npz`, `config_used.json`, `calibration.json`, `device_inventory.json`, `run_meta.json`")
    lines.append("- Eval run: `telemetry.csv`, `transitions.csv`, `episodes.csv`, `config_used.json`, `calibration.json`, `run_meta.json`")
    lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default="data/runs/train_qlearning")
    parser.add_argument("--eval", default="data/runs/eval_demo")
    parser.add_argument("--out", default="report")
    parser.add_argument("--world", default=None,
                        help="optional world file, file name, stem or manifest id overriding run config")
    args = parser.parse_args()

    train_dir = Path(args.train)
    if not train_dir.is_absolute():
        train_dir = PROJECT_ROOT / train_dir
    eval_dir = Path(args.eval) if args.eval else None
    if eval_dir is not None and not eval_dir.is_absolute():
        eval_dir = PROJECT_ROOT / eval_dir
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    train_geom = None
    eval_geom = None
    train_metrics = None
    if (train_dir / "episodes.csv").is_file():
        train_geom = geom_for_run(train_dir, args.world)
        train_metrics = {"train_dir": str(train_dir), "train_summary": summarize_training(train_dir, train_geom)}
    eval_metrics = None
    if eval_dir is not None and (eval_dir / "episodes.csv").is_file():
        eval_geom = geom_for_run(eval_dir, args.world)
        eval_metrics = {"eval_dir": str(eval_dir), "eval_summary": summarize_eval(eval_dir, eval_geom)}

    geom = train_geom or eval_geom or parse_world(WORLD_PATH)
    metrics = {"geom": geom, "plots": []}
    if train_geom is not None:
        metrics["train_geom"] = train_geom
    if eval_geom is not None:
        metrics["eval_geom"] = eval_geom
    if train_metrics:
        metrics["train"] = train_metrics["train_summary"]
        metrics["train_dir"] = str(train_dir)
    if eval_metrics:
        metrics["eval"] = eval_metrics["eval_summary"]
        metrics["eval_dir"] = str(eval_dir)

    plot_names = []
    # Training plots use a tiny helper namespace
    if train_metrics:
        ns = {
            "geom": train_geom, "train_dir": train_dir,
            "train_episodes_path": train_dir / "episodes.csv",
            "train_transitions_path": train_dir / "transitions.csv",
        }
        plot_names += plot_training(ns, plots_dir)
    if eval_metrics:
        plot_names += plot_eval(eval_dir, plots_dir, eval_geom, prefix="eval")
    # Post-training evaluation trajectories from the training run itself
    if train_metrics and (train_dir / "transitions.csv").is_file():
        ep_all = pd.read_csv(train_dir / "episodes.csv")
        post_eps = ep_all[ep_all["episode_phase"] == "post_eval"]
        if len(post_eps):
            tr_all = pd.read_csv(train_dir / "transitions.csv")
            fig, axes = plt.subplots(1, len(post_eps), figsize=(4.2 * len(post_eps), 4.4))
            if len(post_eps) == 1:
                axes = [axes]
            for ax, (_, row) in zip(axes, post_eps.iterrows()):
                sub = tr_all[(tr_all["episode"] == row["episode"]) & (tr_all["episode_phase"] == "post_eval")]
                plot_trajectory(ax, sub, train_geom, title=f"Post-eval ep {int(row['episode'])}: "
                                                             f"{'SOLVED' if int(row['success_gt']) else 'failed'}, "
                                                             f"{int(row['macro_steps'])} steps")
            fig.suptitle("Greedy post-training evaluation episodes (training run folder)", y=1.01)
            fig.tight_layout()
            p = plots_dir / "training_post_eval_trajectories.png"
            fig.savefig(p, bbox_inches="tight"); plt.close(fig)
            plot_names.append(p.name)

    metrics["plots"] = plot_names
    write_summary(out_dir, train_geom, eval_geom, train_metrics, eval_metrics, plot_names)
    (out_dir / "metrics.json").write_text(json.dumps(to_builtin(metrics), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(plot_names)} plots to {plots_dir}")
    print(f"Wrote {out_dir / 'summary.md'} and {out_dir / 'metrics.json'}")
    if train_metrics:
        t = train_metrics["train_summary"]
        print(f"TRAIN success_gt={t['successes_gt']}/{t['episodes']} last10={t['last10_successes_gt']} "
              f"first_success={t['first_success_episode']} post_eval={t['post_eval']['successes_gt']}/{t['post_eval']['episodes']}")
    if eval_metrics:
        e = eval_metrics["eval_summary"]
        print(f"EVAL success_gt={e['success_gt']} macro_steps={e['macro_steps']} collisions={e['collisions']} "
              f"odom_final_err_mm={e['odom_final_xy_err_mm']:.2f}")


if __name__ == "__main__":
    main()
