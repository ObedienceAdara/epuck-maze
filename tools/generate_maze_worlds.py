#!/usr/bin/env python3
"""Generate deterministic additional Webots e-puck maze worlds.

Writes into ``worlds/``:
  * epuck_maze_6x6_hard.wbt   - 6 x 6 perfect maze with a long winding route
  * epuck_maze_8x8.wbt        - 8 x 8 perfect maze
  * epuck_maze_8x8_loops.wbt  - 8 x 8 maze with 12 extra loop openings
  * epuck_maze_9x9_spiral.wbt - 9 x 9 single-path spiral to the centre
  * epuck_maze_9x9_rooms.wbt  - 9 x 9 rooms-and-pillars maze
  * epuck_maze_10x10.wbt      - 10 x 10 perfect maze
  * epuck_maze_12x12.wbt      - 12 x 12 perfect maze

Also writes ``worlds/maze_worlds.json`` (complete geometry + shortest routes)
and ``worlds/README.md``. The original ``worlds/epuck_maze.wbt`` is only read,
never modified.

Usage:
    python tools/generate_maze_worlds.py
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import deque
from pathlib import Path

# Shared physical geometry, identical to the original 6 x 6 world.
PITCH = 0.34
WALL_THICKNESS = 0.04
WALL_HEIGHT = 0.12
BASIC_TIME_STEP_MS = 32
CORRIDOR_CLEAR_WIDTH = PITCH - WALL_THICKNESS

# Directions match the controller: 0 east, 1 north, 2 west, 3 south.
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))
DIR_NAMES = ("east", "north", "west", "south")

ROOT = Path(__file__).resolve().parents[1]
WORLDS_DIR = ROOT / "worlds"

# ---------------------------------------------------------------------------
# World specifications (order here is the order used in docs/manifest)
# ---------------------------------------------------------------------------
SPECS = [
    {
        "file": "epuck_maze_6x6_hard.wbt",
        "title": "e-puck Maze 6x6 Hard",
        "family": "perfect",
        "n": 6,
        "goal": (5, 5),
        "kind": "dfs",
        "seed": 210,
        "description": (
            "6 x 6 perfect maze (recursive backtracker, seed 210) with a long "
            "winding shortest route, much harder than the default 6 x 6 world."
        ),
        "notes": "Same 2.04 m arena as the baseline; good first harder 6 x 6 world.",
    },
    {
        "file": "epuck_maze_8x8.wbt",
        "title": "e-puck Maze 8x8",
        "family": "perfect",
        "n": 8,
        "goal": (7, 7),
        "kind": "dfs",
        "seed": 352,
        "description": (
            "8 x 8 perfect maze (recursive backtracker, seed 352), 64 cells and "
            "a long winding corridor with no loops."
        ),
        "notes": "First larger grid; 2.72 m arena.",
    },
    {
        "file": "epuck_maze_8x8_loops.wbt",
        "title": "e-puck Maze 8x8 Loops",
        "family": "loops",
        "n": 8,
        "goal": (7, 7),
        "kind": "loops",
        "seed": 352,
        "loops": 12,
        "min_shortest": 51,
        "description": (
            "8 x 8 braided, loop-rich maze: the 8 x 8 seed-352 layout with 12 "
            "extra openings (dead-end walls first, then other closed walls), "
            "giving 12 independent cycles, many alternative routes and a still-"
            "long shortest route."
        ),
        "notes": "Loop-rich counterpart to epuck_maze_8x8.wbt; tests route choice/replanning.",
    },
    {
        "file": "epuck_maze_9x9_spiral.wbt",
        "title": "e-puck Maze 9x9 Spiral",
        "family": "spiral",
        "n": 9,
        "goal": (4, 4),
        "kind": "spiral",
        "description": (
            "9 x 9 single-corridor spiral maze: one Hamiltonian path visits all "
            "81 cells from start (0,0) to the centre cell (4,4); no cycles and no "
            "branches, so the robot must wind through four concentric rings."
        ),
        "notes": "Goal is the centre cell (4,4), not the opposite corner.",
    },
    {
        "file": "epuck_maze_9x9_rooms.wbt",
        "title": "e-puck Maze 9x9 Rooms",
        "family": "rooms",
        "n": 9,
        "goal": (8, 8),
        "kind": "rooms",
        "seed": 300,
        "room_size": 3,
        "description": (
            "9 x 9 chambers-and-pillars maze: nine 3 x 3 rooms, each with an "
            "enclosed central pillar cell, joined by single-cell doorways in a "
            "perfect 3 x 3 room-level maze. Open rooms, wide sight lines and a "
            "loop inside every room."
        ),
        "notes": "Wide rooms with central pillar cells; strong structural contrast to corridor mazes.",
    },
    {
        "file": "epuck_maze_10x10.wbt",
        "title": "e-puck Maze 10x10",
        "family": "perfect",
        "n": 10,
        "goal": (9, 9),
        "kind": "dfs",
        "seed": 112,
        "description": (
            "10 x 10 perfect maze (recursive backtracker, seed 112), 100 cells; "
            "3.40 m arena."
        ),
        "notes": "Mid-size perfect maze before the 12 x 12 world.",
    },
    {
        "file": "epuck_maze_12x12.wbt",
        "title": "e-puck Maze 12x12",
        "family": "perfect",
        "n": 12,
        "goal": (11, 11),
        "kind": "dfs",
        "seed": 38,
        "description": (
            "12 x 12 perfect maze (recursive backtracker, seed 38), 144 cells; "
            "largest generated world at a 4.08 m arena size."
        ),
        "notes": "Largest grid; expect much longer episodes and training than 6 x 6.",
    },
]


# ---------------------------------------------------------------------------
# Grid / edge helpers
# ---------------------------------------------------------------------------
Cell = tuple[int, int]
Edge = tuple[str, int, int]  # ('v', boundary_x, cell_y) or ('h', cell_x, boundary_y)


def cell_center(cell: Cell, n: int) -> tuple[float, float]:
    """World (x, y) of a cell centre in an n x n arena centred on the origin."""
    return (
        (cell[0] - (n - 1) / 2.0) * PITCH,
        (cell[1] - (n - 1) / 2.0) * PITCH,
    )


def all_internal_edges(n: int) -> set[Edge]:
    vertical = {("v", vx, cy) for vx in range(1, n) for cy in range(n)}
    horizontal = {("h", cx, hy) for cx in range(n) for hy in range(1, n)}
    return vertical | horizontal


def edge_between(a: Cell, b: Cell) -> Edge:
    """Interior edge separating orthogonally adjacent cells a and b."""
    ax, ay = a
    bx, by = b
    if bx == ax + 1 and by == ay:
        return ("v", bx, ay)
    if bx == ax - 1 and by == ay:
        return ("v", ax, ay)
    if bx == ax and by == ay + 1:
        return ("h", ax, by)
    if bx == ax and by == ay - 1:
        return ("h", ax, ay)
    raise ValueError(f"cells are not orthogonally adjacent: {a} -> {b}")


def edge_cells(edge: Edge) -> tuple[Cell, Cell]:
    """The two cells on either side of an interior edge."""
    kind, a, b = edge
    if kind == "v":
        return (a - 1, b), (a, b)
    if kind == "h":
        return (a, b - 1), (a, b)
    raise ValueError(f"bad edge kind: {edge!r}")


def build_adjacency(
    n: int,
    open_edges: set[Edge],
    blocked: frozenset[Cell] | set[Cell] = frozenset(),
) -> dict[Cell, list[Cell]]:
    """Adjacency of accessible cells; blocked cells are omitted entirely."""
    blocked = set(blocked)
    adj: dict[Cell, list[Cell]] = {
        (x, y): []
        for y in range(n)
        for x in range(n)
        if (x, y) not in blocked
    }
    for edge in open_edges:
        c1, c2 = edge_cells(edge)
        if c1 in adj and c2 in adj:
            adj[c1].append(c2)
            adj[c2].append(c1)
    return adj


# ---------------------------------------------------------------------------
# Maze generators
# ---------------------------------------------------------------------------
def generate_dfs_maze(n: int, seed: int) -> set[Edge]:
    """Perfect maze by randomized recursive backtracker (DFS) from (0, 0)."""
    rng = random.Random(seed)
    start = (0, 0)
    visited = {start}
    stack = [start]
    open_edges: set[Edge] = set()
    while stack:
        cell = stack[-1]
        neighbours = []
        for dx, dy in DIRS:
            nb = (cell[0] + dx, cell[1] + dy)
            if 0 <= nb[0] < n and 0 <= nb[1] < n and nb not in visited:
                neighbours.append(nb)
        if not neighbours:
            stack.pop()
            continue
        nb = rng.choice(neighbours)
        visited.add(nb)
        open_edges.add(edge_between(cell, nb))
        stack.append(nb)
    return open_edges


def generate_loops_maze(
    n: int,
    seed: int,
    loops: int,
    min_shortest: int | None = None,
) -> tuple[set[Edge], list[Edge]]:
    """Start from a perfect maze and open extra dead-end walls to add loops.

    Every added wall removal creates one independent cycle because the graph is
    already connected. Candidates are drawn from dead-end cells first (until
    the attempt budget runs out), then from any still-closed wall. Deterministic
    for a given seed / loop count.
    """
    open_edges = generate_dfs_maze(n, seed)
    rng = random.Random(seed * 7919 + loops)
    all_edges = all_internal_edges(n)
    goal = (n - 1, n - 1)
    added: list[Edge] = []

    for attempt in range(20000):
        if len(added) >= loops:
            break
        adj = build_adjacency(n, open_edges)
        dead_ends = [cell for cell, nb in adj.items() if len(nb) == 1]
        candidates: list[Edge] = []
        if dead_ends and attempt < loops * 3:
            for cell in dead_ends:
                for dx, dy in DIRS:
                    nb = (cell[0] + dx, cell[1] + dy)
                    if 0 <= nb[0] < n and 0 <= nb[1] < n:
                        edge = edge_between(cell, nb)
                        if edge not in open_edges:
                            candidates.append(edge)
        if not candidates:
            closed = sorted(all_edges - open_edges)
            if not closed:
                break
            candidates = [rng.choice(closed)]
        edge = rng.choice(candidates)
        trial = set(open_edges)
        trial.add(edge)
        if min_shortest is not None:
            shortest = shortest_macro_path(n, trial, goal)
            if shortest is None or shortest["macro_steps"] < min_shortest:
                continue
        open_edges = trial
        added.append(edge)

    if len(added) != loops:
        raise RuntimeError(
            f"could only add {len(added)} of {loops} loops for n={n} seed={seed} "
            f"(min_shortest={min_shortest})"
        )
    return open_edges, added


def _ring_cells(n: int, ring: int) -> list[Cell]:
    """Clockwise ring cells starting at bottom-left and going east."""
    lo, hi = ring, n - 1 - ring
    if lo == hi:
        return [(lo, lo)]
    cells: list[Cell] = []
    cells.extend((x, lo) for x in range(lo, hi + 1))
    cells.extend((hi, y) for y in range(lo + 1, hi + 1))
    cells.extend((x, hi) for x in range(hi - 1, lo - 1, -1))
    cells.extend((lo, y) for y in range(hi - 1, lo, -1))
    return cells


def _ring_is_corner(n: int, ring: int, cell: Cell) -> bool:
    lo, hi = ring, n - 1 - ring
    return cell[0] in (lo, hi) and cell[1] in (lo, hi)


def _ring_inward_neighbour(n: int, ring: int, cell: Cell) -> Cell:
    """Orthogonal neighbour one ring closer to the centre (cell must not be a corner)."""
    lo, hi = ring, n - 1 - ring
    x, y = cell
    if y == lo and lo < x < hi:
        return (x, y + 1)
    if x == hi and lo < y < hi:
        return (x - 1, y)
    if y == hi and lo < x < hi:
        return (x, y - 1)
    if x == lo and lo < y < hi:
        return (x + 1, y)
    raise ValueError(f"ring corner has no inward neighbour: ring={ring}, cell={cell}")


def generate_spiral_maze(n: int) -> tuple[set[Edge], list[dict], Cell]:
    """Odd n only: a single Hamiltonian spiral path from (0, 0) to the centre.

    Each concentric ring is traversed all the way around, with one ring edge cut
    at the entry cell and one inward gap at the far end. The result is a path
    graph covering every cell exactly once (start and centre have degree 1,
    every other cell degree 2).
    """
    if n % 2 != 1 or n < 5:
        raise ValueError("spiral maze needs an odd n >= 5")
    rings_total = (n - 1) // 2
    open_edges: set[Edge] = set()
    ring_info: list[dict] = []
    entry: Cell = (0, 0)

    for ring in range(rings_total):
        cycle = _ring_cells(n, ring)
        length = len(cycle)
        entry_index = cycle.index(entry)
        options: list[tuple[int, Cell]] = []
        for step in (+1, -1):
            exit_cell = cycle[(entry_index - step) % length]
            if not _ring_is_corner(n, ring, exit_cell):
                options.append((step, exit_cell))
        if not options:
            raise RuntimeError(f"no valid exit for ring {ring}")
        # Prefer clockwise (+1) traversal; fall back to the other direction.
        step, exit_cell = next((opt for opt in options if opt[0] == +1), options[0])

        path_cells: list[Cell] = []
        i = entry_index
        while True:
            path_cells.append(cycle[i])
            if cycle[i] == exit_cell:
                break
            i = (i + step) % length
        if len(path_cells) != length:
            raise RuntimeError("ring traversal did not cover the full ring")
        for a, b in zip(path_cells, path_cells[1:]):
            open_edges.add(edge_between(a, b))

        next_entry = _ring_inward_neighbour(n, ring, exit_cell)
        open_edges.add(edge_between(exit_cell, next_entry))
        ring_info.append(
            {
                "ring": ring,
                "ring_cells": length,
                "entry": list(entry),
                "exit": list(exit_cell),
                "next_entry": list(next_entry),
                "direction": "clockwise" if step == +1 else "counterclockwise",
            }
        )
        entry = next_entry

    center = (n // 2, n // 2)
    if entry != center:
        raise RuntimeError(f"spiral did not end at centre: {entry} != {center}")
    return open_edges, ring_info, center


def generate_rooms_maze(
    n: int, room_size: int, seed: int
) -> tuple[set[Edge], set[Cell], list[dict]]:
    """Rooms-and-pillars maze.

    Each room is ``room_size x room_size``; its centre cell is a blocked pillar
    (all four surrounding walls stay closed + a solid pillar box is drawn). The
    rooms are joined by one-cell doorways at the middle of shared walls along a
    perfect DFS maze on the room grid.
    """
    if n % room_size != 0:
        raise ValueError("n must be a multiple of room_size")
    rooms_per_side = n // room_size
    rng = random.Random(seed)

    # Perfect DFS over rooms, starting at room (0, 0).
    visited = {(0, 0)}
    stack = [(0, 0)]
    doors: list[tuple[Cell, Cell]] = []
    while stack:
        room = stack[-1]
        neighbours = []
        for dx, dy in DIRS:
            nb = (room[0] + dx, room[1] + dy)
            if (
                0 <= nb[0] < rooms_per_side
                and 0 <= nb[1] < rooms_per_side
                and nb not in visited
            ):
                neighbours.append(nb)
        if not neighbours:
            stack.pop()
            continue
        nb = rng.choice(neighbours)
        visited.add(nb)
        doors.append((room, nb))
        stack.append(nb)

    open_edges: set[Edge] = set()
    pillars: set[Cell] = set()

    # Open the interior of each room, except edges touching its central pillar.
    for ry in range(rooms_per_side):
        for rx in range(rooms_per_side):
            x0, y0 = rx * room_size, ry * room_size
            pillar = (x0 + room_size // 2, y0 + room_size // 2)
            pillars.add(pillar)
            for y in range(y0, y0 + room_size):
                for x in range(x0, x0 + room_size):
                    cell = (x, y)
                    if cell == pillar:
                        continue
                    for dx, dy in ((1, 0), (0, 1)):
                        nb = (x + dx, y + dy)
                        if (
                            nb[0] <= x0 + room_size - 1
                            and nb[1] <= y0 + room_size - 1
                            and nb != pillar
                        ):
                            open_edges.add(edge_between(cell, nb))

    # One-cell doors between adjacent rooms, at the middle of the shared side.
    door_edges: list[Edge] = []
    for a, b in doors:
        if a[0] != b[0]:
            left = a if a[0] < b[0] else b
            y = left[1] * room_size + room_size // 2
            p = (left[0] * room_size + room_size - 1, y)
            q = ((left[0] + 1) * room_size, y)
        else:
            lower = a if a[1] < b[1] else b
            x = lower[0] * room_size + room_size // 2
            p = (x, lower[1] * room_size + room_size - 1)
            q = (x, (lower[1] + 1) * room_size)
        edge = edge_between(p, q)
        open_edges.add(edge)
        door_edges.append(edge)

    for door in door_edges:
        c1, c2 = edge_cells(door)
        if c1 in pillars or c2 in pillars:
            raise RuntimeError(f"door touches pillar: {door}")
    return open_edges, pillars, [list(d) for d in doors]


# ---------------------------------------------------------------------------
# Analysis: connectivity, graph counts, exact shortest macro route
# ---------------------------------------------------------------------------
def shortest_macro_path(
    n: int,
    open_edges: set[Edge],
    goal: Cell,
    blocked: frozenset[Cell] | set[Cell] = frozenset(),
    start: Cell = (0, 0),
    heading0: int = 0,
) -> dict | None:
    """Shortest macro-action route using F (forward), L, R, B at unit cost.

    BFS over (cell, heading). Returns the action string, counts and the list of
    cells visited by the forward actions (may repeat a cell only if a future
    layout makes a loop through another heading optimal).
    """
    adj = build_adjacency(n, open_edges, blocked)
    if start not in adj or goal not in adj:
        return None
    start_state = (start[0], start[1], heading0)
    prev: dict[tuple[int, int, int], tuple[tuple[int, int, int], str] | None] = {
        start_state: None
    }
    queue = deque([start_state])
    goal_state = None
    while queue:
        x, y, heading = queue.popleft()
        if (x, y) == goal:
            goal_state = (x, y, heading)
            break
        dx, dy = DIRS[heading]
        nb = (x + dx, y + dy)
        if nb in adj[(x, y)]:
            ns = (nb[0], nb[1], heading)
            if ns not in prev:
                prev[ns] = ((x, y, heading), "F")
                queue.append(ns)
        for action, nh in (("L", (heading + 1) % 4), ("R", (heading - 1) % 4), ("B", (heading + 2) % 4)):
            ns = (x, y, nh)
            if ns not in prev:
                prev[ns] = ((x, y, heading), action)
                queue.append(ns)

    if goal_state is None:
        return None

    actions_rev: list[str] = []
    state = goal_state
    while prev[state] is not None:
        prev_state, action = prev[state]
        actions_rev.append(action)
        state = prev_state
    actions = "".join(reversed(actions_rev))

    route: list[list[int]] = [list(start)]
    heading = heading0
    cx, cy = start
    for action in actions:
        if action == "F":
            dx, dy = DIRS[heading]
            cx, cy = cx + dx, cy + dy
            route.append([cx, cy])
        elif action == "L":
            heading = (heading + 1) % 4
        elif action == "R":
            heading = (heading - 1) % 4
        elif action == "B":
            heading = (heading + 2) % 4
        else:
            raise AssertionError(action)

    forward_moves = actions.count("F")
    return {
        "macro_steps": len(actions),
        "forward_moves": forward_moves,
        "turn_actions": len(actions) - forward_moves,
        "actions": actions,
        "route_cells": route,
        "final_heading": DIR_NAMES[goal_state[2]],
    }


def analyze_layout(
    n: int,
    open_edges: set[Edge],
    goal: Cell,
    blocked: frozenset[Cell] | set[Cell] = frozenset(),
) -> dict:
    """Validate graph invariants and collect geometry statistics."""
    blocked = set(blocked)
    all_edges = all_internal_edges(n)
    if not open_edges <= all_edges:
        bad = sorted(open_edges - all_edges)
        raise ValueError(f"open edges outside interior: {bad}")
    for edge in open_edges:
        c1, c2 = edge_cells(edge)
        if c1 in blocked or c2 in blocked:
            raise ValueError(f"open edge touches a blocked cell: {edge}")

    adj = build_adjacency(n, open_edges, blocked)
    start = (0, 0)
    if start not in adj or goal not in adj:
        raise ValueError("start or goal is blocked")

    reached = {start}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        for nb in adj[cell]:
            if nb not in reached:
                reached.add(nb)
                queue.append(nb)
    if len(reached) != len(adj):
        raise ValueError(f"layout not fully connected: {len(reached)}/{len(adj)} cells reachable")

    walls = all_edges - open_edges
    v_walls = sorted((e for e in walls if e[0] == "v"), key=lambda e: (e[2], e[1]))
    h_walls = sorted((e for e in walls if e[0] == "h"), key=lambda e: (e[2], e[1]))

    shortest = shortest_macro_path(n, open_edges, goal, blocked)
    if shortest is None:
        raise ValueError("goal unreachable")

    return {
        "open_edges": open_edges,
        "walls": walls,
        "v_walls": v_walls,
        "h_walls": h_walls,
        "blocked": blocked,
        "adj": adj,
        "accessible_cells": len(adj),
        "open_edge_count": len(open_edges),
        "cycles": len(open_edges) - len(adj) + 1,
        "dead_ends": sum(1 for nb in adj.values() if len(nb) == 1),
        "junction_cells": sum(1 for nb in adj.values() if len(nb) >= 3),
        "shortest": shortest,
        "goal": goal,
    }


# ---------------------------------------------------------------------------
# Webots world rendering
# ---------------------------------------------------------------------------
def fnum(value: float) -> str:
    """Short fixed-point number for .wbt fields (exact at 2 decimals)."""
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


WALL_APPEARANCE = """      appearance PBRAppearance {
        baseColor 0.08 0.18 0.30
        roughness 0.55
        metalness 0.05
      }"""


def wall_solid(edge: Edge, n: int) -> str:
    kind, a, b = edge
    if kind == "v":
        vx, cy = a, b
        x, y = cell_center((vx - 0.5, cy), n)
        name = f"maze_wall_v_{vx}_{cy}"
        def_name = f"BOX_V_{vx}_{cy}"
        size = f"{fnum(WALL_THICKNESS)} {fnum(PITCH)} {fnum(WALL_HEIGHT)}"
    else:
        cx, hy = a, b
        x, y = cell_center((cx, hy - 0.5), n)
        name = f"maze_wall_h_{cx}_{hy}"
        def_name = f"BOX_H_{cx}_{hy}"
        size = f"{fnum(PITCH)} {fnum(WALL_THICKNESS)} {fnum(WALL_HEIGHT)}"
    return f"""Solid {{
  translation {fnum(x)} {fnum(y)} 0.06
  name "{name}"
  children [
    Shape {{
{WALL_APPEARANCE}
      geometry DEF {def_name} Box {{
        size {size}
      }}
    }}
  ]
  boundingObject USE {def_name}
}}
"""


def pillar_solid(cell: Cell, n: int) -> str:
    x, y = cell_center(cell, n)
    cx, cy = cell
    name = f"maze_pillar_{cx}_{cy}"
    def_name = f"PILLAR_{cx}_{cy}"
    inner = PITCH - WALL_THICKNESS  # 0.30 m, flush with the surrounding wall faces
    return f"""Solid {{
  translation {fnum(x)} {fnum(y)} 0.06
  name "{name}"
  children [
    Shape {{
{WALL_APPEARANCE}
      geometry DEF {def_name} Box {{
        size {fnum(inner)} {fnum(inner)} {fnum(WALL_HEIGHT)}
      }}
    }}
  ]
  boundingObject USE {def_name}
}}
"""


def pad_solid(cell: Cell, n: int, name: str, color: str) -> str:
    x, y = cell_center(cell, n)
    return f"""Solid {{
  translation {fnum(x)} {fnum(y)} 0.0005
  name "{name}"
  children [
    Shape {{
      appearance PBRAppearance {{
        baseColor {color}
        roughness 0.8
        metalness 0
      }}
      geometry Cylinder {{
        height 0.001
        radius 0.085
      }}
    }}
  ]
}}
"""


def build_world_text(spec: dict, layout: dict) -> str:
    n = spec["n"]
    floor = n * PITCH
    view_z = round(3.8 * n / 6.0, 2)
    start_xy = cell_center((0, 0), n)
    goal = layout["goal"]
    goal_xy = cell_center(goal, n)
    shortest = layout["shortest"]

    blocks: list[str] = []
    blocks.append(
        f"""#VRML_SIM R2027a utf8

EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2027a/projects/objects/backgrounds/protos/TexturedBackground.proto"
EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2027a/projects/objects/backgrounds/protos/TexturedBackgroundLight.proto"
EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2027a/projects/objects/floors/protos/RectangleArena.proto"
EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2027a/projects/robots/gctronic/e-puck/protos/E-puck.proto"

WorldInfo {{
  info [
    "e-puck maze project"
    "{spec['description']}"
    "Grid: {n} x {n} cells, cell pitch {fnum(PITCH)} m, corridor clear width {fnum(CORRIDOR_CLEAR_WIDTH)} m."
    "Start: blue pad at cell (0, 0), world ({fnum(start_xy[0])}, {fnum(start_xy[1])}), heading east."
    "Goal: green pad at cell ({goal[0]}, {goal[1]}), world ({fnum(goal_xy[0])}, {fnum(goal_xy[1])})."
    "Shortest macro route: {shortest['forward_moves']} forward + {shortest['turn_actions']} turn actions = {shortest['macro_steps']} macros."
  ]
  title "{spec['title']}"
  basicTimeStep {BASIC_TIME_STEP_MS}
}}
Viewpoint {{
  orientation 0 1 0 1.570796
  position 0 0 {fnum(view_z)}
  fieldOfView 0.95
}}
TexturedBackground {{
}}
TexturedBackgroundLight {{
}}
RectangleArena {{
  name "maze arena"
  floorSize {fnum(floor)} {fnum(floor)}
  floorTileSize {fnum(floor)} {fnum(floor)}
  floorAppearance PBRAppearance {{
    baseColor 0.82 0.83 0.85
    roughness 0.9
    metalness 0
  }}
  wallThickness {fnum(WALL_THICKNESS)}
  wallHeight {fnum(WALL_HEIGHT)}
  wallAppearance PBRAppearance {{
    baseColor 0.08 0.18 0.30
    roughness 0.55
    metalness 0.05
  }}
}}
"""
    )
    blocks.append(pad_solid((0, 0), n, "start pad", "0.12 0.42 0.85"))
    blocks.append(pad_solid(goal, n, "goal pad", "0.10 0.70 0.35"))

    for edge in layout["v_walls"]:
        blocks.append(wall_solid(edge, n))
    for edge in layout["h_walls"]:
        blocks.append(wall_solid(edge, n))
    for cell in sorted(layout["blocked"], key=lambda c: (c[1], c[0])):
        blocks.append(pillar_solid(cell, n))

    blocks.append(
        f"""DEF EPUCK E-puck {{
  translation {fnum(start_xy[0])} {fnum(start_xy[1])} 0
  rotation 0 0 1 0
  name "e-puck"
  supervisor TRUE
  controller "epuck_maze"
  window "<none>"
}}
"""
    )
    return "\n".join(blocks)


# ---------------------------------------------------------------------------
# Building each layout from a spec
# ---------------------------------------------------------------------------
def build_layout(spec: dict) -> tuple[dict, dict]:
    """Return (layout analysis, generator metadata) for one new world spec."""
    n = spec["n"]
    goal = tuple(spec["goal"])
    kind = spec["kind"]

    if kind == "dfs":
        open_edges = generate_dfs_maze(n, spec["seed"])
        blocked: set[Cell] = set()
        gen_info = {"algorithm": "recursive_backtracker_dfs", "seed": spec["seed"]}
        layout = analyze_layout(n, open_edges, goal, blocked)
        assert layout["cycles"] == 0, "DFS maze must be a tree"
        assert layout["accessible_cells"] == n * n
        assert layout["open_edge_count"] == n * n - 1
    elif kind == "loops":
        open_edges, added = generate_loops_maze(
            n, spec["seed"], spec["loops"], spec.get("min_shortest")
        )
        blocked = set()
        gen_info = {
            "algorithm": "braided_dfs_extra_openings",
            "seed": spec["seed"],
            "extra_openings": spec["loops"],
            "min_shortest_macro_steps": spec.get("min_shortest"),
            "added_openings": [dict(kind=e[0], a=e[1], b=e[2]) for e in added],
        }
        layout = analyze_layout(n, open_edges, goal, blocked)
        assert layout["cycles"] == spec["loops"], "each added opening must add one cycle"
        assert layout["accessible_cells"] == n * n
    elif kind == "spiral":
        open_edges, ring_info, center = generate_spiral_maze(n)
        if goal != center:
            raise ValueError("spiral goal must be its centre cell")
        blocked = set()
        gen_info = {
            "algorithm": "concentric_ring_spiral_hamiltonian_path",
            "rings": ring_info,
        }
        layout = analyze_layout(n, open_edges, goal, blocked)
        assert layout["cycles"] == 0
        assert layout["accessible_cells"] == n * n
        assert layout["open_edge_count"] == n * n - 1
        assert layout["dead_ends"] == 2
        assert layout["junction_cells"] == 0
        assert layout["shortest"]["forward_moves"] == n * n - 1
    elif kind == "rooms":
        room_size = spec["room_size"]
        open_edges, pillars, doors = generate_rooms_maze(n, room_size, spec["seed"])
        blocked = pillars
        gen_info = {
            "algorithm": "rooms_and_pillars",
            "seed": spec["seed"],
            "room_size_cells": room_size,
            "rooms_per_side": n // room_size,
            "doors": doors,
        }
        layout = analyze_layout(n, open_edges, goal, blocked)
        rooms = (n // room_size) ** 2
        assert layout["accessible_cells"] == n * n - len(pillars)
        assert layout["cycles"] == rooms, "expected one independent loop per room"
    else:
        raise ValueError(f"unknown maze kind: {kind!r}")

    return layout, gen_info


# ---------------------------------------------------------------------------
# Existing baseline world (read-only)
# ---------------------------------------------------------------------------
def read_existing_world() -> dict:
    """Parse the original worlds/epuck_maze.wbt and build its manifest entry."""
    path = WORLDS_DIR / "epuck_maze.wbt"
    text = path.read_text(encoding="utf-8")

    floor_match = re.search(r"floorSize\s+([\d.]+)\s+([\d.]+)", text)
    if not floor_match:
        raise ValueError("cannot read floorSize from existing world")
    floor = float(floor_match.group(1))
    n = int(round(floor / PITCH))
    if abs(n * PITCH - floor) > 1e-6:
        raise ValueError("existing floor size is not a whole number of cells")

    wall_pattern = re.compile(
        r'name\s+"maze_wall_([vh])_(\d+)_(\d+)"'
    )
    walls: set[Edge] = set()
    for match in wall_pattern.finditer(text):
        walls.add((match.group(1), int(match.group(2)), int(match.group(3))))
    if not walls <= all_internal_edges(n):
        raise ValueError("existing world has walls outside the grid")

    def parse_pad(name: str) -> Cell:
        pattern = re.compile(
            r'Solid\s*\{\s*translation\s+(-?[\d.]+)\s+(-?[\d.]+)\s+0\.0005\s+name\s+"'
            + re.escape(name)
            + r'"',
            re.S,
        )
        match = pattern.search(text)
        if not match:
            raise ValueError(f"cannot find {name!r} in existing world")
        wx, wy = float(match.group(1)), float(match.group(2))
        origin_x, origin_y = cell_center((0, 0), n)
        cx = int(round((wx - origin_x) / PITCH))
        cy = int(round((wy - origin_y) / PITCH))
        return (cx, cy)

    start = parse_pad("start pad")
    goal = parse_pad("goal pad")
    if start != (0, 0):
        raise ValueError(f"existing start pad is not at (0, 0): {start}")

    open_edges = all_internal_edges(n) - walls
    layout = analyze_layout(n, open_edges, goal, frozenset())
    if layout["cycles"] != 0:
        raise ValueError("existing 6 x 6 world was expected to be a perfect maze")

    title_match = re.search(r'title\s+"([^"]+)"', text)
    title = title_match.group(1) if title_match else "e-puck Maze"
    return {
        "file": path.name,
        "title": title,
        "family": "perfect",
        "description": "Original 6 x 6 perfect maze and default project world (kept unchanged).",
        "notes": "Baseline world; the archived 6 x 6 dataset and saved policy target this layout, and training-first controller defaults run on whichever maze world is loaded.",
        "generator": {
            "algorithm": "original_baseline_world_unchanged",
            "seed": None,
        },
        "n": n,
        "goal": goal,
        "layout": layout,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Manifest + README
# ---------------------------------------------------------------------------
def make_entry(
    *,
    file: str,
    title: str,
    family: str,
    description: str,
    notes: str,
    generator: dict,
    n: int,
    goal: Cell,
    layout: dict,
    sha256: str,
) -> dict:
    start_xy = cell_center((0, 0), n)
    goal_xy = cell_center(goal, n)
    floor = n * PITCH
    shortest = layout["shortest"]
    return {
        "id": file.removesuffix(".wbt").removeprefix("epuck_maze_"),
        "file": file,
        "title": title,
        "family": family,
        "description": description,
        "notes": notes,
        "generator": generator,
        "grid": {
            "cells_x": n,
            "cells_y": n,
            "cell_pitch_m": PITCH,
            "floor_size_m": [round(floor, 4), round(floor, 4)],
            "corridor_clear_width_m": round(CORRIDOR_CLEAR_WIDTH, 4),
        },
        "walls": {
            "thickness_m": WALL_THICKNESS,
            "height_m": WALL_HEIGHT,
            "interior_count": len(layout["v_walls"]) + len(layout["h_walls"]),
            "vertical_count": len(layout["v_walls"]),
            "horizontal_count": len(layout["h_walls"]),
        },
        "start": {
            "cell": [0, 0],
            "xy_m": [round(start_xy[0], 4), round(start_xy[1], 4)],
            "heading": "east",
        },
        "goal": {
            "cell": [goal[0], goal[1]],
            "xy_m": [round(goal_xy[0], 4), round(goal_xy[1], 4)],
        },
        "blocked_cells": [
            [c[0], c[1]] for c in sorted(layout["blocked"], key=lambda c: (c[1], c[0]))
        ],
        "graph": {
            "connected": True,
            "accessible_cells": layout["accessible_cells"],
            "blocked_cells": n * n - layout["accessible_cells"],
            "open_edges": layout["open_edge_count"],
            "cycles": layout["cycles"],
            "dead_ends": layout["dead_ends"],
            "junction_cells": layout["junction_cells"],
        },
        "shortest_path": {
            "macro_steps": shortest["macro_steps"],
            "forward_moves": shortest["forward_moves"],
            "turn_actions": shortest["turn_actions"],
            "actions": shortest["actions"],
            "final_heading": shortest["final_heading"],
            "route_cells": shortest["route_cells"],
            "actions_legend": {"F": "forward 0.34 m", "L": "+90 deg", "R": "-90 deg", "B": "180 deg"},
            "method": "BFS over (cell, heading), every macro action costs 1",
        },
        "sha256": sha256,
    }


def render_worlds_readme(manifest: dict) -> str:
    entries = manifest["worlds"]
    lines: list[str] = []
    lines.append("# Additional e-puck maze worlds")
    lines.append("")
    lines.append(
        "This folder holds the original baseline world plus seven more demanding "
        "Webots R2027a worlds for the e-puck maze project. Everything here is "
        "deterministic: `python tools/generate_maze_worlds.py` recreates the "
        "seven new `.wbt` files, `maze_worlds.json` and this README. The "
        "original `epuck_maze.wbt` is only read, never overwritten."
    )
    lines.append("")
    lines.append("## Index")
    lines.append("")
    lines.append(
        "| World file | Type | Grid | Floor (m) | Goal cell | Accessible cells | "
        "Interior walls | Loops | Shortest route (F + T = macros) |"
    )
    lines.append("| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |")
    family_labels = {
        "perfect": "perfect maze",
        "loops": "braided / loops",
        "spiral": "spiral single path",
        "rooms": "rooms + pillars",
    }
    for e in entries:
        g = e["grid"]
        w = e["walls"]
        sp = e["shortest_path"]
        lines.append(
            f"| `{e['file']}` | {family_labels.get(e['family'], e['family'])} | "
            f"{g['cells_x']} x {g['cells_y']} | {g['floor_size_m'][0]:.2f} | "
            f"({e['goal']['cell'][0]}, {e['goal']['cell'][1]}) | "
            f"{e['graph']['accessible_cells']} | {w['interior_count']} | "
            f"{e['graph']['cycles']} | {sp['forward_moves']} + "
            f"{sp['turn_actions']} = **{sp['macro_steps']}** |"
        )
    lines.append("")
    lines.append("## What each world adds")
    lines.append("")
    for e in entries:
        sp = e["shortest_path"]
        lines.append(
            f"- **`{e['file']}`** ({e['family']}, floor {e['grid']['floor_size_m'][0]:.2f} m): "
            f"{e['description']} Shortest route: {sp['macro_steps']} macro actions "
            f"({sp['forward_moves']} forward + {sp['turn_actions']} turns); "
            f"goal cell ({e['goal']['cell'][0]}, {e['goal']['cell'][1]}). "
            f"{e['notes']}"
        )
    lines.append("")
    lines.append("## Shared construction")
    lines.append("")
    lines.append("- **Robot**: official Webots `E-puck` PROTO, `supervisor TRUE`, controller `epuck_maze`, start at cell `(0, 0)` heading east.")
    lines.append("- **Grid**: square cells, cell pitch 0.34 m, corridor clear width 0.30 m; floor size = cells x 0.34 m, centred on the world origin.")
    lines.append("- **Walls**: 0.04 m thick, 0.12 m high, same dark-blue PBR appearance as the baseline; slab walls sit on cell boundaries, named `maze_wall_v_<x>_<y>` / `maze_wall_h_<x>_<y>` using the same convention as `epuck_maze.wbt`.")
    lines.append("- **Pads**: blue start pad and green goal pad (radius 0.085 m) at the cells shown above; the green pad is what the camera's `vision_band` detects.")
    lines.append("- **Pillars** (rooms world only): the centre cell of every 3 x 3 room is blocked on all four sides by normal wall segments and filled with a 0.30 m x 0.30 m x 0.12 m `maze_pillar_<x>_<y>` box; blocked cells are listed in `maze_worlds.json`.")
    lines.append("- **Basic time step**: 32 ms. **Viewpoint**: top-down, height scaled with arena size.")
    lines.append("")
    lines.append("## Exact layout data")
    lines.append("")
    lines.append(
        "`maze_worlds.json` records for every world: file SHA-256, grid and floor "
        "size, start/goal cells and world coordinates, wall counts, all blocked "
        "cells, open-edge/cycle/dead-end/junction counts, generator seed / "
        "algorithm details, and the exact shortest macro route as an `F`/`L`/`R`/`B` "
        "action string plus `route_cells`. `F` = forward one 0.34 m cell, "
        "`L` = +90 deg, `R` = -90 deg, `B` = 180 deg."
    )
    lines.append("")
    lines.append("## Using these worlds with the controller")
    lines.append("")
    lines.append(
        "- The shipped `controllers/epuck_maze/config.json` is **training-first** "
        "(`mode: train`, `world: auto`, `run_tag: auto`). It reads the active "
        "Webots world (or `EPUCK_MAZE_WORLD`) and derives grid size, start/goal "
        "pads, walls and blocked pillar cells from the `.wbt` file, so any "
        "world above can be trained with no geometry edits. Each run writes a "
        "new `data/runs/train_<world_id>_<UTC>` folder, leaving the archived "
        "6 x 6 dataset and original runs untouched."
    )
    lines.append(
        "- Training episodes, epsilon decay and train/eval macro-step limits "
        "are `auto` and scale from the world's accessible cell count and "
        "shortest route (baseline 6 x 6 reproduces 55 episodes, decay 35, 75 "
        "training steps, 160 eval steps). `tools/analyze_run.py` resolves each "
        "run's world geometry from its `config_used.json`."
    )
    lines.append(
        "- Q-tables are maze-specific: train a fresh table on a world before "
        "evaluating it (set `EPUCK_MAZE_MODE=eval` and `EPUCK_MAZE_POLICY_PATH` "
        "to that run's `q_table.npz`). To reuse the archived best 6 x 6 policy, "
        "run `worlds/epuck_maze.wbt` with "
        "`EPUCK_MAZE_CONFIG=config_eval_6x6.json`."
    )
    lines.append(
        "- Goal cells are not always the opposite corner: `epuck_maze_9x9_spiral.wbt` "
        "ends at the centre cell `(4, 4)`; the other new worlds end at `(N-1, N-1)`. "
        "All worlds start at cell `(0, 0)` heading east, and every goal cell is "
        "recorded in `maze_worlds.json`."
    )
    lines.append(
        "- Larger perfect mazes have much longer shortest routes, so expect far "
        "longer episodes and training runs than the 6 x 6 baseline."
    )
    lines.append("")
    lines.append("## Regenerate")
    lines.append("")
    lines.append("```powershell")
    lines.append("cd C:\\Users\\HP\\Documents\\Webots\\epuck-maze")
    lines.append("python tools\\generate_maze_worlds.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    entries: list[dict] = []
    baseline = read_existing_world()
    entries.append(
        make_entry(
            file=baseline["file"],
            title=baseline["title"],
            family=baseline["family"],
            description=baseline["description"],
            notes=baseline["notes"],
            generator=baseline["generator"],
            n=baseline["n"],
            goal=baseline["goal"],
            layout=baseline["layout"],
            sha256=baseline["sha256"],
        )
    )

    for spec in SPECS:
        layout, gen_info = build_layout(spec)
        path = WORLDS_DIR / spec["file"]
        text = build_world_text(spec, layout)
        path.write_text(text, encoding="utf-8", newline="\n")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        entry = make_entry(
            file=spec["file"],
            title=spec["title"],
            family=spec["family"],
            description=spec["description"],
            notes=spec["notes"],
            generator=gen_info,
            n=spec["n"],
            goal=tuple(spec["goal"]),
            layout=layout,
            sha256=sha,
        )
        entries.append(entry)
        sp = entry["shortest_path"]
        print(
            f"{spec['file']}: {spec['n']}x{spec['n']} {spec['family']}, "
            f"{entry['graph']['accessible_cells']} accessible cells, "
            f"{entry['walls']['interior_count']} walls, {entry['graph']['cycles']} loops, "
            f"shortest {sp['forward_moves']}F + {sp['turn_actions']}T = {sp['macro_steps']} macros"
        )

    manifest = {
        "schema": "epuck_maze_worlds_v1",
        "generated_by": "tools/generate_maze_worlds.py",
        "note": "Deterministic Webots R2027a e-puck maze worlds. The original baseline file is read-only here.",
        "common": {
            "cell_pitch_m": PITCH,
            "wall_thickness_m": WALL_THICKNESS,
            "wall_height_m": WALL_HEIGHT,
            "corridor_clear_width_m": round(CORRIDOR_CLEAR_WIDTH, 4),
            "basic_time_step_ms": BASIC_TIME_STEP_MS,
            "robot_proto": "E-puck",
            "robot_controller": "epuck_maze",
            "robot_supervisor": True,
            "start_heading": "east",
            "actions": ["F (forward 0.34 m)", "L (+90 deg)", "R (-90 deg)", "B (180 deg)"],
        },
        "files": {
            "worlds_dir": "worlds/",
            "manifest": "worlds/maze_worlds.json",
            "readme": "worlds/README.md",
        },
        "worlds": entries,
    }
    (WORLDS_DIR / "maze_worlds.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (WORLDS_DIR / "README.md").write_text(
        render_worlds_readme(manifest), encoding="utf-8", newline="\n"
    )
    print(f"wrote {WORLDS_DIR / 'maze_worlds.json'}")
    print(f"wrote {WORLDS_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
