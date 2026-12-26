"""World geometry resolution shared by the controller and analysis tools.

Reads a Webots ``.wbt`` maze world directly (floor size, start/goal pads,
``maze_wall_*`` wall segments and ``maze_pillar_*`` blocks) and augments it
with metadata from ``worlds/maze_worlds.json`` when the file hash matches.

No Webots imports here: this module is safe to use from offline tools,
configuration loading and unit checks.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from pathlib import Path

DEFAULT_WORLD_REL = "worlds/epuck_maze.wbt"
DEFAULT_PITCH = 0.34
DEFAULT_WALL_THICKNESS = 0.04
DEFAULT_WALL_HEIGHT = 0.12

DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))  # east, north, west, south
DIR_NAMES = ("east", "north", "west", "south")

WALL_RE = re.compile(
    r"Solid\s*\{\s*translation\s+(-?[\d.]+)\s+(-?[\d.]+)\s+0\.06\s+name\s+\"maze_wall_([vh])_(\d+)_(\d+)\"",
    re.S,
)
PILLAR_RE = re.compile(
    r"Solid\s*\{\s*translation\s+(-?[\d.]+)\s+(-?[\d.]+)\s+0\.06\s+name\s+\"maze_pillar_(\d+)_(\d+)\"",
    re.S,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_world_manifest(project_root: Path) -> dict | None:
    path = project_root / "worlds" / "maze_worlds.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def manifest_entry_for(manifest: dict | None, world_path: Path) -> dict | None:
    if not manifest:
        return None
    name = world_path.name
    for entry in manifest.get("worlds", []):
        if entry.get("file") == name:
            return entry
    return None


def resolve_world_reference(
    world: str | Path | None,
    project_root: Path,
    manifest: dict | None = None,
) -> Path:
    """Resolve a world path, file name, stem or manifest id to a ``.wbt`` path."""
    manifest = manifest if manifest is not None else load_world_manifest(project_root)
    if world is None or str(world).strip() == "":
        world = DEFAULT_WORLD_REL
    text = str(world).strip()
    candidate = Path(text)
    if candidate.is_absolute():
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"World file not found: {candidate}")

    # Manifest id, e.g. "8x8" or "9x9_spiral".
    if manifest:
        for entry in manifest.get("worlds", []):
            if text in (entry.get("id"), entry.get("file"), Path(entry.get("file", "")).stem):
                path = project_root / "worlds" / entry["file"]
                if path.is_file():
                    return path.resolve()

    attempts = [
        project_root / text,
        project_root / "worlds" / text,
        project_root / "worlds" / f"{text}.wbt",
    ]
    for attempt in attempts:
        if attempt.is_file():
            return attempt.resolve()
    raise FileNotFoundError(
        f"World file not found for reference {world!r} under {project_root}"
    )


def _all_internal_edges(nx: int, ny: int) -> set[tuple[str, int, int]]:
    vertical = {("v", vx, cy) for vx in range(1, nx) for cy in range(ny)}
    horizontal = {("h", cx, hy) for cx in range(nx) for hy in range(1, ny)}
    return vertical | horizontal


def _edge_cells(edge: tuple[str, int, int]):
    kind, a, b = edge
    if kind == "v":
        return (a - 1, b), (a, b)
    return (a, b - 1), (a, b)


def _cell_center(cell: tuple[int, int], nx: int, ny: int, pitch: float, origin) -> tuple[float, float]:
    return (origin[0] + cell[0] * pitch, origin[1] + cell[1] * pitch)


def _shortest_plan_from_edges(
    open_edges: set[tuple[str, int, int]],
    blocked: set[tuple[int, int]],
    nx: int,
    ny: int,
    start: tuple[int, int],
    goal: tuple[int, int],
    start_heading: int = 0,
) -> dict | None:
    """Shortest macro path (F moves + 90 deg turns) by BFS on the cell graph."""
    adj: dict[tuple[int, int], list[tuple[tuple[int, int], int]]] = {
        (x, y): [] for y in range(ny) for x in range(nx) if (x, y) not in blocked
    }
    for edge in open_edges:
        c1, c2 = _edge_cells(edge)
        if c1 in adj and c2 in adj:
            dx, dy = c2[0] - c1[0], c2[1] - c1[1]
            d12 = DIRS.index((dx, dy))
            d21 = DIRS.index((-dx, -dy))
            adj[c1].append((c2, d12))
            adj[c2].append((c1, d21))
    if start not in adj or goal not in adj:
        return None
    prev: dict[tuple[int, int], tuple[tuple[int, int] | None, int | None]] = {start: (None, None)}
    queue = deque([start])
    found = False
    while queue:
        cell = queue.popleft()
        if cell == goal:
            found = True
            break
        for nb, d in sorted(adj[cell], key=lambda item: item[1]):
            if nb not in prev:
                prev[nb] = (cell, d)
                queue.append(nb)
    if not found:
        return None
    moves = []
    cell = goal
    while prev[cell][0] is not None:
        pc, d = prev[cell]
        moves.append((pc, d, cell))
        cell = pc
    moves.reverse()

    heading = start_heading
    actions: list[str] = []
    route: list[list[int]] = [[start[0], start[1]]]
    turns = 0
    for _, d, nxt in moves:
        diff = (d - heading) % 4
        if diff == 1:
            actions.append("L")
        elif diff == 3:
            actions.append("R")
        elif diff == 2:
            actions.extend(("L", "L"))
        turns += min(diff, 4 - diff)
        heading = d
        actions.append("F")
        route.append([nxt[0], nxt[1]])
    return {
        "forward_moves": len(moves),
        "turn_steps": turns,
        "macro_steps": len(moves) + turns,
        "actions": "".join(actions),
        "route_cells": route,
        "final_heading": DIR_NAMES[heading],
        "moves": [[[a, b], d, [c, e]] for (a, b), d, (c, e) in moves],
    }


def _plan_from_actions(actions: str, route_cells: list, start_heading: int = 0) -> dict:
    """Rebuild a canonical shortest-plan dict from manifest actions + route cells."""
    if not route_cells:
        raise ValueError("route_cells is empty")
    cur = (int(route_cells[0][0]), int(route_cells[0][1]))
    route: list[list[int]] = [[cur[0], cur[1]]]
    moves: list[tuple[tuple[int, int], int, tuple[int, int]]] = []
    heading = start_heading
    idx = 0
    for action in actions:
        if action == "L":
            heading = (heading + 1) % 4
        elif action == "R":
            heading = (heading - 1) % 4
        elif action == "B":
            heading = (heading + 2) % 4
        elif action == "F":
            idx += 1
            if idx >= len(route_cells):
                raise ValueError("route_cells has fewer cells than F actions")
            nxt = (int(route_cells[idx][0]), int(route_cells[idx][1]))
            dx, dy = DIRS[heading]
            if (nxt[0] - cur[0], nxt[1] - cur[1]) != (dx, dy):
                raise ValueError(f"route step {cur} -> {nxt} does not match heading {heading}")
            moves.append((cur, heading, nxt))
            cur = nxt
            route.append([cur[0], cur[1]])
        else:
            raise ValueError(f"Unknown macro action in shortest route: {action!r}")
    if idx != len(route_cells) - 1:
        raise ValueError("route_cells has extra cells after the last F action")
    return {
        "forward_moves": len(moves),
        "turn_steps": sum(1 for action in actions if action != "F"),
        "macro_steps": len(actions),
        "actions": actions,
        "route_cells": route,
        "final_heading": DIR_NAMES[heading],
        "moves": moves,
    }


def parse_world_file(world_path: Path, pitch: float = DEFAULT_PITCH) -> dict:
    """Parse a generated maze ``.wbt`` file into pure geometry and graph data."""
    path = Path(world_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"World file not found: {path}")
    text = path.read_text(encoding="utf-8")

    floor_match = re.search(r"floorSize\s+([\d.]+)\s+([\d.]+)", text)
    if not floor_match:
        raise ValueError(f"Cannot read RectangleArena floorSize from {path}")
    fx, fy = float(floor_match.group(1)), float(floor_match.group(2))
    nx, ny = int(round(fx / pitch)), int(round(fy / pitch))
    if nx < 1 or ny < 1 or abs(nx * pitch - fx) > 1e-6 or abs(ny * pitch - fy) > 1e-6:
        raise ValueError(
            f"Floor size {fx} x {fy} in {path} is not a whole number of {pitch} m cells"
        )

    basic_match = re.search(r"basicTimeStep\s+(\d+)", text)
    basic_ms = int(basic_match.group(1)) if basic_match else 32
    title_match = re.search(r'title\s+"([^"]+)"', text)
    title = title_match.group(1) if title_match else path.stem

    origin = (-(nx - 1) / 2.0 * pitch, -(ny - 1) / 2.0 * pitch)

    def parse_pad(name: str) -> tuple[float, float]:
        pattern = re.compile(
            r"Solid\s*\{\s*translation\s+(-?[\d.]+)\s+(-?[\d.]+)\s+0\.0005\s+name\s+\""
            + re.escape(name)
            + r"\"",
            re.S,
        )
        match = pattern.search(text)
        if not match:
            raise ValueError(f"Pad {name!r} not found in {path}")
        return float(match.group(1)), float(match.group(2))

    start_xy = parse_pad("start pad")
    goal_xy = parse_pad("goal pad")

    def to_cell(xy: tuple[float, float], label: str) -> tuple[int, int]:
        x, y = xy
        cx = int(round((x - origin[0]) / pitch))
        cy = int(round((y - origin[1]) / pitch))
        if not (0 <= cx < nx and 0 <= cy < ny):
            raise ValueError(f"{label} {xy} maps outside the {nx} x {ny} grid in {path}")
        ex, ey = origin[0] + cx * pitch, origin[1] + cy * pitch
        if abs(x - ex) > 1e-4 or abs(y - ey) > 1e-4:
            raise ValueError(f"{label} {xy} is not on a cell centre in {path}")
        return cx, cy

    start_cell = to_cell(start_xy, "start pad")
    goal_cell = to_cell(goal_xy, "goal pad")

    walls: list[dict] = []
    wall_edges: set[tuple[str, int, int]] = set()
    for match in WALL_RE.finditer(text):
        x, y = float(match.group(1)), float(match.group(2))
        kind, a, b = match.group(3), int(match.group(4)), int(match.group(5))
        walls.append({"x": x, "y": y, "kind": kind, "a": a, "b": b})
        wall_edges.add((kind, a, b))

    all_edges = _all_internal_edges(nx, ny)
    outside = wall_edges - all_edges
    if outside:
        raise ValueError(f"Walls outside the {nx} x {ny} grid in {path}: {sorted(outside)[:5]}")

    blocked: set[tuple[int, int]] = set()
    for match in PILLAR_RE.finditer(text):
        cx, cy = int(match.group(3)), int(match.group(4))
        if not (0 <= cx < nx and 0 <= cy < ny):
            raise ValueError(f"Pillar cell {(cx, cy)} outside grid in {path}")
        blocked.add((cx, cy))

    open_edges = all_edges - wall_edges
    for edge in open_edges:
        c1, c2 = _edge_cells(edge)
        if c1 in blocked or c2 in blocked:
            raise ValueError(f"Open edge {edge} touches a blocked pillar cell in {path}")

    if start_cell in blocked or goal_cell in blocked:
        raise ValueError(f"Start or goal is a blocked cell in {path}")

    adj: dict[tuple[int, int], list[tuple[int, int]]] = {
        (x, y): [] for y in range(ny) for x in range(nx) if (x, y) not in blocked
    }
    for edge in open_edges:
        c1, c2 = _edge_cells(edge)
        if c1 in adj and c2 in adj:
            adj[c1].append(c2)
            adj[c2].append(c1)

    reached = {start_cell}
    queue = deque([start_cell])
    while queue:
        cell = queue.popleft()
        for nb in adj[cell]:
            if nb not in reached:
                reached.add(nb)
                queue.append(nb)
    if len(reached) != len(adj):
        raise ValueError(
            f"World graph in {path} is not fully connected: {len(reached)}/{len(adj)} accessible cells reachable"
        )

    shortest = _shortest_plan_from_edges(
        open_edges, blocked, nx, ny, start_cell, goal_cell, start_heading=0
    )
    if shortest is None:
        raise ValueError(f"Goal is unreachable in {path}")

    half = pitch / 2.0
    geom = {
        "world_path": str(path),
        "world_sha256": sha256_file(path),
        "title": title,
        "cells_x": nx,
        "cells_y": ny,
        "cells": nx,
        "cell_pitch": pitch,
        "pitch": pitch,
        "thickness": DEFAULT_WALL_THICKNESS,
        "floor_size_m": [fx, fy],
        "basic_time_step_ms": basic_ms,
        "grid_origin_xy": [origin[0], origin[1]],
        "x_min": origin[0] - half,
        "x_max": origin[0] + (nx - 1) * pitch + half,
        "y_min": origin[1] - half,
        "y_max": origin[1] + (ny - 1) * pitch + half,
        "walls": walls,
        "blocked_cells": [[x, y] for x, y in sorted(blocked, key=lambda c: (c[1], c[0]))],
        "start_cell": [start_cell[0], start_cell[1]],
        "start_xy": [start_xy[0], start_xy[1]],
        "goal_cell": [goal_cell[0], goal_cell[1]],
        "goal_xy": [goal_xy[0], goal_xy[1]],
        "start_heading_deg": 0.0,
        "accessible_cells": len(adj),
        "open_edges": len(open_edges),
        "cycles": len(open_edges) - len(adj) + 1,
        "dead_ends": sum(1 for nb in adj.values() if len(nb) == 1),
        "junction_cells": sum(1 for nb in adj.values() if len(nb) >= 3),
        "shortest_plan": shortest,
    }
    return geom


def load_world_geometry(
    world: str | Path | None,
    project_root: Path,
    manifest: dict | None = None,
    cell_pitch: float = DEFAULT_PITCH,
) -> dict:
    """Resolve a world reference and return full geometry + metadata."""
    project_root = Path(project_root).resolve()
    manifest = manifest if manifest is not None else load_world_manifest(project_root)
    path = resolve_world_reference(world, project_root, manifest)
    geom = parse_world_file(path, pitch=cell_pitch)
    try:
        world_rel = path.relative_to(project_root).as_posix()
    except ValueError:
        world_rel = str(path)
    geom["world_rel"] = world_rel
    geom["world_name"] = path.name
    geom["id"] = path.stem.removeprefix("epuck_maze_")
    geom["family"] = "custom"
    geom["description"] = ""
    geom["generator"] = {"algorithm": "parsed_from_wbt"}
    geom["manifest_matched"] = False

    entry = manifest_entry_for(manifest, path)
    if entry is not None and entry.get("sha256") == geom["world_sha256"]:
        geom["id"] = entry.get("id", geom["id"])
        geom["title"] = entry.get("title", geom["title"])
        geom["family"] = entry.get("family", geom["family"])
        geom["description"] = entry.get("description", "")
        geom["generator"] = entry.get("generator", geom["generator"])
        geom["manifest_matched"] = True
        # Validate that the manifest's recorded graph agrees with the parsed file.
        mg = entry.get("graph", {})
        for key in ("accessible_cells", "open_edges", "cycles"):
            if key in mg and int(mg[key]) != int(geom[key]):
                raise ValueError(
                    f"Manifest graph mismatch for {path.name}: {key} {mg[key]} != {geom[key]}"
                )
        sp = entry.get("shortest_path")
        if sp:
            parsed = geom["shortest_plan"]
            for manifest_key, geom_key in (
                ("macro_steps", "macro_steps"),
                ("forward_moves", "forward_moves"),
                ("turn_actions", "turn_steps"),
            ):
                if manifest_key in sp and int(sp[manifest_key]) != int(parsed[geom_key]):
                    raise ValueError(
                        f"Manifest shortest path mismatch for {path.name}: "
                        f"{manifest_key} {sp[manifest_key]} != {parsed[geom_key]}"
                    )
            if sp.get("actions") and sp.get("route_cells"):
                plan = _plan_from_actions(str(sp["actions"]), sp["route_cells"])
                if plan["macro_steps"] != int(parsed["macro_steps"]):
                    raise ValueError(
                        f"Manifest shortest route length mismatch for {path.name}: "
                        f"{plan['macro_steps']} != {parsed['macro_steps']}"
                    )
                geom["shortest_plan"] = plan
    return geom


def geometry_from_run(
    run_dir: Path,
    project_root: Path,
    explicit_world: str | Path | None = None,
    cell_pitch: float = DEFAULT_PITCH,
) -> dict:
    """Resolve the world geometry used by a recorded run.

    Precedence: explicit CLI world (not "auto") > config_used.json world path >
    EPUCK_MAZE_WORLD > default baseline world.
    """
    import os

    run_dir = Path(run_dir)
    project_root = Path(project_root).resolve()
    manifest = load_world_manifest(project_root)
    if explicit_world is not None and str(explicit_world).strip().lower() not in ("", "auto"):
        return load_world_geometry(explicit_world, project_root, manifest, cell_pitch)

    ref = None
    config_path = run_dir / "config_used.json"
    if config_path.is_file():
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
        meta = cfg.get("_meta", {}) if isinstance(cfg, dict) else {}
        for candidate in (
            meta.get("world_path"),
            meta.get("world_rel"),
            cfg.get("world") if isinstance(cfg, dict) else None,
        ):
            if isinstance(candidate, str) and candidate.strip() and Path(candidate).name != "":
                ref = candidate
                break
    if ref is None and os.environ.get("EPUCK_MAZE_WORLD"):
        ref = os.environ["EPUCK_MAZE_WORLD"].strip()
    if ref is None:
        return load_world_geometry(DEFAULT_WORLD_REL, project_root, manifest, cell_pitch)
    # config_used.json records absolute world_path, which also works after moving
    # the project; fall back to the recorded relative path/basename if needed.
    try:
        return load_world_geometry(ref, project_root, manifest, cell_pitch)
    except FileNotFoundError:
        world_name = Path(str(ref)).name
        return load_world_geometry(world_name, project_root, manifest, cell_pitch)
