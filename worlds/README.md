# Additional e-puck maze worlds

This folder holds the original baseline world plus seven more demanding Webots R2027a worlds for the e-puck maze project. Everything here is deterministic: `python tools/generate_maze_worlds.py` recreates the seven new `.wbt` files, `maze_worlds.json` and this README. The original `epuck_maze.wbt` is only read, never overwritten.

## Index

| World file | Type | Grid | Floor (m) | Goal cell | Accessible cells | Interior walls | Loops | Shortest route (F + T = macros) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `epuck_maze.wbt` | perfect maze | 6 x 6 | 2.04 | (5, 5) | 36 | 25 | 0 | 22 + 14 = **36** |
| `epuck_maze_6x6_hard.wbt` | perfect maze | 6 x 6 | 2.04 | (5, 5) | 36 | 25 | 0 | 32 + 22 = **54** |
| `epuck_maze_8x8.wbt` | perfect maze | 8 x 8 | 2.72 | (7, 7) | 64 | 49 | 0 | 54 + 40 = **94** |
| `epuck_maze_8x8_loops.wbt` | braided / loops | 8 x 8 | 2.72 | (7, 7) | 64 | 37 | 12 | 32 + 19 = **51** |
| `epuck_maze_9x9_spiral.wbt` | spiral single path | 9 x 9 | 3.06 | (4, 4) | 81 | 64 | 0 | 80 + 16 = **96** |
| `epuck_maze_9x9_rooms.wbt` | rooms + pillars | 9 x 9 | 3.06 | (8, 8) | 72 | 64 | 9 | 34 + 29 = **63** |
| `epuck_maze_10x10.wbt` | perfect maze | 10 x 10 | 3.40 | (9, 9) | 100 | 81 | 0 | 72 + 49 = **121** |
| `epuck_maze_12x12.wbt` | perfect maze | 12 x 12 | 4.08 | (11, 11) | 144 | 121 | 0 | 106 + 77 = **183** |

## What each world adds

- **`epuck_maze.wbt`** (perfect, floor 2.04 m): Original 6 x 6 perfect maze and default project world (kept unchanged). Shortest route: 36 macro actions (22 forward + 14 turns); goal cell (5, 5). Baseline world; the archived 6 x 6 dataset and saved policy target this layout, and training-first controller defaults run on whichever maze world is loaded.
- **`epuck_maze_6x6_hard.wbt`** (perfect, floor 2.04 m): 6 x 6 perfect maze (recursive backtracker, seed 210) with a long winding shortest route, much harder than the default 6 x 6 world. Shortest route: 54 macro actions (32 forward + 22 turns); goal cell (5, 5). Same 2.04 m arena as the baseline; good first harder 6 x 6 world.
- **`epuck_maze_8x8.wbt`** (perfect, floor 2.72 m): 8 x 8 perfect maze (recursive backtracker, seed 352), 64 cells and a long winding corridor with no loops. Shortest route: 94 macro actions (54 forward + 40 turns); goal cell (7, 7). First larger grid; 2.72 m arena.
- **`epuck_maze_8x8_loops.wbt`** (loops, floor 2.72 m): 8 x 8 braided, loop-rich maze: the 8 x 8 seed-352 layout with 12 extra openings (dead-end walls first, then other closed walls), giving 12 independent cycles, many alternative routes and a still-long shortest route. Shortest route: 51 macro actions (32 forward + 19 turns); goal cell (7, 7). Loop-rich counterpart to epuck_maze_8x8.wbt; tests route choice/replanning.
- **`epuck_maze_9x9_spiral.wbt`** (spiral, floor 3.06 m): 9 x 9 single-corridor spiral maze: one Hamiltonian path visits all 81 cells from start (0,0) to the centre cell (4,4); no cycles and no branches, so the robot must wind through four concentric rings. Shortest route: 96 macro actions (80 forward + 16 turns); goal cell (4, 4). Goal is the centre cell (4,4), not the opposite corner.
- **`epuck_maze_9x9_rooms.wbt`** (rooms, floor 3.06 m): 9 x 9 chambers-and-pillars maze: nine 3 x 3 rooms, each with an enclosed central pillar cell, joined by single-cell doorways in a perfect 3 x 3 room-level maze. Open rooms, wide sight lines and a loop inside every room. Shortest route: 63 macro actions (34 forward + 29 turns); goal cell (8, 8). Wide rooms with central pillar cells; strong structural contrast to corridor mazes.
- **`epuck_maze_10x10.wbt`** (perfect, floor 3.40 m): 10 x 10 perfect maze (recursive backtracker, seed 112), 100 cells; 3.40 m arena. Shortest route: 121 macro actions (72 forward + 49 turns); goal cell (9, 9). Mid-size perfect maze before the 12 x 12 world.
- **`epuck_maze_12x12.wbt`** (perfect, floor 4.08 m): 12 x 12 perfect maze (recursive backtracker, seed 38), 144 cells; largest generated world at a 4.08 m arena size. Shortest route: 183 macro actions (106 forward + 77 turns); goal cell (11, 11). Largest grid; expect much longer episodes and training than 6 x 6.

## Shared construction

- **Robot**: official Webots `E-puck` PROTO, `supervisor TRUE`, controller `epuck_maze`, start at cell `(0, 0)` heading east.
- **Grid**: square cells, cell pitch 0.34 m, corridor clear width 0.30 m; floor size = cells x 0.34 m, centred on the world origin.
- **Walls**: 0.04 m thick, 0.12 m high, same dark-blue PBR appearance as the baseline; slab walls sit on cell boundaries, named `maze_wall_v_<x>_<y>` / `maze_wall_h_<x>_<y>` using the same convention as `epuck_maze.wbt`.
- **Pads**: blue start pad and green goal pad (radius 0.085 m) at the cells shown above; the green pad is what the camera's `vision_band` detects.
- **Pillars** (rooms world only): the centre cell of every 3 x 3 room is blocked on all four sides by normal wall segments and filled with a 0.30 m x 0.30 m x 0.12 m `maze_pillar_<x>_<y>` box; blocked cells are listed in `maze_worlds.json`.
- **Basic time step**: 32 ms. **Viewpoint**: top-down, height scaled with arena size.

## Exact layout data

`maze_worlds.json` records for every world: file SHA-256, grid and floor size, start/goal cells and world coordinates, wall counts, all blocked cells, open-edge/cycle/dead-end/junction counts, generator seed / algorithm details, and the exact shortest macro route as an `F`/`L`/`R`/`B` action string plus `route_cells`. `F` = forward one 0.34 m cell, `L` = +90 deg, `R` = -90 deg, `B` = 180 deg.

## Using these worlds with the controller

- The shipped `controllers/epuck_maze/config.json` is **training-first** (`mode: train`, `world: auto`, `run_tag: auto`). It reads the active Webots world (or `EPUCK_MAZE_WORLD`) and derives grid size, start/goal pads, walls and blocked pillar cells from the `.wbt` file, so any world above can be trained with no geometry edits. Each run writes a new `data/runs/train_<world_id>_<UTC>` folder, leaving the archived 6 x 6 dataset and original runs untouched.
- Training episodes, epsilon decay and train/eval macro-step limits are `auto` and scale from the world's accessible cell count and shortest route (baseline 6 x 6 reproduces 55 episodes, decay 35, 75 training steps, 160 eval steps). `tools/analyze_run.py` resolves each run's world geometry from its `config_used.json`.
- Q-tables are maze-specific: train a fresh table on a world before evaluating it (set `EPUCK_MAZE_MODE=eval` and `EPUCK_MAZE_POLICY_PATH` to that run's `q_table.npz`). To reuse the archived best 6 x 6 policy, run `worlds/epuck_maze.wbt` with `EPUCK_MAZE_CONFIG=config_eval_6x6.json`.
- Goal cells are not always the opposite corner: `epuck_maze_9x9_spiral.wbt` ends at the centre cell `(4, 4)`; the other new worlds end at `(N-1, N-1)`. All worlds start at cell `(0, 0)` heading east, and every goal cell is recorded in `maze_worlds.json`.
- Larger perfect mazes have much longer shortest routes, so expect far longer episodes and training runs than the 6 x 6 baseline.

## Regenerate

```powershell
cd C:\Users\HP\Documents\Webots\epuck-maze
python tools\generate_maze_worlds.py
```
