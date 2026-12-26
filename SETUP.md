## Booting Webots on a world

The shipped `controllers\epuck_maze\config.json` is already training-first (`mode: train`, `world: auto`, `run_tag: auto`), so you do not need to edit any geometry or config — just open the world you want to train on.

From PowerShell:

```powershell
cd C:\Users\HP\Documents\Webots\epuck-maze

# watch and train in the normal Webots GUI (any world in worlds\)
webots worlds\epuck_maze_8x8.wbt

# or run headless / fast (no GUI)
webots --batch --mode=fast --no-rendering --minimize worlds\epuck_maze_8x8.wbt
```

Replace `epuck_maze_8x8.wbt` with any world:

- `epuck_maze.wbt` (6×6 baseline)
- `epuck_maze_6x6_hard.wbt`
- `epuck_maze_8x8.wbt`
- `epuck_maze_8x8_loops.wbt`
- `epuck_maze_9x9_spiral.wbt`
- `epuck_maze_9x9_rooms.wbt`
- `epuck_maze_10x10.wbt`
- `epuck_maze_12x12.wbt`

If `webots` is not on your PATH, use the full executable path:

```powershell
& "C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe" --batch --mode=fast --no-rendering --minimize worlds\epuck_maze_8x8.wbt
```

The controller reads the loaded world file automatically, detects its grid size, start/goal cells, walls and pillar cells, and applies the auto-scaled training schedule for that world.

## Does each world store data separately?

Yes. Every run gets its own folder under `data\runs\`:

```text
data\runs\train_<world_id>_<UTC timestamp>\
```

For example:

```text
data\runs\train_epuck_maze_8x8_20261226_101500\
data\runs\train_9x9_rooms_20261226_103000\
data\runs\train_epuck_maze_20261226_110000\
```

Each folder contains that run's complete dataset: `config_used.json`, `episodes.csv`, `transitions.csv`, `telemetry.csv`, `q_table.npz`, `q_table.csv`, snapshots, calibration/inventory JSON, and `done.json`.

Because the default `run_tag` is `auto`, every launch creates a new timestamped folder — repeated training on the same world will not overwrite earlier runs, the original 6×6 `train_qlearning`/`eval_demo` runs, or the archived dataset in `data\datasets\epuck_maze_6x6_qlearning\`.

To train then evaluate that world's new table:

```powershell
# training (GUI or headless)
webots worlds\epuck_maze_8x8.wbt

# after training finishes, point eval at the new q_table.npz
$env:EPUCK_MAZE_MODE = "eval"
$env:EPUCK_MAZE_POLICY_PATH = "data\runs\train_epuck_maze_8x8_20261226_101500\q_table.npz"
webots worlds\epuck_maze_8x8.wbt
Remove-Item Env:EPUCK_MAZE_MODE, Env:EPUCK_MAZE_POLICY_PATH
```

That eval run is also stored separately as `data\runs\eval_<world_id>_<UTC>\`.

You can optionally control the location/name with `EPUCK_MAZE_RUN_TAG` (fixed folder name) or `EPUCK_MAZE_RUNS_DIR` (different base folder), and shorten a test/training run with `EPUCK_MAZE_TRAIN_EPISODES` and `EPUCK_MAZE_MAX_TRAIN_STEPS`. Full training on larger worlds like 8×8 or 12×12 will take much longer than the baseline 6×6 (~22 min headless).