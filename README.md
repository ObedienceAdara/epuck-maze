# e-puck Maze: Tabular Q-Learning in Webots R2027a

A complete reinforcement-learning project for the Webots e-puck. The robot
starts in the corner of a maze and learns, from real simulated interaction
only, to drive to the goal cell using **tabular Q-learning and a Q-table - no
neural network or function approximator of any kind**.

The controller is training-first and world-aware: it reads the active Webots
world's grid size, start/goal pads, walls and pillar cells, so the same
controller trains on the baseline 6 x 6 maze and on every generated maze world
in `worlds/` without hand-editing geometry. It uses the whole e-puck sensor
suite and a realistic differential-drive motor model, and every run records
dense CSV/JSON datasets plus a full analysis report with plots.

---

## 1. Quick start

Run from the project folder (or use the absolute world path):

```powershell
cd C:\Users\HP\Documents\Webots\epuck-maze
webots worlds\epuck_maze.wbt
```

The shipped `controllers\epuck_maze\config.json` is **training-first**:
`mode` is `train`, `world` is `auto`, `run_tag` is `auto`. When Webots loads
any maze world, the controller reads the active world path from Webots,
resolves grid size / start / goal / walls / blocked pillar cells from the
`.wbt` file (and `worlds/maze_worlds.json` when the hash matches), and writes
a fresh run folder such as
`data\runs\train_epuck_maze_8x8_<UTC timestamp>\`. It never overwrites the
original 6 x 6 runs or the archived 6 x 6 dataset.

Training schedules for `episodes`, epsilon decay and macro-step limits are
`auto` and scale from the world's accessible cell count and shortest route.
For the baseline 6 x 6 world they resolve to the original verified values
(55 episodes, decay 35, 75 training steps, 160 evaluation steps).

From anywhere:

```powershell
webots "C:\Users\HP\Documents\Webots\epuck-maze\worlds\epuck_maze.wbt"
```

### Saved best policy and archived 6 x 6 dataset

The first verified best 6 x 6 model is preserved in two places, both outside
`data\runs\`:

- `data\datasets\epuck_maze_6x6_qlearning\` - **read-only self-contained
  dataset archive** (80 files, 154.8 MiB) holding the complete training run
  (`train/`), the dedicated greedy evaluation run (`eval/`), the saved best
  policy (`policy/`), `manifest.json` with SHA-256 hashes, row counts and
  verified results, and `README.md`. Rebuild/verify with
  `python tools\archive_6x6_dataset.py --verify-only`.
- `data\policies\` - the original saved-policy archive files
  (`epuck_maze_6x6_qlearning_best.npz`, `.csv`, manifest `.json`, training
  config and calibration copies, `README.md`).

The canonical Q-table is `epuck_maze_6x6_qlearning_best.npz` with 114 states,
353,241 Q-updates and 3,571 state visits; its SHA-256 is
`7dccbdfaf02e253e16759217a089b80cf34158fc44832ddd895c8eae59e2e79e`.
The original `data\runs\train_qlearning\` and `data\runs\eval_demo\` folders
are left untouched as well.

To evaluate the archived saved policy on the original 6 x 6 world, use the
provided eval preset (`controllers\epuck_maze\config_eval_6x6.json`), which
points `policy_path` at the archived dataset copy:

```powershell
cd C:\Users\HP\Documents\Webots\epuck-maze
$env:EPUCK_MAZE_CONFIG = "config_eval_6x6.json"
webots --batch --mode=fast --no-rendering --minimize "worlds\epuck_maze.wbt"
Remove-Item Env:EPUCK_MAZE_CONFIG
```

This is `mode: eval`, greedy, one episode, and writes
`data\runs\eval_archived_best\`. Omit the config env var and instead set
`EPUCK_MAZE_MODE=eval` plus `EPUCK_MAZE_POLICY_PATH` to evaluate another
`.npz` table. Eval loads `policy_path` when that file exists, otherwise falls
back to `data\runs\<policy_run_tag>\q_table.npz`.

### Train from scratch on any maze world

With the shipped config, just launch the world you want; the run folder tag is
generated automatically and per-world schedules are derived from the world:

```powershell
webots --batch --mode=fast --no-rendering --minimize "worlds\epuck_maze_8x8.wbt"
```

To reproduce the explicit original 6 x 6 training folder name:

```powershell
cd C:\Users\HP\Documents\Webots\epuck-maze
$env:EPUCK_MAZE_RUN_TAG = "train_qlearning"
webots --batch --mode=fast --no-rendering --minimize "worlds\epuck_maze.wbt"
Remove-Item Env:EPUCK_MAZE_RUN_TAG
```

Training the baseline 6 x 6 world took ~22 minutes wall-clock in headless fast
mode on this machine (simulated time 9,489 s, RTF ~7.1x; time varies with
machine load and maze size). Training writes `q_table.npz`, `q_table.csv`,
per-episode `q_snapshots\`, and the full CSV/JSON telemetry into the run
folder; the archived datasets are left untouched.

Auto schedule values (overridable per config/env):

| World | Accessible cells | Shortest macros | Auto episodes | Epsilon decay | Max train steps | Max eval steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `epuck_maze.wbt` (6 x 6 baseline) | 36 | 36 | 55 | 35 | 75 | 160 |
| `epuck_maze_6x6_hard.wbt` | 36 | 54 | 55 | 35 | 108 | 160 |
| `epuck_maze_8x8.wbt` | 64 | 94 | 98 | 62 | 188 | 188 |
| `epuck_maze_8x8_loops.wbt` | 64 | 51 | 98 | 62 | 102 | 160 |
| `epuck_maze_9x9_spiral.wbt` | 81 | 96 | 124 | 79 | 192 | 192 |
| `epuck_maze_9x9_rooms.wbt` | 72 | 63 | 110 | 70 | 126 | 160 |
| `epuck_maze_10x10.wbt` | 100 | 121 | 153 | 97 | 242 | 242 |
| `epuck_maze_12x12.wbt` | 144 | 183 | 220 | 140 | 366 | 366 |

For quick smoke tests override the schedule, for example
`EPUCK_MAZE_TRAIN_EPISODES=2`, `EPUCK_MAZE_EVAL_EPISODES=0`,
`EPUCK_MAZE_MAX_TRAIN_STEPS=5` and `EPUCK_MAZE_RUNS_DIR=<folder>`. Use a fresh
`EPUCK_MAZE_RUN_TAG` or leave it `auto` to avoid overwriting earlier runs.

### Run greedy evaluation for a newly trained table / world

```powershell
cd C:\Users\HP\Documents\Webots\epuck-maze
$env:EPUCK_MAZE_MODE = "eval"
$env:EPUCK_MAZE_POLICY_PATH = "data\runs\<train_run_tag>\q_table.npz"
$env:EPUCK_MAZE_RUN_TAG = "eval_<world>"
webots --batch --mode=fast --no-rendering --minimize "worlds\<world>.wbt"
Remove-Item Env:EPUCK_MAZE_MODE, Env:EPUCK_MAZE_POLICY_PATH, Env:EPUCK_MAZE_RUN_TAG -ErrorAction SilentlyContinue
```

Evaluation is greedy from the frozen loaded Q-table, does not learn, and must
match the same world geometry the table was trained on (grid, start pose, goal
cell, blocked cells). Omit `--batch --mode=fast --no-rendering --minimize` to
watch the run in the Webots GUI in real time.

### Regenerate the report and plots

```powershell
python tools\analyze_run.py --train data\runs\<train_run_tag> --eval data\runs\<eval_run_tag> --out report
```

This writes `report\summary.md`, `report\metrics.json` and `report\plots\*.png`
from the recorded CSV/JSON data. Geometry is resolved automatically from each
run's `config_used.json` world (legacy 6 x 6 runs fall back to
`worlds\epuck_maze.wbt`); pass `--world <file|id>` to override. With no
arguments the analyzer still reads the original `data\runs\train_qlearning`
and `data\runs\eval_demo` runs.

### Environment overrides

| Variable | Effect |
| --- | --- |
| `EPUCK_MAZE_CONFIG` | path to an alternative JSON config (e.g. `config_eval_6x6.json`); relative paths resolve under the controller/project folder |
| `EPUCK_MAZE_WORLD` | world path, file name, stem or manifest id; highest priority, overrides the active Webots world and config `world` |
| `EPUCK_MAZE_MODE` | `train` or `eval` (config default: `train`) |
| `EPUCK_MAZE_RUN_TAG` | output folder under the runs directory; `auto` (default) creates `train_<world_id>_<UTC>` or `eval_<world_id>_<UTC>` |
| `EPUCK_MAZE_POLICY_PATH` | saved `.npz` Q-table to load in eval mode (overrides `policy_path`) |
| `EPUCK_MAZE_POLICY_RUN_TAG` | fallback training run whose `q_table.npz` eval loads when `policy_path` is unset/missing |
| `EPUCK_MAZE_RUNS_DIR` | alternate runs directory (default `data/runs`) |
| `EPUCK_MAZE_TRAIN_EPISODES` | override `training.episodes` |
| `EPUCK_MAZE_EVAL_EPISODES` | override `training.eval_episodes` / `eval.episodes` |
| `EPUCK_MAZE_MAX_TRAIN_STEPS` | override `qlearning.max_macro_steps_train` |
| `EPUCK_MAZE_MAX_EVAL_STEPS` | override `qlearning.max_macro_steps_eval` and `eval.max_macro_steps` |

World selection priority is: `EPUCK_MAZE_WORLD` env, then the world currently
loaded in Webots, then a non-`auto` `world` in config, then
`worlds/epuck_maze.wbt`. `config.json` geometry keys other than `cell_pitch`
and `start_heading_deg` are ignored; grid size, start pose, goal cell and
blocked cells always come from the resolved world file.

---

## 2. Maze and world

The baseline world `worlds/epuck_maze.wbt` is:

- **Grid**: 6 x 6 cells, cell pitch **0.34 m**.
- **Corridor clear width**: 0.30 m (pitch minus 0.04 m wall thickness).
- **Walls**: 0.04 m thick, 0.12 m high; arena 2.04 m x 2.04 m with border walls.
- **Start**: cell `(0, 0)`, world `(-0.85, -0.85)`, heading east (blue pad).
- **Goal**: cell `(5, 5)`, world `(0.85, 0.85)` (green pad).
- **Layout**: perfect maze (no loops), generated by seeded DFS. The 36 cells
  are all reachable.
- **Shortest solution**: 22 forward cell moves + 14 in-place turns =
  **36 macro actions**:
  `(0,0)->(1,0)->(2,0)->(3,0)->(3,1)->(3,2)->(2,2)->(2,1)->(1,1)->(1,2)->(0,2)->(0,3)->(0,4)->(0,5)->(1,5)->(1,4)->(2,4)->(2,3)->(3,3)->(3,4)->(3,5)->(4,5)->(5,5)`.

The production world `worlds/epuck_maze.wbt` uses the official Webots E-puck
PROTO and `supervisor TRUE` on the robot. The Supervisor is used **only** to
teleport the robot to the start pose between episodes and to record the hidden
ground-truth pose for evaluation/logging. The controller never reads the
Supervisor pose for decisions.

### Additional maze worlds

Seven more demanding worlds live in `worlds/` alongside the baseline. They are
generated deterministically by `tools/generate_maze_worlds.py`; `worlds/README.md`
and `worlds/maze_worlds.json` give the full index, wall data, generator seeds
and exact shortest routes.

| World file | Grid | Type | Goal cell | Accessible cells | Shortest route (F + T = macros) |
| --- | --- | --- | --- | ---: | --- |
| `epuck_maze_6x6_hard.wbt` | 6 x 6 | perfect, seed 210 | (5, 5) | 36 | 32 + 22 = **54** |
| `epuck_maze_8x8.wbt` | 8 x 8 | perfect, seed 352 | (7, 7) | 64 | 54 + 40 = **94** |
| `epuck_maze_8x8_loops.wbt` | 8 x 8 | braided, 12 loops | (7, 7) | 64 | 32 + 19 = **51** |
| `epuck_maze_9x9_spiral.wbt` | 9 x 9 | single-path spiral | (4, 4) | 81 | 80 + 16 = **96** |
| `epuck_maze_9x9_rooms.wbt` | 9 x 9 | rooms + 9 pillar cells | (8, 8) | 72 | 34 + 29 = **63** |
| `epuck_maze_10x10.wbt` | 10 x 10 | perfect, seed 112 | (9, 9) | 100 | 72 + 49 = **121** |
| `epuck_maze_12x12.wbt` | 12 x 12 | perfect, seed 38 | (11, 11) | 144 | 106 + 77 = **183** |

All eight worlds use the same e-puck PROTO, `supervisor TRUE`, controller
`epuck_maze`, 32 ms basic time step, 0.34 m cell pitch, 0.30 m corridor clear
width, 0.04 m x 0.12 m walls, blue start pad at cell (0, 0) heading east and a
green goal pad (the goal cell differs per world as listed).

The controller is world-configurable: it reads the active Webots world path,
parses grid size, start/goal pads, walls and blocked pillar cells directly
from the `.wbt` file, and cross-checks the parsed graph and shortest route
against `worlds/maze_worlds.json` when the SHA-256 matches. Launching any of
these worlds with the shipped `config.json` therefore trains on that world
with no geometry edits and with per-world auto schedules. Q-tables remain
maze-specific, so train a fresh table on a world before evaluating on it.
World parsing/validation lives in `controllers/epuck_maze/world_geometry.py`;
blocked pillar cells are also excluded from Q-states by
`q_agent.state_cell`.

---

## 3. Learning problem

### Macro actions

At every decision the Q-agent picks one of four options, each executed by a
closed-loop primitive in `navigation.py`:

| Action | Meaning | Primitive |
| --- | --- | --- |
| `F` (0) | drive forward one 0.34 m cell | encoder distance loop, gyro+PI heading hold, IR/accelerometer safeguards, wall probe + back-off |
| `L` (1) | rotate +90 deg | gyro/odometry closed-loop in-place turn |
| `R` (2) | rotate -90 deg | gyro/odometry closed-loop in-place turn |
| `B` (3) | rotate 180 deg | gyro/odometry closed-loop in-place turn |

### State (discrete, sensor-derived)

```
s = (cell_x, cell_y, heading, vision_band, light_band, side_context)
```

- `cell_x, cell_y, heading` come from wheel-encoder + gyro **odometry**, never
  from the Supervisor. The start pose is known, odometry is initialised there,
  lateral position is integrated from encoder displacement, yaw from the
  calibrated gyro.
- `vision_band`: `2` = green goal pad detected by the camera, `0` = view
  darker than the calibrated brightness threshold (45 mean grey), `1` = normal
  view. The camera refreshes every 8 control ticks and every macro action ends
  with an 8-tick settle, so the frame is fresh at each decision boundary and
  each pose lands deterministically in a band.
- `light_band`: mean of the 8 light sensors relative to the start-pose light
  reference, split by calibrated thresholds `[0.80, 0.93]` into low / mid / high
  (the recorded corridor views fall into low at headings 1-2 and high at
  headings 0 and 3).
- `side_context`: 2 bits, `bit0` = the left side IR pair `ps5/ps6` exceeded
  `ps_side_context_raw` (82 raw) at some point during the macro step, `bit1` =
  the right side IR pair `ps1/ps2` did. In the 0.30 m corridor the centred
  baseline is about 69 +/- 3 raw, so these bits flag rare near-wall events
  (drift, corner cutting or the back-off after a bump) rather than noise.

### Reward

For every macro action:

```
r = -0.05                                        (step cost)
  + 0.10 * (Manhattan(s) - Manhattan(s'))       (distance shaping to the world's goal cell)
  - 1.50 if the forward action aborted           (wall / impact collision)
  + 60.0 if the new odometry cell is the goal    (goal cell from the resolved world)
```

Shaping is based on the Manhattan distance to the goal cell, so the agent is
guided toward the goal area but still has to learn the non-monotonic detours
of the maze (in the baseline 6 x 6 world, e.g. the wall at `(1,5)` facing east
requires turning north and temporarily increasing Manhattan distance).

### Update rule and learning schedule

Standard tabular one-step Q-learning:

```
Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') * (1 - terminal) - Q(s,a)]
```

- `alpha`: linear 0.35 -> 0.12 over the training episodes.
- `gamma`: 0.98.
- `epsilon`: linear 0.95 -> 0.20 over the first `epsilon_decay_episodes`
  episodes (epsilon-greedy). With `auto`, decay = 35 for the baseline 6 x 6
  world (55 episodes) and scales with the world's auto episode count; see the
  table in Section 1 for every world.
- `Q` initialised to 0 for every new state-action pair (optimistic initialisation
  is **not** used).
- `terminal` is true only when the robot reaches the goal; timeouts still
  bootstrap from `s'`.
- **Experience replay**: every real transition is stored in a 4000-entry
  buffer; at each macro step 24 random draws of 4 transitions are replayed
  (96 extra tabular updates per step), and at the end of each episode the
  episode's transitions are swept backward twice. Every replay/sweep update is
  the same tabular Q-learning update. The agent is a plain
  `dict[tuple -> np.ndarray(4)]` saved as `q_table.npz` / `q_table.csv`.
- **Under-visited sensor contexts**: a context-conditioned row is trusted only
  after `context_min_visits = 5` real visits. Below that its row is shrunk
  toward the visit-weighted mean of the well-visited rows of the same
  `(cell_x, cell_y, heading)` pose with `k = 5`:
  `Q_eff = (n/(n+k)) * Q_own + (k/(n+k)) * Q_pose_prior` (if the pose has no
  well-visited row yet every row of the pose is used as the prior). The same
  effective row is used for greedy action selection and for TD bootstrapping,
  so a context seen once (for example one rare `side_context` event) cannot
  hijack the policy or poison its own target. Every row is still a plain
  tabular Q-learning row; the fallback only decides which stored row is read.
  (The policy-map plot uses the visit-weighted average of the same Q-rows for
  display only.)
- Episode ends on reaching the world's goal cell by odometry or at the
  macro-step limit (`max_macro_steps_train` during training,
  `max_macro_steps_eval` in post-training/eval; both `auto` by default and
  scaled per world, with baseline values 75 training and 160 eval).
  Reaching the goal ends the episode with the +60 reward and zero bootstrap.
  Evaluation and post-training evaluation are greedy from the frozen Q-table
  and do not modify visit counters.

For the baseline 6 x 6 world the auto defaults reproduce the original run:
**55 training episodes** from the start pose, followed by **3 greedy
post-training episodes** with `epsilon = 0`, `alpha = 0`, no learning, and the
160-step limit. A Q-table snapshot is saved after every training episode
(`q_snapshots/q_ep_NNN.npz`).

---

## 4. Robot realism layer

The official e-puck PROTO supplies the physics, sensors and step motors; the
controller adds a hardware-interface layer (`robot_io.py`) so commands and
measurements look like a real differential-drive robot:

- **Geometry**: wheel radius 0.0201 m, track width 0.052 m.
- **Control period**: 32 ms (31.25 Hz), matching the world `basicTimeStep 32`.
- **Motors**: velocity control; saturation at 6.28 rad/s per wheel; slew-rate
  limit 40 rad/s^2 per wheel applied to every command; wheel speed commands
  quantised to 1000 steps/rev (2*pi/1000 ~ 0.0063 rad/s); calibration mismatch
  left wheel x1.015, right wheel x0.985. The mismatch and floor friction cause
  a real heading drift that the yaw PI controller removes.
- **Forward primitive**: cruise 0.110 m/s, creep 0.025 m/s near obstacles
  (front IR EMA above 95 raw), constant-deceleration profile (0.5 m/s^2) into
  the 0.34 m target, position tolerance 0.4 mm, yaw PI
  (`kp=3.0, ki=7.0, kd=0.20`, integral limit 0.1) on gyro/odometry. Side IR
  steering: EMA-filtered (`alpha 0.3`) `ps5/ps6` (left) and `ps1/ps2` (right)
  readings above a 72 raw dead-band subtract `0.004 * excess` rad/s from the
  yaw-rate command, nudging the robot back toward the corridor centre; active
  ticks are counted in `side_steer_ticks`. If front IR exceeds the 160 raw stop
  threshold the robot brakes, backs off to the cell centre (0.065 m/s, guarded
  by rear `ps3/ps4` and the accelerometer) and reports a collision. An
  accelerometer impact spike above 0.20 m/s^2 while driving also aborts; a
  spike during braking is logged as `impact_hit` to confirm the physical bump.
- **Turn primitives**: in-place, gyro/odometry feedback, commanded rate capped
  at 1.9 rad/s, settle check (`|gyro| <= 0.10 rad/s`), 4 extra stop ticks;
  a second trim pass runs if the residual exceeds 2 x tolerance (0.004 rad).
- **Sensors** (all sampled every 32 ms except the camera):
  - `ps0..ps7` IR proximity - front pair `ps0/ps7` EMA filtered for wall
    detection, rear pair `ps3/ps4` guards the back-off, side pairs
    `ps1/ps2` and `ps5/ps6` feed `side_context` and gentle corridor centring.
  - `ls0..ls7` light sensors - start-pose light reference from calibration,
    `light_band` state feature, all 8 raw values logged.
  - `accelerometer` - 3-axis norm, low-pass + high-pass (impact) detector.
  - `gyro` - 3-axis raw counts inverted through the device lookup table to
    rad/s, 25-sample stationary bias calibration, used for yaw rate, odometry
    and turn control.
  - `camera` - 52 x 39 e-puck camera, sampled every 8 ticks = 256 ms (~3.9 fps);
    RGB means, brightness, green-pixel count/fraction and goal-visible flag.
  - `left/right wheel sensor` - wheel angles for distance, filtered wheel
    speeds and encoder displacement.
- **Odometry**: incremental pose from encoder displacement and trapezoidal
  gyro yaw with mid-angle integration; reset at the start pose each episode
  after teleport and settling. Odometry error is logged every tick against the
  hidden ground truth, but only odometry/sensors are used by the controller.

### Sensor-threshold calibration (this arena)

| Feature | Parameter | Value |
| --- | --- | --- |
| Front IR slow / creep threshold | `ps_wall_slow_raw` | 95 raw |
| Front IR stop / abort threshold | `ps_wall_stop_raw` | 160 raw |
| Side-context IR threshold (max over step) | `ps_side_context_raw` | 82 raw (~centred baseline 69 + 13) |
| Side IR steering dead-band / gain / EMA | `side_steer_deadband_raw`, `side_steer_gain`, `side_ema_alpha` | 72 raw, 0.004, 0.3 |
| Camera dark threshold | `vision_dark_brightness` | 45 mean grey |
| Goal-pad detection | `cam_green_min_px`, `cam_green_min_frac` | 25 px, 0.012 |
| Light band ratios | `light_band_thresholds` | [0.80, 0.93] of start-pose mean |
| Accelerometer impact | `accel_impact_threshold` | 0.20 m/s^2 (high-pass detector) |

The light thresholds split the observed bimodal distribution at cell centres
(about 2120 raw, ratio ~0.75, at headings 1/2 and about 2810 raw, ratio ~1.0,
at headings 0/3; the start-pose reference is about 2816, so `light_band` is 0 or
2 and band 1 is not reached in this maze). The camera threshold sits in the gap
between the dark pose cluster (medians 25-39 grey) and the normal cluster
(medians 51-120 grey), so every pose keeps one stable `vision_band`. The side
context threshold sits above the centred side-IR noise band (69 +/- 3 raw) and
only fires on genuine near-wall approaches. The accelerometer impact detector
is the high-pass residual of `|acceleration|`; its noise floor is about
0.02-0.1 m/s^2 and real bumps/braking transients reach 0.5-0.7 m/s^2, so 0.20
separates impacts from cruising noise.

---

## 5. Controller architecture and files

```text
epuck-maze/
  worlds/
    epuck_maze.wbt          baseline 6 x 6 maze world
    epuck_maze_6x6_hard.wbt
    epuck_maze_8x8.wbt
    epuck_maze_8x8_loops.wbt
    epuck_maze_9x9_spiral.wbt
    epuck_maze_9x9_rooms.wbt
    epuck_maze_10x10.wbt
    epuck_maze_12x12.wbt
    maze_worlds.json        geometry, counts, shortest routes, hashes
    README.md               world index, construction, usage
  controllers/
    epuck_maze/
      epuck_maze.py         runner: world-aware config, episodes, rewards, loops, finish
      q_agent.py            tabular Q agent, replay buffer, state derivation (blocked-cell safe)
      navigation.py         closed-loop F/L/R/B macro-action primitives
      robot_io.py           devices, filters, motor realism, odometry, teleport
      telemetry.py          streaming CSV/JSON writers, snapshots, done marker
      maze_config.py        training-first defaults, JSON + env loading, world resolution
      world_geometry.py     .wbt parser/validator + maze_worlds.json cross-check
      config.json           active training-first config (mode train, world auto, run_tag auto)
      config_eval_6x6.json  eval preset loading the archived 6 x 6 best policy
  tools/
    analyze_run.py          world-aware report + plots from recorded runs
    generate_maze_worlds.py deterministic generator for the additional worlds
    archive_6x6_dataset.py  read-only dataset archive builder/verifier
  data/
    datasets/
      epuck_maze_6x6_qlearning/
        train/              complete 55-episode run + 3 post-eval + snapshots
        eval/               complete greedy eval_demo run
        policy/             saved best 6 x 6 Q-table + manifest/config/calibration
        manifest.json, README.md
    policies/
      epuck_maze_6x6_qlearning_best.npz/.csv/.json
      epuck_maze_6x6_qlearning_best_config.json
      epuck_maze_6x6_qlearning_best_calibration.json
      README.md
    runs/
      train_qlearning/      original 6 x 6 training run (left untouched)
      eval_demo/            original greedy demo run loading the saved policy
      <auto train/eval tags> new per-world runs created by training-first config
  report/
    summary.md, metrics.json, plots/*.png
```

Each module has one job: `robot_io.py` owns all Webots devices and writes
nothing to the Q-table; `navigation.py` executes one macro action and emits a
telemetry callback per control tick; `q_agent.py` owns the Q-table, schedule
and update rules; `epuck_maze.py` connects them and computes rewards; the
analysis tool is pure post-processing and does not drive the robot.

---

## 6. Datasets written by every run

Inside `data/runs/<run_tag>/`:

| File | Granularity | Contents |
| --- | --- | --- |
| `telemetry.csv` | one row per 32 ms tick (82 columns) | episode/phase/macro step/action, simulator time, desired vs commanded wheel speeds, encoder speeds/counts/raw speeds, measured linear speed and yaw rate, all 8 IR `ps0..ps7`, all 8 light `ls0..ls7`, light mean, accelerometer + impact detector, raw and converted gyro, front prox raw/filtered, camera update flag, green goal flag, green px/frac, camera brightness + RGB means, odometry pose/cell/heading, hidden ground-truth pose/cell/heading, odometry errors |
| `transitions.csv` | one row per macro action (78 columns) | state and next state (discrete tuple + vision/light/side context), start/end odometry and hidden ground truth, action, epsilon/alpha, greedy flag, primitive status, collision/wall/impact flags, side-IR step maxima (`side_max_l`, `side_max_r`), side-steering ticks, distance, ticks, duration, peak speeds/peak turn rate, final yaw error, Manhattan before/after, reward components and total, goal flags, pre-action Q values and TD target/error/after value, replay/sweep update counts |
| `episodes.csv` | one row per episode (42 columns) | phase, epsilon, alpha, success, ground-truth success, terminal reason, macro steps, ticks, collisions/wall/impact counts, diagnostics, reward, sim/wall durations, replay/terminal update counts, mean/final abs TD, start Q values, final odom and GT pose, odometry errors, cells visited, goal-camera frames and first step, total distance, Q-state count, replay size |
| `q_table.npz` | final Q-table | `states[N,6]`, `q_values[N,4]`, `state_visits`, `state_updates`, `gamma`, `alpha_start`, `alpha_end` |
| `q_table.csv` | final Q-table, human readable | state tuple, visits, updates, Q(F/L/R/B), best action, best Q, margin |
| `q_snapshots/q_ep_NNN.npz` | after each training episode | same arrays as `q_table.npz` |
| `config_used.json` | once | full effective configuration including environment overrides |
| `calibration.json` | once | gyro bias samples/std, start-pose light reference, side/front thresholds, start camera/light/IR/accel readings |
| `device_inventory.json` | once | all Webots devices, sampling/camera periods, camera size, motor limits, gyro lookup table, Supervisor flag |
| `run_meta.json` | running + final | run identity, policy source, final summary and real-time factor |
| `done.json` | on completion | final summary used by launchers (`finished`, episodes, successes by phase, Q states, total updates, wall/sim time, RTF) |
| `controller.log` | per episode | timestamped progress lines (success, steps, collisions, reward, sim/wall seconds, states) |

`data/runs/eval_demo/` uses the same structure for the single greedy demo
episode, plus the analysis report adds plots under `report/plots/`.

Each run's `config_used.json` records the resolved world (`world`,
`world_id`, `_meta.world_path`, `_meta.active_webots_world`,
`_meta.world_sha256`) and the resolved `maze` geometry (grid, start/goal,
blocked cells, accessible cells, shortest route), so datasets are
self-describing and `analyze_run.py` can resolve each run's geometry offline.
`done.json` also records `world`, `world_id`, `grid`, `accessible_cells` and
`shortest_macro_steps`.

The archived best Q-table is stored outside any run folder in
`data/policies/` (`epuck_maze_6x6_qlearning_best.npz`, `.csv`, manifest
`.json`, copies of the training `config_used.json` and `calibration.json`, and
a short `README.md`).

The complete first 6 x 6 dataset is additionally archived read-only under
`data/datasets/epuck_maze_6x6_qlearning/`:

| Path | Contents |
| --- | --- |
| `train/` | byte-for-byte copy of `data\runs\train_qlearning` (55 training + 3 post-eval episodes, CSV/JSON logs, 55 Q snapshots, final Q-table) |
| `eval/` | byte-for-byte copy of `data\runs\eval_demo` (1 greedy eval episode) |
| `policy/` | copy of the saved best policy archive files |
| `manifest.json` | schema `epuck_maze_dataset_v1`: every file's source, size and SHA-256, CSV row counts, verified train/eval/Q-table summary, policy hash |
| `README.md` | archive description, loading snippet and integrity notes |

Archive integrity is checked with
`python tools\archive_6x6_dataset.py --verify-only`; the archive builder
(`tools\archive_6x6_dataset.py`) refuses to overwrite an existing archive
unless `--force` is passed explicitly.

---

## 7. Results

Verified from real Webots runs on 2026-12-26 (headless `--mode=fast`, no
rendering). Every number below is read from the recorded CSV/JSON files.

### Training run (`data/runs/train_qlearning`)

| Metric | Value |
| --- | --- |
| Training episodes | 55 (+ 3 greedy post-eval episodes) |
| Goal reached, ground truth | **21 / 55** training episodes; `success` = `success_gt` on all 58 episodes |
| First success / last 10 | episode **34** / **10 of 10** |
| Best episode reward / mean of last 5 | 59.15 / 57.38 |
| Macro steps / simulated time / wall time | 3,571 / 9,161.4 s / 1,261.2 s (~21 min training; 1,331.4 s = 22.2 min including post-eval, RTF 7.13x) |
| Collisions | 273, all front-IR `wall_aborted`; 134 accelerometer-confirmed impacts during braking, 0 impact-only aborts |
| Q-table | **114 states**, **353,241 tabular Q-updates** (3,571 online + 342,528 replay + 7,142 episode-end sweep), final 3,571 stored visits |
| Cells visited during training | 26 / 36 |
| Q-state contexts (3,571 training transitions) | `vision_band` 0/1/2 = 846 / 2,700 / 25; `light_band` 0/1/2 = 1,807 / 3 / 1,761; `side_context` 0 = 3,565, 3 left-only + 3 right-only near-wall events |
| Side-IR steering | active on 1,961 control ticks across training |
| Greedy post-eval (3 episodes) | **3 / 3 solved**, macro steps `[36, 36, 36]`, collisions `[0, 0, 0]`, sim `[102.9, 102.9, 103.1] s`, odometry final error `[4.5, 8.5, 6.8] mm`, goal-pad camera detected in `[152, 144, 144]` ticks from macro step 34 |

### Greedy evaluation demo (`data/runs/eval_demo`, loads the saved best policy)

| Metric | Value |
| --- | --- |
| Policy loaded | `data/policies/epuck_maze_6x6_qlearning_best.npz` (SHA-256 `7dccbd...e79e`, verified equal to training `q_table.npz`) |
| Goal reached | **YES** by hidden ground truth, terminal reason `goal` |
| Route length | **36 macro steps** = shortest possible (22 forward + 7 left + 7 right), 23 / 36 cells visited, reward 59.20 |
| Collisions / wall hits / impacts | **0 / 0 / 0** (all 36 primitives `success`) |
| Duration | 102.9 s simulated (3,217 ticks at 32 ms), 13.9 s wall-clock at RTF 7.43x |
| Camera goal pad | green pad detected in **136 ticks** (macro steps 34-35), first at step 34, max 252 green pixels |
| Odometry vs hidden truth | final **6.13 mm / -0.135 deg**; max position error 6.18 mm; max heading error 1.88 deg |
| Motor envelope | max wheel command 5.56 rad/s, max encoder wheel speed 5.56 rad/s, max linear speed 0.1104 m/s, max yaw rate 1.78 rad/s; encoder steps L 0..59,213, R 0..59,253 |
| IR sensors (all 8) | min 54.9..56.8 raw, max 77.3..79.2 raw (every channel varies, std ~3.3 raw); front max 78.8 filtered; open-space mean 67.2; side-IR steering active 28 ticks |
| Light sensors (all 8) | mean range 1,893..3,068 raw; `light_band` 0/2 = 18 / 18 transitions |
| Accelerometer | `|a|` max 9.91 m/s^2 (gravity), impact detector median 0.019 / max 0.099 m/s^2, below the 0.20 threshold (clean run, no impacts) |
| Camera | brightness 31.8..119.0 grey, frames refreshed on 12.5% of ticks (every 8th tick); `vision_band` 0/1/2 = 7 / 28 / 1 transitions |

The saved policy and the complete first 6 x 6 run datasets are preserved for
later use in `data/datasets/epuck_maze_6x6_qlearning/` and `data/policies/`
(see Section 1). The shipped default config is now training-first; the eval
preset `EPUCK_MAZE_CONFIG=config_eval_6x6.json` loads the archived dataset
policy for greedy 6 x 6 evaluation.

---

## 8. Analysis report

`tools/analyze_run.py` produces 15 PNG plots plus `summary.md` and
`metrics.json`:

- **Training**: learning curve, episode length/epsilon/collisions, success
  curve, TD error and start-state Q-values, sensor-context counts, cell-visit
  heatmap, greedy policy maps for the four headings, sample training
  trajectories (odometry vs hidden ground truth), post-eval trajectories.
- **Eval demo**: trajectory map, all 8 IR proximity sensors, motor tracking
  (commanded vs measured wheel speeds, body speed, yaw rate, odometry heading),
  odometry vs ground truth, camera/light/accelerometer panel, and the macro
  action timeline.
- **Machine-readable**: `report/metrics.json` with summaries (including
  per-context transition counts, side-IR steering ticks, primitive outcomes and
  eval per-sensor ranges) and `report/summary.md`.

---

## 9. Limitations and notes

- Each world is deterministic, and a Q-table is keyed by grid/odometry pose
  cells, so it is maze-specific. The world-aware controller now works on every
  generated maze world in `worlds/` (including pillar/blocked cells), but each
  world needs its own training run/Q-table and does not transfer across mazes
  without retraining; it is not a general vision-based maze solver.
- Goal detection for learning/termination uses the odometry cell estimate.
  Ground-truth success is always logged separately and is the metric reported
  in the report; the two matched in the runs recorded here.
- Some poses are never visited during training (26 of 36 cells were visited in
  the recorded run); their Q-rows do not exist. Greedy evaluation relies on the
  learned rows along the route and the context-level backoff for under-visited
  sensor contexts.
- The saved `data/policies/epuck_maze_6x6_qlearning_best.*` files and the
  `data/datasets/epuck_maze_6x6_qlearning/` archive are read-only snapshots of
  the first best 6 x 6 run. Training-first defaults create auto-tagged run
  folders and never touch them. Retraining with
  `EPUCK_MAZE_RUN_TAG=train_qlearning` refreshes only that active run folder;
  copy a new table into `data/policies/` manually if you want to promote it,
  and rebuild/re-verify the dataset archive explicitly if desired.
- Camera/light/IR raw values and thresholds are calibrated for the generated
  arena family and its lighting; custom worlds with different lighting,
  materials or corridor dimensions may require recalibrating `config.json`
  sensor thresholds (each run logs fresh calibration and sensor ranges).
- The e-puck camera is deliberately sampled at ~3.9 fps and the motor layer
  adds slew/saturation/quantisation, so datasets are noisier and slower than
  an ideal kinematic simulation.
