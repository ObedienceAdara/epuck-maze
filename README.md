# e-puck Maze (Webots R2027a)

Webots project with a 6 x 6 cell perfect maze on a plain floor and an e-puck
placed at the start.

## Project layout

```text
epuck-maze/
  worlds/
    epuck_maze.wbt        Maze world (arena, walls, pads, e-puck)
  controllers/
    epuck_maze/
      epuck_maze.py       Starter controller (idle for now)
  protos/                 Project-local PROTOs (empty for now)
  plugins/                Project-local plugins (empty for now)
  libraries/              Project-local controller libraries (empty for now)
```

## Maze

- Grid: 6 x 6 cells, 0.34 m cell pitch
- Corridor clear width: 0.30 m (cell pitch minus 0.04 m wall thickness)
- Walls: 0.04 m thick, 0.12 m high
- Arena: 2.04 m x 2.04 m plain floor with 0.04 m thick, 0.12 m high border walls
- Start: bottom-right cell in the default Webots view (blue pad); world coordinates `(-0.85, -0.85)`, e-puck facing world +X
- Goal: top-left cell in the default Webots view (green pad); world coordinates `(0.85, 0.85)`
- Default Viewpoint: top-down at `(0, 0, 3.8)`, which shows world +X to the left and +Y up
- Layout: perfect maze (no loops), generated with a seeded depth-first search

## Run

From this directory:

```powershell
webots worlds\epuck_maze.wbt
```

Or from anywhere:

```powershell
webots "C:\Users\HP\Documents\Webots\epuck-maze\worlds\epuck_maze.wbt"
```

The e-puck uses the local `epuck_maze` controller, which currently only keeps
the robot alive. Maze-solving behaviour is the next step.
