# Project Status (`THE DOOM LAB`)

Current snapshot of the workspace, active ViZDoom configuration, calibrated sensor constants, Cython modules, and execution flow.

---

## 1. Current Project State

- **Workspace & Toolchain**
  - Python virtual environment: `vizdoom_env/` (Python `3.11.0` 64-bit on Windows, `vizdoom` `1.3.3`, `numpy` `2.4.6`, `Cython` `3.3.2`).
  - Cython build setup: [setup.py](file:///c:/Users/yaaas/Desktop/AI%20Project/setup.py) compiles [agent_logic.pyx](file:///c:/Users/yaaas/Desktop/AI%20Project/agent_logic.pyx) in-place with 64-bit MinGW-w64 (`--compiler=mingw32`, `-DMS_WIN64 -D_AMD64_ -O2`, `NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION`, `language_level=3`).
  - Compiled extension: `agent_logic.cp311-win_amd64.pyd`.
  - Workspace IDE config: [.vscode/settings.json](file:///c:/Users/yaaas/Desktop/AI%20Project/.vscode/settings.json) points to `vizdoom_env/Scripts/python.exe`.
- **Phase Status**
  - **Phase 1 (Unified Agent & Manual Harness): Complete** — [main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py) supports headless AI `Mode.PLAYER` (default) and `--manual` `Mode.ASYNC_SPECTATOR`, with `depth_buffer`, `labels_buffer`, and `GAME_VARIABLES` enabled.
  - **Phase 2 — Part 1 (Depth Buffer to World Coordinates Projection): Complete** — Doom coordinate conventions and sensor constants are empirically calibrated on `freedoom2.wad` (`map01`), and high-speed Cython projection (`project_depth_to_world`, `build_dynamic_label_mask`) is implemented and verified in [agent_logic.pyx](file:///c:/Users/yaaas/Desktop/AI%20Project/agent_logic.pyx).
  - **Phase 2 — Part 2 (Real-Time Watch Mode, Cython 2D Occupancy Grid, Diagnostics & Benchmarking): Complete** — Added `--watch` real-time playback (`800x600`, `frame_skip=1`, ~35 FPS), `--save-map PATH` pure-Python PNG nav-grid visualizer, `--manual --log-csv PATH` telemetry logging, and `--benchmark N` seeded evaluation runner in [main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py).
  - **Phase 2 — Part 3 (Stage A Map Accuracy Fixes & Stage B Cython Frontier Exploration + A*): Complete** — Diagnosed and fixed visited-vs-occupied map conflicts in [agent_logic.pyx](file:///c:/Users/yaaas/Desktop/AI%20Project/agent_logic.pyx) (`wall_sat`, `DEPTH_OFFSET=1.0`, `max_d` on `[0.42, 0.52]`, `CELL_SIZE=16.0`, visited-cell safeguard, free-only inflation) and implemented Cython frontier clustering, binary-heap 8-connected A* (no corner cutting), lookahead path follower, stuck/door `USE` recovery, and debug PNG overlays.
  - **Phase 2 — Part 4 (Combat Override, Pickup Memory, Optional `--exit X Y` Goal): Complete** — Expanded grid to `320x320` (`5120x5120` Doom units) to cover full `map01` bounds from [run1.csv](file:///c:/Users/yaaas/Desktop/AI%20Project/run1.csv). Added living-monster combat override (ignores pickups, corpses, projectiles, and self; aims at nearest threat, fires only when aligned, strafes while fighting, and resumes previous goal), seen health/ammo pickup memory and A* pathing when `health < 55` or `ammo < 15`, and optional `--exit X Y` CLI goal in [main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py) (`set_exit_goal` / `clear_exit_goal`). Eliminated all benchmark deaths (`5/5 -> 0/5`).
  - **Phase 2 — Part 5 (`--route` Replay & Permanent Window-Frontier Blacklist): Complete** — Added `--route CSV_PATH` mode in [main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py) and [agent_logic.pyx](file:///c:/Users/yaaas/Desktop/AI%20Project/agent_logic.pyx) while keeping default exploration mode unchanged. Extracts merged door/exit `USE` actions `(x, y, angle)` and simplifies trails via `<=16`-unit self-loop shortcutting + `8`-unit RDP (`11,856.6 -> 7,642.1` units, `81` waypoints, `4` doors + exit switch). Achieved initial **`5/5` (`100%`) completions**, **`0/5` deaths**, and **`1,636.8` mean tics** (`-1,007.2` vs `2,644` human reference).
  - **Phase 2 — Part 6 (`--route` Speed Optimization): Complete** — Profiled baseline tics (`41.5%` rejoin detours, `23.0%` fighting, `9.6%` door waits, `6.1%` turning, `5.4%` stuck recovery; `6.99 u/tic` overall / `8.68 u/tic` running) and eliminated `wp21-24`, `wp34-40`, and `wp57-67` stalls. Added `TURN_LEFT_RIGHT_DELTA` to `AGENT_BUTTONS` (index `9`, 10 channels total) for 1-tic turning, door facing, and combat aiming; added SR40 strafe-running (`forward + strafe + SPEED` at `±38.66°`) on clear straights; switched `--route` combat to selective move-and-shoot (engaging only route-blocking or survival-threatening monsters while projecting movement onto the route vector); replaced raw waypoint-distance rejoin with cross-track segment distance; added safe forward waypoint advancement, temporary 3×3 ledge blocking on stalls, and permanent blacklisting of stuck pickups; tightened `--route` pickup detours to `HP < 35` or `ammo < 6` within nearby A* range. Improved tuning seeds `1000–1004` from **`1,636.8` -> `612.4` mean tics** (`-62.6%`, `5/5` exits, `0/5` deaths, `0` stalls, `11.12 u/tic` overall) and validated on unused seeds `2000–2019` with **`20/20` (`100%`) exits**, **`0/20` deaths**, **`664.2` mean / `653.5` median / `798` worst tics**, and **`87.9` mean HP**. Exploration mode verified intact.
  - **Pending (Phase 3+):** Bounding `build_nav_grid()`/`detect_frontiers()` scans to active explored bounds, direct vertical-profile window-sill detection for zero-trial exploration, and RL integration.

---

## 2. Execution Modes, Buffers & GameVariables

Entry point: [main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py)

| Mode | CLI Flag | ViZDoom Mode | Default Res | Window / Pacing | Buffers Enabled |
|---|---|---|---|---|---|
| **AI Agent (fast/headless)** | *(default)* | `vzd.Mode.PLAYER` | `160x120` | Headless (`--visible` optional), unthrottled; `--seed`, `--save-map PATH`, `--route CSV` optional | `RGB24` screen, `depth_buffer` (`uint8`), `labels_buffer` (`uint8`) |
| **AI Benchmark (seeded)** | `--benchmark N` | `vzd.Mode.PLAYER` | `160x120` | Headless, `N` seeded episodes (`--seed`, default `1000`), reports completion/tics/deaths/HP/explored/latency/failures | `RGB24` screen, `depth_buffer` (`uint8`), `labels_buffer` (`uint8`) |
| **AI Watch (real-time)** | `--watch` | `vzd.Mode.PLAYER` | `160x120` logic -> `800x600` display | Headless ViZDoom (`160x120`, matches benchmark bit-exact) upscaled to `800x600` `pygame-ce` window at `35` FPS (`frame_skip=1`, supports `--route`, `--seed`) | `RGB24` screen, `depth_buffer` (`uint8`), `labels_buffer` (`uint8`) |
| **Human Play** | `--manual` | `vzd.Mode.ASYNC_SPECTATOR` | `800x600` | Visible + full HUD, `+use_mouse 1 +freelook 1`; `--log-csv PATH` optional | `RGB24` screen + `GAME_VARIABLES` |

- **Supported 4:3 Resolutions (`RESOLUTIONS`):** `160x120`, `320x240`, `640x480`, `800x600`.
- **Enabled `GAME_VARIABLES` Order (indices `0`–`5`):**
  1. `0`: `HEALTH`
  2. `1`: `AMMO2`
  3. `2`: `POSITION_X`
  4. `3`: `POSITION_Y`
  5. `4`: `ANGLE`
  6. `5`: `KILLCOUNT`

---

## 3. Unified Button Mapping

[main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py) defines `AGENT_BUTTONS` (10 channels) used by both `agent_logic.decide_action()` and manual play, with 2 extra channels appended in `create_manual_game()`:

| Index | Ability (`vzd.Button`) | Scope | Purpose / [_vizdoom.ini](file:///c:/Users/yaaas/Desktop/AI%20Project/_vizdoom.ini) Binding |
|---|---|---|---|
| `0` | `MOVE_FORWARD` | Agent + Manual | Move forward (`w`, `uparrow`, `mouse3`) |
| `1` | `MOVE_BACKWARD` | Agent + Manual | Move backward (`s`, `downarrow`) |
| `2` | `TURN_LEFT` | Agent + Manual | Turn left (`leftarrow`) |
| `3` | `TURN_RIGHT` | Agent + Manual | Turn right (`rightarrow`) |
| `4` | `MOVE_LEFT` | Agent + Manual | Strafe left (`a`, `,`) |
| `5` | `MOVE_RIGHT` | Agent + Manual | Strafe right (`d`, `.`) |
| `6` | `ATTACK` | Agent + Manual | Fire current weapon (`mouse1`, `ctrl`) |
| `7` | `USE` | Agent + Manual | Open doors / press switches (`e`, `space`) |
| `8` | `SPEED` | Agent + Manual | Run / sprint (`shift`, `mouse4`) |
| `9` | `TURN_LEFT_RIGHT_DELTA` | Agent + Manual | Continuous horizontal turning/aiming (`+right`, `-left`, deg/tic; `use_mouse=true`) |
| `10` | `LOOK_UP_DOWN_DELTA` | Manual only | Vertical mouse look (`freelook=true`) |
| `11` | `JUMP` | Manual only | Jump (`pad_y=+jump`) |

---

## 4. Calibrated Doom Sensor Constants (`freedoom2.wad`, `map01`)

Empirically verified against ViZDoom `1.3.3`:

- **World Coordinate Frame & Basis Vectors:**
  - `ANGLE` is in degrees `[0, 360)` with `0° = +X` (East) and `90° = +Y` (North); `TURN_LEFT` increases `ANGLE`, `TURN_RIGHT` decreases `ANGLE`.
  - `forward = (cos(theta), sin(theta))`, `right = (sin(theta), -cos(theta))` where `theta = ANGLE * pi / 180`.
- **Horizontal FOV (4:3 Resolutions):**
  - `DEFAULT_FOV_DEG = 90.0°` (`tan(FOV_x / 2) = 1.0`) for `RES_160X120` through `RES_800X600`.
- **Depth Buffer (`uint8`, `0..255`):**
  - `DEPTH_SCALE = 7.125` Doom map units per `uint8` depth tick with `DEPTH_OFFSET = 1.0`: calibrated perpendicular depth is `z_c = (d + 1.0) * 7.125` (reduces North-wall mean abs error from `7.01` to `1.06` units).
  - `0` = invalid/near; ViZDoom's software renderer saturates wall pixels (`labels_buffer == 0`) at `wall_sat = 63` for `160x120` (`~456` units), `127` for `320x240`, and `255` for `640x480`/`800x600`. Saturated wall values are treated as max-range free rays (`is_wall_hit = 0, is_valid_ray = 1`).
- **Horizon Slice:**
  - `HORIZON_TOP_FRAC = 0.42`, `HORIZON_BOT_FRAC = 0.52` (rows `50..62` at `160x120`), taking per-column **`max_d`** across valid non-dynamic pixels so ascending 2.5D stair risers and doorway overhangs no longer project as solid walls while full-height walls and closed doors remain solid.
- **Dynamic Object Filtering (`labels_buffer` / `state.labels`):**
  - `labels_buffer` values `0` (walls/upper geometry) and `1` (floor/flats) represent static map geometry and do not appear in `state.labels`.
  - Dynamic actors/things (enemies, pickups, `DoomPlayer`/`Self`, projectiles) appear in `state.labels` with dynamic `label.value` IDs and are masked out via a 256-entry `uint8` lookup table.

---

## 5. Occupancy Grid Architecture & Cython Module ([agent_logic.pyx](file:///c:/Users/yaaas/Desktop/AI%20Project/agent_logic.pyx))

- **Grid Geometry & Log-Odds Parameters:**
  - `GRID_SIZE = 320` (`320 x 320` `int8` `log_odds_grid`, `uint8` `nav_grid`, and `uint8` `visited_grid`), `CELL_SIZE = 16.0` Doom map units (`5120 x 5120` units total, covering `±2560` units from spawn to encompass all of `map01` including `X = 2064`).
  - Episode origin `(start_x, start_y)` is anchored at grid center `(160, 160)`.
  - Pure-C `nogil` integer Bresenham raycaster (`bresenham_ray`) decrements interior cells by `L_FREE = -1`, increments endpoint cells by `L_OCC = +3` only when `is_wall_hit == 1` (never marking the player's own cell `(x0, y0)` as occupied), deduplicates per-frame cell updates via `uint32` stamp arrays (`_free_stamp`, `_occ_stamp`), skips invalid/occluded columns (`is_valid_ray == 0`), and clamps values to `[-12, +12]`.
  - `build_nav_grid()` classifies `log_odds <= -2` -> `NAV_FREE (1)`, `log_odds >= 2` -> `NAV_OCCUPIED (2)` (raw wall), else `NAV_UNKNOWN (0)`. As a safeguard, cells in `visited_grid` are forced traversable (`NAV_FREE`), while raw conflicts (`visited == 1` and `log_odds >= 2`) are still counted without the override in `get_occupancy_stats()['visited_raw_occ_conflicts']`. Pass 2 inflates only `NAV_FREE` 8-neighbors of unvisited raw occupied cells to `NAV_INFLATED (3)` (never inflating `NAV_UNKNOWN`), preventing phantom outer-wall frontiers.
- **Exploration & Pathfinding (Cython):**
  - `detect_frontiers(min_cluster_size=2)`: Cython frontier mask + 8-connected BFS clustering, snapping cluster centroids to traversable member cells (preferring `NAV_FREE`).
  - `astar_path(sx, sy, gx, gy)`: Pure-C `nogil` 8-connected A* with a binary min-heap, strict no-corner-cutting on diagonals, blocked unvisited raw walls (`NAV_OCCUPIED`) and `NAV_UNKNOWN`, and `3.5x` traversal cost on `NAV_INFLATED` cells.
  - `decide_action(...)`: Frontier selection by `path_cost / (1.0 + 0.5 * sqrt(size))`, goal persistence until invalid/reached/blacklisted, 90-step no-progress watchdog, lookahead waypoint follower (`48` units, `SPEED=1`, `±8°` turning dead zone), stuck recovery (`USE` press/release -> backup & replan), and recessed door-like obstacle probing when no reachable frontiers remain.
- **Exposed Python Functions:**
  - `build_dynamic_label_mask(labels) -> uint8[256]`
  - `project_depth_to_world(...) -> dict` (includes `is_valid_ray`)
  - `reset_occupancy_map(start_x, start_y)`
  - `update_occupancy_map(depth_buf, labels_buf, labels_meta, game_vars) -> dict`
  - `build_nav_grid() -> uint8[256, 256]`
  - `get_nav_grid() -> uint8[256, 256]` (`0=Unknown, 1=Free, 2=RawOcc, 3=Inflated`)
  - `get_visited_grid() -> uint8[256, 256]`
  - `get_log_odds_grid() -> int8[256, 256]`
  - `get_occupancy_stats() -> dict` (`free_cells`, `raw_occupied_cells`, `inflated_cells`, `occupied_cells`, `unknown_cells`, `visited_cells`, `visited_raw_occ_conflicts`)
  - `detect_frontiers(min_cluster_size=2) -> (clusters, all_frontiers)`
  - `astar_path(sx, sy, gx, gy) -> (path, cost)`
  - `get_planner_debug_state() -> dict` (`frontiers`, `goal`, `goal_is_door`, `path`)
  - `world_to_grid(wx, wy) -> (gx, gy)`
  - `grid_to_world(gx, gy) -> (wx, wy)`
  - `decide_action(screen_buf, depth_buf, labels_buf, game_vars, step, labels_meta=None) -> list[int]`
  - `set_exit_goal(wx, wy)` / `clear_exit_goal()`
  - `set_route(waypoints)` / `clear_route()` / `get_route_debug_state()`

---

## 6. Verification & Run Commands

- **Wall-Stability Verification (Part 1, `freedoom2.wad`, `map01`, `160x120`):**
  - Rotation in place: median NN error `1.66`–`2.77` units (`12.5`–`26.4 µs`/frame).
  - Translation: median NN error `0.33`–`3.64` units (`16.0`–`34.5 µs`/frame).
- **Stage A Map Conflict Verification (without visited override, `freedoom2.wad`, `map01`, `160x120`):**
  - **Before fix (`CELL_SIZE=24`, `d * 7.125`, `min_d` on `[0.48, 0.52]`, `wall_sat=255`):** `10/78` (`12.8%`) visited cells marked `raw_occ` in 500 steps, plus a 9-cell vertical black seam across the staircase (`gx=139, gy=127..135`).
  - **Root causes proven:** (1) Wall depth saturation at `d = 63` (`90,662` pixels at `d=63`, `0` above `63` at `160x120`), planting fake walls at `449` units; (2) systematic `-7.0` unit depth underestimate (`z_c = 7.075*d + 8.03`, fixed by `(d + 1.0) * 7.125`, MAE `7.01 -> 1.06` units) combined with `CELL_SIZE = 24 > 16` player radius causing wall faces and hugging player poses to share a cell; (3) ascending stair risers at eye level when viewed from `z = -64` (`min_d` latched onto risers instead of open air above).
  - **After fix (NO override):** `0/109` (`0.0%`) at 500 steps and `0/179` (`0.0%`) at 1000 steps on the patrol baseline; `11/2755` (`0.40%`) across 5 full multi-room exploration episodes (seeds `1000..1004`, 0–7 per episode, mostly doors closing behind the agent).
- **Manual Reference Run ([run1.csv](file:///c:/Users/yaaas/Desktop/AI%20Project/run1.csv), `map01`, `skill=2`):**
  - Outcome: **`exit`** in **`2,644` tics** (`tic 3..2647`, `11,856.6` units traveled), bounds `X ∈ [-207.9, 2064.0]`, `Y ∈ [-1135.9, 384.9]`.
  - Key `USE` positions: `(630.1, -144.7)` & `(687.8, -155.4)` (east starting door), `(1766.1, -137.7)` & `(1807.8, -156.5)` (far east door), `(1962.0, -461.1)` (east-wing south door), `(704.5, -1024.8)` (south-corridor west door), and **`(228.0, -648.2)`** (exit switch, `ang=99.1°`).
- **Combat, Pickup Pathing & `--exit 228.0 -648.2` Benchmark (`seeds 1000..1004`, `160x120`):**
  - **Before (exploration only, timeout `3500`):** `0/5` completions, **`5/5` deaths** (all killed by `Zombieman` hitscan with `50–65` unused ammo, `0–1` kills), mean `2556.6` tics, mean `4859.6` explored cells (`3446.2` free), latency mean **`0.318 ms`** / median `0.249 ms` / p95 `0.588 ms`.
  - **After (combat + pickup memory + `--exit 228.0 -648.2`, timeout `3500`):** `0/5` completions, **`0/5` deaths** (`5/5` survived full timeout at `100–103` HP with `3–4` kills/episode and `33–51` ammo left), mean `3501.0` tics, mean **`6300.4`** explored cells (`4336.2` free), latency mean **`0.630 ms`** / median `0.518 ms` / p95 `1.059 ms`.
  - **After (timeout `5000`, `--exit 228.0 -648.2`):** `0/5` completions, **`0/5` deaths**, mean `5001.0` tics, mean **`6513.6`** explored cells (`4466.4` free, min `6407`, max `6712`), latency mean **`0.631 ms`** / median `0.504 ms` / p95 `1.087 ms`.
- **`--route run1.csv` Benchmark (`160x120`, `skill=2`, timeout `5000`):**
  - **Extracted route:** `81` waypoints (`4` merged doors + exit switch), path simplified `11,856.6 -> 7,642.1` units (`loop_tol=16`, `rdp_eps=8`).
    - Doors: `wp[20] (687.8, -155.4) @ 7.4°`, `wp[41] (1807.8, -156.5) @ 11.2°`, `wp[54] (1969.1, -506.0) @ 277.4°`, `wp[66] (674.8, -1020.0) @ 185.4°`; Exit: `wp[80] (228.0, -648.2) @ 99.1°`.
  - **Part 5 Baseline (`seeds 1000..1004`):** **`5/5` (`100.0%`) completions**, **`0/5` deaths**, tics **`1341, 1344, 1734, 2210, 1555`** (mean **`1636.8`**, median **`1555.0`**, worst **`2210`** vs `2644` human reference = **`-1007.2` tics**), final HP mean **`92.6`** (`min=83.0, max=100.0`), `6.99 u/tic` overall (`8.68 u/tic` running), `30` recoverable stalls (`wp21-24`, `wp34-40`, `wp57-67`, `wp80`), step latency mean **`0.436 ms`** / median **`0.402 ms`** / p95 **`0.607 ms`**.
  - **Part 6 Optimized — Tuning Set (`seeds 1000..1004`):** **`5/5` (`100.0%`) completions**, **`0/5` deaths**, tics **`655, 613, 606, 590, 598`** (mean **`612.4`**, median **`606.0`**, worst **`655`** vs `2644` human reference = **`-2031.6` tics**, **`-1024.4` tics / `-62.6%`** vs Part 5 baseline), final HP mean **`88.0`** (`min=70.0, max=100.0`), `11.12 u/tic` overall (`11.51 u/tic` running), **`0` failure/stall points**, step latency mean **`0.531 ms`** / median **`0.509 ms`** / p95 **`0.690 ms`**.
  - **Part 6 Optimized — Unused Validation Set (`seeds 2000..2019`):** **`20/20` (`100.0%`) completions**, **`0/20` deaths**, **`0/20` timeouts**, tics mean **`664.2`**, median **`653.5`**, best **`591`**, worst **`798`** (`-1979.8` tics vs `2644` human reference), final HP mean **`87.9`** (`min=68.0, max=102.0`), explored mean **`8165.9`** cells (`5990.4` free), `16` recoverable stalls across 20 episodes (all recovered), step latency mean **`0.535 ms`** / median **`0.507 ms`** / p95 **`0.713 ms`**.
  - **`--watch` Parity Check (`--route run1.csv --seed 1000 --episode-timeout 5000`):** Without `--watch` vs with `--watch` (`160x120` ViZDoom logic upscaled to `800x600` `pygame-ce` window at `35` FPS) produced bit-exact identical results: **`655` vs `655` tics**, `outcome=exit`, `hp=95.0`, `free=6181`, `raw_occ=1091`, `inflated=1151`.

---

## 7. Open Problems

1. **Impassable open windows blocking progression to the far-east door (`0/5` completions despite `0/5` deaths):** In the central two-pillar hall, three wide windows along the south wall (`Y ≈ -320`) are open at eye level, letting rays mark the entire southern courtyard (`~2,000` cells) as `NAV_FREE` with large cyan frontiers. Because the temporary window block expires after `600` steps, the agent cycles through the three windows instead of exhausting frontiers and probing the far-east door at `(1766, -138)` that leads to the exit. Fixing this requires detecting waist-high window sills from vertical depth steps (below-horizon wall + eye-level opening) or making confirmed impassable window cells persistent.
2. **Grid-scan latency at `320x320` (`0.318 ms -> 0.630 ms`):** Expanding the grid from `256x256` to `320x320` (`1.56x` cells) increased per-step latency because `build_nav_grid()` and `detect_frontiers()` scan the full grid; bounding scans to the active explored bounding box will bring latency back under `0.35 ms/step`.
3. **Door re-closing & dynamic obstacles:** Doors that close behind the player can temporarily create isolated raw-occupied conflicts on previously visited doorway cells (safely overridden by `_visited_grid` and stuck `USE` recovery).

```powershell
# Compile Cython extension in-place (MinGW-w64)
.\vizdoom_env\Scripts\python.exe setup.py build_ext --inplace --compiler=mingw32

# Run AI agent mode with optional --exit goal and debug PNG
.\vizdoom_env\Scripts\python.exe main.py --max-steps 3500 --exit 228.0 -648.2 --save-map debug_occupancy_map.png

# Run seeded benchmark (N episodes) in --route mode
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --benchmark 5 --seed 1000 --episode-timeout 5000 --save-map debug_occupancy_map.png

# Run seeded benchmark (N episodes) in default exploration mode with optional --exit goal
.\vizdoom_env\Scripts\python.exe main.py --benchmark 5 --episode-timeout 3500 --exit 228.0 -648.2 --save-map debug_occupancy_map.png

# Watch AI agent play in real time (160x120 benchmark logic upscaled to 800x600, ~35 FPS)
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --seed 1000 --watch

# Run manual human-play mode with optional CSV telemetry logging
.\vizdoom_env\Scripts\python.exe main.py --manual --log-csv run1.csv
```
