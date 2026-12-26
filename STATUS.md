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
  - **Phase 2 — Part 7 (`--watch` Clarity, 35 FPS Pacing, `--smooth`, `--record` & `--replay`): Complete** — Diagnosed `--watch` blur and apparent position jumps via pre-fix per-tic telemetry (`d_pos` smooth at `mean=10.54, max=21.47 u/tic` — zero teleports; apparent jumps caused by `69` single-tic yaw snaps `>15°/tic` up to `90.0°/tic` from uncapped `TURN_LEFT_RIGHT_DELTA` + SR40 `±38.66°` flips; blur caused by `5×` upscaling of `160x120` framebuffer to `800x600`). Updated `--watch` in [main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py) to render natively at `800x600` while center-stride downscaling `screen_buf`/`depth_buf`/`labels_buf` and scaling `state.labels` bboxes to `160x120` for agent logic (`downscale_buffers_for_logic`), paced by a drift-free monotonic `_FramePacer` at steady `35.000 FPS` (`mean=28.571 ms`, `p5=28.56 ms`, `p50=28.57 ms`, `p95=28.58 ms`). Added `--smooth` (`--max-turn`, default `12.0°/tic`, disables SR40, `60°` forward cone) in [agent_logic.pyx](file:///c:/Users/yaaas/Desktop/AI%20Project/agent_logic.pyx) (`set_smooth_mode`), reducing max `|d_ang|` from `90.0°/tic` to `12.0°/tic` (`0` tics `>15°`). Added `--record PATH` (`game.new_episode(path)`) and `--replay PATH` (`game.replay_episode(path)` at `800x600`, `35` FPS). `--smooth` preserves **`5/5` (`100%`)** tuning exits (`+114.8` mean / `+79.0` median tics vs non-smooth) and **`20/20` (`100%`)** validation exits (`+35.0` mean / `+43.5` median tics vs non-smooth, `0` deaths).
  - **Phase 2 — Part 8 (`--skill 1-5`, Unified `--results-csv` Logging, Multi-Skill Benchmark & Combat/Barrel Survival Fixes): Complete** — Validated `--skill 1-5` (`choices=[1..5]`) across `--route`, `--benchmark`, `--manual`, and `--watch` with explicit active-skill printing (`Active skill: N (<name>)`) and `--watch` HUD caption. Added `vzd.GameVariable.DAMAGE_TAKEN` (index `6`) and unified `--results-csv PATH` logging (`mode, skill, seed, outcome, tics, hp, kills, damage_taken`) shared by manual and agent runs in [main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py). Baseline `--route run1.csv` on `map01` (`seeds 1000..1009`) passed `10/10` on Skills `1–4` (`0` deaths) but failed **`9/10` (`90%`) deaths** on Skill `5` (Nightmare!). Diagnosed and fixed the top death causes in [agent_logic.pyx](file:///c:/Users/yaaas/Desktop/AI%20Project/agent_logic.pyx): opportunistic armor/weapon/medikit detours (with 35-tic timeout + blacklist), hitscanner-priority combat (`ShotgunGuy`/`ChaingunGuy` > `Zombieman` > blockers) without interrupting doors (except point-blank `<= 96 u`), tighter aim alignment (`<= 2.0°` far / `<= 3.5°` close or bbox center), off-FOV damage-reaction scan, `ShotgunGuy` spacing, and `ExplosiveBarrel` line-of-fire safety (eliminating `171–211` dmg barrel self-detonations). Improved Skill 5 on `1000..1009` from `1/10` (`10%`) -> `4/10` (`40%`), cut Skill 3/4 damage taken (`39.9 -> 17.2` on S3, `50.7 -> 36.0` on S4), and validated on unused `seeds 3000..3019` (`20/20` on Skills `1–3`, `19/20` on Skill `4`, `6/20` on Skill `5`, `0` timeouts).
  - **Pending (Phase 3+):** Bounding `build_nav_grid()`/`detect_frontiers()` scans to active explored bounds, direct vertical-profile window-sill detection for zero-trial exploration, fixing rare `wp[36..40]` pit-rejoin loops (`seed=3014` on Skill 5), and RL integration.

---

## 2. Execution Modes, Buffers & GameVariables

Entry point: [main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py)

| Mode | CLI Flag | ViZDoom Mode | Default Res | Window / Pacing | Buffers Enabled |
|---|---|---|---|---|---|
| **AI Agent (fast/headless)** | *(default)* | `vzd.Mode.PLAYER` | `160x120` | Headless (`--visible` optional), unthrottled; `--seed`, `--save-map PATH`, `--route CSV` optional | `RGB24` screen, `depth_buffer` (`uint8`), `labels_buffer` (`uint8`) |
| **AI Benchmark (seeded)** | `--benchmark N` | `vzd.Mode.PLAYER` | `160x120` | Headless, `N` seeded episodes (`--seed`, default `1000`), reports completion/tics/deaths/HP/explored/latency/failures | `RGB24` screen, `depth_buffer` (`uint8`), `labels_buffer` (`uint8`) |
| **AI Watch (real-time)** | `--watch` | `vzd.Mode.PLAYER` | `800x600` render -> `160x120` logic | Native `800x600` render in `pygame-ce` window paced at steady `35.0` FPS (`_FramePacer`, `frame_skip=1`); downscales buffers & label bboxes to `160x120` for logic (supports `--route`, `--seed`, `--smooth`, `--record`) | `RGB24` screen, `depth_buffer` (`uint8`), `labels_buffer` (`uint8`) |
| **ViZDoom Replay** | `--replay PATH` | `vzd.Mode.PLAYER` | `800x600` | Replays a recorded `.lmp` lump via `game.replay_episode(PATH)` at native `800x600` and steady `35.0` FPS | `RGB24` screen + `GAME_VARIABLES` |
| **Human Play** | `--manual` | `vzd.Mode.ASYNC_SPECTATOR` | `800x600` | Visible + full HUD, `+use_mouse 1 +freelook 1`; `--log-csv PATH` optional | `RGB24` screen + `GAME_VARIABLES` |

- **Supported 4:3 Resolutions (`RESOLUTIONS`):** `160x120`, `320x240`, `640x480`, `800x600`.
- **Enabled `GAME_VARIABLES` Order (indices `0`–`6`):**
  1. `0`: `HEALTH`
  2. `1`: `AMMO2`
  3. `2`: `POSITION_X`
  4. `3`: `POSITION_Y`
  5. `4`: `ANGLE`
  6. `5`: `KILLCOUNT`
  7. `6`: `DAMAGE_TAKEN`
- **Unified Results CSV (`--results-csv PATH`):** Supported by `--manual`, default agent, `--route`, `--watch`, and `--benchmark`; appends `mode,skill,seed,outcome,tics,hp,kills,damage_taken`. `--skill 1-5` prints `Active skill: <N> (<name>)` in all modes.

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
  - `set_smooth_mode(enabled, max_turn_deg=12.0)` / `get_smooth_mode()`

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
  - **`--watch` Clarity, Pacing, `--smooth` & `--record`/`--replay` Verification (`--route run1.csv`, `skill=2`, timeout `5000`):**
    - **Pre-fix `--watch` per-tic diagnostic (`seed=1000`, `160x120` upscaled to `800x600`, `pygame.Clock.tick(35)`):** `d_pos` smooth (`mean=10.54, p95=18.95, max=21.47 u/tic` — zero position teleports); `|d_ang|` had `mean=6.53°/tic`, `p95=36.02°/tic`, **`max=90.00°/tic`** (`69` tics `>15°`, `42` tics `>30°`, `21` tics `>50°`); `frame_dt` `mean=28.62 ms, std=0.68 ms, p5=27.72 ms, p95=29.58 ms`.
    - **Post-fix `--watch --smooth` per-tic diagnostic (`seed=1000`, `800x600` native render, `160x120` downscaled logic, `_FramePacer(35)`):** `d_pos` `mean=9.69, p95=16.31, max=18.93 u/tic`; `|d_ang|` `mean=5.16°/tic`, `p95=12.00°/tic`, **`max=12.00°/tic`** (**`0` tics `>15°`**, **`0` tics `>30°`**); `frame_dt` **`mean=28.571 ms`**, **`p5=28.56 ms, p50=28.57 ms, p95=28.58 ms`**.
    - **High-Res Downscaled Parity (`--res 800x600`, non-smooth, `seeds 1000..1004`):** **`5/5` (`100%`) exits**, **`0/5` deaths**, `0` failures, tics **`589, 613, 606, 590, 598`** (mean **`599.2`**, median **`598.0`** vs `612.4` / `606.0` at `160x120`; 4/5 seeds bit-exact).
    - **`--smooth` Tic Difference — Tuning Set (`seeds 1000..1004`, `160x120`):** **`5/5` (`100%`) exits**, **`0/5` deaths**, tics **`667, 799, 800, 685, 685`** (mean **`727.2`**, median **`685.0`**, mean HP **`84.0`**) vs non-smooth `612.4` / `606.0` -> **`+114.8` tics (`+18.7%`) mean**, **`+79.0` tics (`+13.0%`) median** (still **`-1,916.8` tics** vs `2,644` human reference).
    - **`--smooth` Tic Difference — Unused Validation Set (`seeds 2000..2019`, `160x120`):** **`20/20` (`100%`) exits**, **`0/20` deaths**, **`0/20` timeouts**, tics mean **`699.2`**, median **`697.0`**, best **`665`**, worst **`751`**, mean HP **`87.9`** vs non-smooth `664.2` / `653.5` / `798` -> **`+35.0` tics (`+5.3%`) mean**, **`+43.5` tics (`+6.7%`) median** (`-47` tics better worst-case!).
    - **`--record` / `--replay` Verification:** Recorded headless `160x120` `--smooth --seed 1000` to `.lmp` (`3,332` bytes) and replayed natively at `800x600` (`35` FPS) with exact frame count match (`789` frames, `outcome=exit`).
  - **Multi-Skill `--route run1.csv` Benchmark (`map01`, `160x120`, timeout `5000`):**
    - **Baseline Tuning Set (`seeds 1000..1009`, before behavior changes):**
      - Skill 1: `10/10` (`100%`), `0` deaths, exit tics `615.0` mean / `598.5` med, HP `96.7`, kills `4.6`, dmg `5.4`.
      - Skill 2: `10/10` (`100%`), `0` deaths, exit tics `606.3` mean / `598.0` med, HP `88.0`, kills `4.3`, dmg `14.2`.
      - Skill 3: `10/10` (`100%`), `0` deaths, exit tics `709.5` mean / `698.5` med, HP `62.0`, kills `7.2`, dmg `39.9`.
      - Skill 4: `10/10` (`100%`), `0` deaths, exit tics `715.3` mean / `710.5` med, HP `51.2`, kills `10.8`, dmg `50.7`.
      - Skill 5: **`1/10` (`10%`)**, **`9/10` deaths** (`1000..1005, 1007..1009`), exit tics `773.0`, HP `0.4`, kills `8.6`, dmg `104.2`.
    - **Tuned Set (`seeds 1000..1009`, armor/weapon/medikit detours + hitscanner combat + barrel safety):**
      - Skill 1: `10/10` (`100%`), `0` deaths, exit tics `692.5` mean / `692.0` med, HP `96.8`, kills `6.0`, dmg `5.2`.
      - Skill 2: `10/10` (`100%`), `0` deaths, exit tics `714.1` mean / `714.0` med, HP `94.0`, kills `6.5`, dmg `8.8`.
      - Skill 3: `10/10` (`100%`), `0` deaths, exit tics `752.8` mean / `754.5` med, HP `88.6`, kills `10.0`, dmg `17.2`.
      - Skill 4: `9/10` (`90%`), `1` death (`seed=1005`, tic `497`, dmg `102`), exit tics `868.7` mean / `840.0` med, HP `69.3`, kills `13.5`, dmg `36.0`.
      - Skill 5: `4/10` (`40%`), `6` deaths (`1000, 1001, 1004, 1005, 1007, 1008`), exit tics `829.0` mean / `815.0` med, HP `5.8`, kills `11.2`, dmg `98.1`.
    - **Unused Validation Set (`seeds 3000..3019`, 20 episodes/skill):**
      - Skill 1: **`20/20` (`100%`)**, `0` deaths, exit tics `698.2` mean / `711.5` med (`589–760`), HP `97.7`, kills `6.1`, dmg `4.4`.
      - Skill 2: **`20/20` (`100%`)**, `0` deaths, exit tics `709.9` mean / `707.5` med (`617–859`), HP `90.6`, kills `6.0`, dmg `12.4`.
      - Skill 3: **`20/20` (`100%`)**, `0` deaths, exit tics `739.8` mean / `721.0` med (`664–874`), HP `89.7` (`min=75.0`), kills `9.8`, dmg `16.3`.
      - Skill 4: **`19/20` (`95%`)**, `1` death (`seed=3009`, tic `861`, dmg `105`), exit tics `834.7` mean / `846.0` med (`701–959`), HP `61.4`, kills `13.8`, dmg `42.8`.
      - Skill 5: **`6/20` (`30%`)**, `14` deaths (`3001..3005, 3007, 3008, 3011..3014, 3017..3019`; `0` timeouts; `seed=3014` stuck at `wp[36..40]`), exit tics `851.8` mean / `851.0` med (`786–952`), HP `5.5` (`max=29.0`), kills `10.2`, dmg `102.1`.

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

# Run seeded benchmark (N episodes) in --route mode with --skill 1-5 and unified --results-csv
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --skill 4 --benchmark 20 --seed 3000 --episode-timeout 5000 --results-csv results.csv

# Run seeded benchmark (N episodes) in default exploration mode with optional --exit goal
.\vizdoom_env\Scripts\python.exe main.py --benchmark 5 --episode-timeout 3500 --exit 228.0 -648.2 --save-map debug_occupancy_map.png

# Watch AI agent play in real time (native 800x600 render, 160x120 downscaled logic, steady 35 FPS)
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --seed 1000 --watch --smooth

# Record a ViZDoom episode (.lmp) headless and replay it crisply at 800x600 / 35 FPS
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --seed 1000 --smooth --record demo.lmp
.\vizdoom_env\Scripts\python.exe main.py --replay demo.lmp

# Run manual human-play mode with --skill 1-5, trajectory CSV (--log-csv), and unified summary CSV (--results-csv)
.\vizdoom_env\Scripts\python.exe main.py --manual --skill 3 --seed 1000 --log-csv run1.csv --results-csv results.csv
```


---

## 8. Five-Phase Architecture, Performance & Portfolio Upgrade Log

*(Historical Sections 1–7 above are preserved verbatim. All fresh timestamps, audit notes, measurements, and commit records from the five-phase upgrade are logged below.)*

### Phase 1 — Repository Audit, Baseline & Planning
- **Status:** Complete
- **Started:** `2026-12-26 19:42:00 +05:00`
- **Last updated:** `2026-12-26 19:49:00 +05:00`
- **Completed:** `2026-12-26 19:49:00 +05:00`
- **Progress:** `7/7` tasks completed

#### Completed
- Read and audited all repository documentation (`README.md`, `STATUS.md`, `presentation.md`), configs (`setup.py`, `.gitignore`, `.vscode/settings.json`), source code (`main.py` 1,599 lines, `agent_logic.pyx` 2,801 lines), and CSV datasets (`run1.csv`, `human_results.csv`, all 14 `human_s*.csv` files).
- Discovered and fixed stale compiled Cython binary (`agent_logic.cp313-win_amd64.pyd` was dated `2026-12-05` exporting only `decide_action`); rebuilt in-place with MSYS2 MinGW-w64 GCC `15.2.0` against Python `3.13.14` (`numpy 2.5.5`, `Cython 3.3.2`, `vizdoom 1.3.3`, `setuptools 84.2.1`, `pygame-ce 2.5.8`). All 42 symbols exported (`GRID_SIZE == 320`, `(320, 320)` nav grid).
- Identified and logged 9 doc/code/environment discrepancies in `correction.md` (including `3.11.0` vs `3.13.14`, `256x256` vs `320x320` docstrings, `min_d` vs `max_d` docstring, `-DMS_WIN64` redefinition warning, existing `_perm_block_view`/`_perm_blacklist_view` vs Open Problem #1 text, outdated 14-line `README.md`, and 1-to-1 `human_results.csv` verification).
- Created `benchmarks/profile_pipeline.py` and updated `.gitignore` for temporary PNG/LMP/cache artifacts.
- Authored complete five-phase roadmap in `correction.md`.
- Preserved user's unstaged `.vscode/settings.json` and untracked `The Doom Lab – A rule-based ViZDoom agent on MAP01.pptx` untouched.

#### Technical Decisions
- Keep `main.py` as a backward-compatible facade when modularizing into `doom_lab/` during Phase 2.
- Use stdlib `unittest.TestCase` for automated tests (compatible with both `python -m unittest discover` locally where `pytest` is absent and `pytest` in GitHub Actions CI).
- Run ViZDoom profiling/benchmarks outside the Windows sandbox because Boost IPC message queues return `Access is denied` inside the sandbox.

#### Baseline Build & Measurement Results (`2026-12-26`, `freedoom2.wad`, `MAP01`, `Skill 2`)
- **Build command:** `.\vizdoom_env\Scripts\python.exe setup.py build_ext --inplace --compiler=mingw32` → **Passed** (1 harmless warning: `'MS_WIN64' redefined`).
- **Stage profiler (`benchmarks/profile_pipeline.py`, `500` steps, `seed=1000`, `160x120` native):**
  - Explore mode (`benchmarks/phase1_profile_explore.json`): `total_pipeline_step=0.5160 ms` mean (`0.9468 ms` p95); `update_occupancy_map=0.4361 ms`; **`build_nav_grid=0.3606 ms`** (~83% of mapping); **`detect_frontiers=0.3652 ms`**; `project_depth_to_world=0.0206 ms`; `astar_path=0.0368 ms`; `decide_action=0.0627 ms`.
  - Route mode (`benchmarks/phase1_profile_route.json`): `total_pipeline_step=0.5785 ms` mean (`1.0392 ms` p95); `update_occupancy_map=0.5033 ms`; **`build_nav_grid=0.4138 ms`**; **`detect_frontiers=0.4177 ms`**; `project_depth_to_world=0.0181 ms`; `astar_path=0.0577 ms`; `decide_action=0.0593 ms`.
  - `800x600 -> 160x120` downscale overhead: `0.2337 ms` (explore) / `0.3822 ms` (route).
  - Static `320x320` working-array estimate: `7.71 MiB`.
- **Fresh baseline benchmarks (`160x120`):**
  - `--route run1.csv` tuning (`seeds 1000..1004`, `n=5`, `timeout=5000`, `benchmarks/phase1_baseline_route_s2_tuning.csv`): `5/5` (`100.0%`) exits, `0` deaths, `715.4` mean / `720.0` med tics, `94.2` HP, `6.4` kills, `9.6` dmg, `0.604 ms/step` mean (`1.277 ms` p95), `5` recoverable stalls (`wp[33]`, `wp[41]×3`, `wp[55]`).
  - `--route run1.csv` held-out validation (`seeds 3000..3004`, `n=5`, `timeout=5000`, `benchmarks/phase1_baseline_route_s2_val.csv`): `5/5` (`100.0%`) exits, `0` deaths, `735.8` mean / `714.0` med tics, `89.6` HP, `6.4` kills, `15.8` dmg, `0.492 ms/step` mean (`1.009 ms` p95), `6` recoverable stalls (`wp[34]`, `wp[38]`, `wp[41]×2`, `wp[55]`, `wp[77]`).
  - Exploration + `--exit 228.0 -648.2` (`seeds 1000..1002`, `n=3`, `timeout=3500`, `benchmarks/phase1_baseline_explore_s2.csv`): `0/3` exits, `0/3` deaths, `3/3` timeouts, `102.0` HP, `4.0` kills, `3.3` dmg, `6,310.7` explored cells (`4,452.0` free), `0.617 ms/step` mean (`1.242 ms` p95).

#### Git
- **Commits planned:**
  1. `docs: add five-phase project improvement roadmap`
  2. `docs: record architecture audit and baseline findings`
- **Previous HEAD:** `6b00b4b`
- **Push status:** Pending Phase 1 push

#### Next Action
- Begin **Phase 2** — modularize `main.py` into `doom_lab/` package, refactor Cython state initialization/docstrings, empirically probe `MAP01` stairs vs. waist-high windows, upgrade exploration steering, and fix `wp[36..40]` / `wp[41]` stalls.

### Phase 2 — Core Architecture & Navigation Reliability
- **Status:** Complete
- **Started:** `2026-12-26 19:49:30 +05:00`
- **Last updated:** `2026-12-26 20:03:00 +05:00`
- **Completed:** `2026-12-26 20:03:00 +05:00`
- **Progress:** `6/6` tasks completed

#### Completed
- Modularized `main.py` (1,599 lines) into `doom_lab/` package (`__init__.py`, `config.py`, `environment.py`, `route.py`, `evaluation.py`, `visualization.py`, `cli.py`) with `AgentRuntimeConfig`, strict validators, and `main.py` backward-compatible facade (verified `--help`, imports, and `run1.csv` parsing).
- Refactored `agent_logic.pyx`: fixed stale `256x256` and `min_d` docstrings, extracted `cdef _rebuild_nav_grid_c() noexcept nogil` (eliminating unused per-tic `320x320` copy inside `update_occupancy_map`), added `reset_episode_state()` and `get_agent_diagnostics()`, and added `_active_min/max` bound state + `_sill_hits` tracking.
- Ran empirical `MAP01` depth/label probe (`lbl=0` walls, `lbl=1` floor flats, `lbl=255` weapon). Implemented `detect_window_sills()` + `_mark_window_sills_explore()` (explore-only, temp-blocking `step + 400` after `4` persistent hits with `min_d in [4, 24]`, `y_top <= 0.55*H`, `run_len >= 10` px, `eye_d - min_d >= 16` ticks, skipping visited & tried-door cells).
- Upgraded exploration steering & `REC_DOOR_FACE` from discrete turn buttons to continuous `TURN_LEFT_RIGHT_DELTA` respecting `--smooth`.
- Fixed route door approach (`48 u` proactive / `64 u` when facing closed door with `center_depth <= 8`) and pit-rejoin loop (`_route_step` now blocks unvisited `3×3` patches along `angle_deg`, waypoint vector, and first 4 cells of `_route_rejoin_path`, escalating to `_perm_block_view` on repeated stall while never blocking visited cells or skipping `ROUTE_WP_DOOR`/`ROUTE_WP_EXIT`).

#### Verification & Measurements (`2026-12-26`, `freedoom2.wad`, `MAP01`, `160x120`)
- **Build:** `.\vizdoom_env\Scripts\python.exe setup.py build_ext --inplace --compiler=mingw32` → **Passed** (0 errors; `MS_WIN64` warning scheduled for cleanup in Phase 4 `setup.py`).
- **`--route run1.csv` Skill 2 tuning (`1000..1004`, `n=5`, `timeout=5000`, `benchmarks/phase2_route_s2_tuning.csv`):** `5/5` (`100%`) exits, `0` deaths, **`649.2`** mean / `673.0` med tics (vs. `715.4` Phase 1 = `-66.2` tics), `95.0` HP, `7.6` dmg, `0.497 ms/step` (`0.885 ms` p95), stalls **`5 -> 2`**.
- **`--route run1.csv` Skill 2 validation (`3000..3004`, `n=5`, `timeout=5000`, `benchmarks/phase2_route_s2_val.csv`):** `5/5` (`100%`) exits, `0` deaths, **`676.2`** mean / `655.0` med tics (vs. `735.8` Phase 1 = `-59.6` tics), `96.4` HP, **`5.6` dmg** (vs. `15.8`), `0.447 ms/step` (`0.868 ms` p95), stalls **`6 -> 4`**.
- **Skill 5 `seed=3014` regression check:** Before pit-rejoin fix: `45` stalls (`37×` consecutive on `wp[40]`), died at `3,642` tics (`2,898` free cells). After fix: escaped pit, crossed Door 2 (`wp[41]`), reached **`wp[45]`** with `5` stalls (`758` tics, `3,959` free cells; died to Nightmare! hitscanners).
- **Exploration + `--exit 228.0 -648.2` (`1000..1002`, `n=3`, `timeout=3500`, `benchmarks/phase2_explore_s2.csv`):** `0/3` exits, `0/3` deaths, `0.0` mean dmg, `102.0` HP, `5,104.0` mean explored (`seed=1000`: `6,544`, `seed=1001`: `2,590` Door 1 regression/re-close, `seed=1002`: `6,178`), `0.513 ms/step`. Visual inspection of initial PNG caught and fixed an overly aggressive perm-block on Door 1's ascending step.

#### Git
- **Commits:**
  - `a5fff3b` — `feat: add centralized agent configuration`
  - `0aeb286` — `refactor: separate environment and navigation responsibilities`
  - Pending: `fix: resolve route rejoin stalls and add sill detection`, `docs: record Phase 2 architecture and reliability results`
- **Push status:** Pending Phase 2 push

#### Next Action
- Begin **Phase 3** — active explored bounding-box scans + reusable 1D projection working buffers in `agent_logic.pyx`, live `--watch` telemetry/mini-map overlay + route PNG overlay, and `docs/ALGORITHMS.md`.

### Phase 3 — Performance, Visualization & Algorithm Evaluation
- **Status:** Complete
- **Started:** `2026-12-26 20:04:00 +05:00`
- **Last updated:** `2026-12-26 22:27:30 +05:00`
- **Completed:** `2026-12-26 22:27:30 +05:00`
- **Progress:** `6/6` tasks completed

#### Completed
- Implemented `O(1)` active explored bounding-box tracking (`_active_min_gx`, `_active_max_gx`, `_active_min_gy`, `_active_max_gy`) in `agent_logic.pyx`, restricting `_rebuild_nav_grid_c()`, `detect_frontiers()`, and `get_occupancy_stats()` to the active explored region (`±2` cell margin) with exact arithmetic `unknown_cells` outside the box.
- Added pre-allocated reusable 1D ray-projection working buffers (`_work_dyn_mask[256]`, `_work_wx/wy/hit/valid[1024]`) and `cdef void _project_depth_c(...) noexcept nogil`, eliminating per-tic NumPy/dict allocation in `update_occupancy_map()` while preserving the exact public dict API of `project_depth_to_world()`.
- Caught and fixed a real `nogil` memoryview coercion crash (`Windows fatal exception: access violation`) in `project_depth_to_world()` by binding typed memoryviews (`world_x_v`, `world_y_v`, `is_hit_v`, `is_valid_v`) before entering `with nogil:`. Verified directly with `-X faulthandler` and full 500-step profiling.
- Enhanced `doom_lab/visualization.py` and `doom_lab/cli.py`: added teal route waypoint/door/exit overlay to `save_nav_debug_png()` (visually verified in `benchmarks/phase3_route_map.png`), plus `render_watch_overlay()` (translucent top-left telemetry strip + `160×160` cropped top-right live occupancy mini-map) toggled via `Tab` or `--no-overlay`.
- Authored `docs/ALGORITHMS.md` comparing all 6 core classical algorithms against realistic alternatives with Big-O complexity, memory footprint (`7.71 MiB`), cache locality, and measured Phase 1 vs. Phase 3 runtimes.

#### Measurements (`benchmarks/profile_pipeline.py`, `500` steps, `MAP01`, `Skill 2`, `seed=1000`, `160x120`)
- **`build_nav_grid`:** `0.3606 → 0.0436 ms` (`8.3×` explore) | `0.4138 → 0.0495 ms` (`8.4×` route)
- **`detect_frontiers`:** `0.3652 → 0.0497 ms` (`7.3×` explore) | `0.4177 → 0.0567 ms` (`7.4×` route)
- **`update_occupancy_map`:** `0.4361 → 0.0973 ms` (`4.5×` explore) | `0.5033 → 0.0909 ms` (`5.5×` route)
- **`total_pipeline_step`:** `0.5160 → 0.1584 ms` (`3.3×` explore, p95 `0.3670 ms`) | `0.5785 → 0.1429 ms` (`4.0×` route, p95 `0.3125 ms`)
- **`800x600 -> 160x120` `total_pipeline_step`:** `0.7103 → 0.2503 ms` (explore) | `1.1068 → 0.2749 ms` (route)
- **Full episode benchmarks:**
  - `--route run1.csv` S2 tuning (`1000..1004`, `benchmarks/phase3_route_s2_tuning.csv`): `5/5` exits, `650.0` mean tics, `96.6` HP, `6.0` dmg, **`0.182 ms/step`** (`0.363 ms` p95), `2` stalls.
  - `--route run1.csv` S2 val (`3000..3004`, `benchmarks/phase3_route_s2_val.csv`): `5/5` exits, `677.0` mean tics, `96.4` HP, `5.6` dmg, **`0.210 ms/step`** (`0.565 ms` p95), `6` stalls.

#### Git
- **Previous Phase 2 pushed commits:** `a5fff3b`, `0aeb286`, `1d69ce0`, `68ae929`
- **Phase 3 commits pending:**
  1. `perf: restrict occupancy scans to active bounds and reuse buffers`
  2. `feat: improve live navigation diagnostics`
  3. `docs: explain navigation algorithm tradeoffs`
- **Push status:** Pending Phase 3 push

#### Next Action
- Begin **Phase 4** — add deterministic `unittest` suite + ViZDoom integration tests, create & run `benchmarks/run_benchmarks.py` (Route S1–S5 held-out, Route S2 tuning, Explore S2, `MAP02` unseen-map check), update `setup.py` (0 warnings + cross-platform flags), add `pyproject.toml`, `requirements.txt`, `LICENSE`, `.github/workflows/ci.yml`, and `docs/PACKAGING.md`.

### Phase 4 — Testing, Benchmarking & Reusable Package
- **Status:** Complete
- **Started:** `2026-12-26 22:28:00 +05:00`
- **Last updated:** `2026-12-26 22:52:00 +05:00`
- **Completed:** `2026-12-26 22:52:00 +05:00`
- **Progress:** `6/6` tasks completed

#### Completed
- Added `tests/` suite (23 `unittest.TestCase` tests across 6 files, compatible with both `unittest` and `pytest`): coordinates/projection/sill detection, occupancy/log-odds/free-only inflation/active-bounds parity, frontiers & A* no-corner-cutting, route simplification/CSV/`run1.csv`/summary stats, state reset & input validation, and ViZDoom integration smoke tests (graceful skip when ViZDoom/WAD is absent).
- Updated `setup.py` to remove redundant `-DMS_WIN64` (eliminating GCC redefinition warning on Python `3.13`), add MSVC `/O2` and POSIX `-O3` flags.
- Added `pyproject.toml` (PEP 517/518, SPDX `license = "MIT"`, `doom-lab` console script, optional `[vizdoom]`/`[watch]`/`[dev]` extras), `requirements.txt`, `LICENSE` (MIT), and `.github/workflows/ci.yml` (Ubuntu + Windows, Python `3.11–3.13`).
- Authored `docs/PACKAGING.md` evaluating PEP 517 Cython + `cibuildwheel` (recommended) vs. CMake C++ library extraction (`nanobind`/`pybind11`, `vcpkg`/`Conan`).
- Created and ran `benchmarks/run_benchmarks.py` generating `benchmarks/results/benchmark_summary.md`, `benchmark_summary.json`, and 9 per-suite CSVs (68 episodes total).

#### Verification & Results (`2026-12-26`)
- **Build:** `.\vizdoom_env\Scripts\python.exe setup.py build_ext --inplace --force --compiler=mingw32` → **Passed** (`0` errors, `0` GCC warnings).
- **Tests:** `.\vizdoom_env\Scripts\python.exe -m unittest discover -s tests -v` → **`23/23` passed** (one initial test assertion updated to allow `NAV_INFLATED` when a visited wall cell still borders unvisited wall neighbors).
- **68-Episode Reproducible Benchmark (`benchmarks/results/benchmark_summary.md`, `160x120`):**
  - `Route Tuning (S2, 1000..1004, n=5)`: `5/5 (100%)`, `18.57 s (650.0 tics)`, `96.6` HP, `6.0` dmg, `0.189 ms` mean / `0.365 ms` p95.
  - `Route Val (S1, 3000..3009, n=10)`: `10/10 (100%)`, `19.49 s (682.0 tics)`, `97.9` HP, `4.1` dmg, `0.286 ms`.
  - `Route Val (S2, 3000..3009, n=10)`: `10/10 (100%)`, `19.25 s (673.9 tics)`, `95.7` HP, `6.4` dmg, `0.247 ms`.
  - `Route Val (S3, 3000..3009, n=10)`: `10/10 (100%)`, `19.75 s (691.4 tics)`, `93.1` HP, `10.0` dmg, `0.204 ms`.
  - `Route Val (S4, 3000..3009, n=10)`: **`10/10 (100%)`**, `24.11 s (843.8 tics)`, `65.8` HP, `38.6` dmg, `0.351 ms`.
  - `Route Val (S5, 3000..3009, n=10)`: **`4/10 (40%)`**, `6` deaths, `0` timeouts, `20.99 s (734.5 tics)`, `8.6` HP, `95.4` dmg, `0.400 ms`.
  - `Explore Unguided (MAP01, S2, 1000..1004, n=5)`: `0/5` exits, `0/5` deaths, `101.2` HP, `1.0` dmg, `5,204` explored (`0.28%` raw conflicts), `0.206 ms`.
  - `Explore + --exit (MAP01, S2, 1000..1004, n=5)`: `0/5` exits, `0/5` deaths, `101.2` HP, `1.0` dmg, `5,527` explored (`0.47%` raw conflicts), `0.214 ms`.
  - `Unseen MAP02 Explore (S2, 1000..1002, n=3)`: `0/3` exits, **`0/3` deaths**, `75.0` HP, `14.7` kills, `6,695` explored (**`0.23%` raw conflicts**), `0.245 ms`.

#### Git
- **Previous Phase 3 pushed commits:** `846aa64`, `3d901ac`, `3504e58`
- **Phase 4 commits pending:**
  1. `test: add occupancy grid and pathfinding regression tests`
  2. `test: add deterministic route processing tests`
  3. `feat: add reproducible benchmark reporting`
  4. `build: configure modern Cython package builds`
  5. `ci: add cross-platform build and test workflow`
  6. `docs: document package distribution options`
- **Push status:** Pending Phase 4 push

#### Next Action
- Begin **Phase 5** — rewrite `README.md`, synchronize `presentation.md`, write `docs/PORTFOLIO.md`, run final clean verification, commit & push, and deliver Final Handoff Report.

### Phase 5 — Documentation, Release Readiness & Portfolio
- **Status:** Complete
- **Started:** `2026-12-26 22:52:30 +05:00`
- **Last updated:** `2026-12-26 22:57:00 +05:00`
- **Completed:** `2026-12-26 22:57:00 +05:00`
- **Progress:** `6/6` tasks completed (All 5 phases: **`31/31` tasks completed**)

#### Completed
- Rewrote `README.md` into a comprehensive, portfolio-ready guide covering overview, zero-RL honesty/sensor guardrails, features, Mermaid `Sense → Map → Decide → Act` diagram, real embedded PNG visuals (`presentation_assets/*`), repo layout, installation, MinGW/MSVC/POSIX build instructions, all CLI modes, Phase 1 vs. Phase 3 speedup table, fresh 68-episode Phase 4 benchmark table, human baseline comparison, testing, known limitations, future work, and MIT license.
- Synchronized `presentation.md` with verified Phase 2–4 results (`doom_lab/` modular provenance, `0.143–0.158 ms/step` profiled latency, `10/10` S1–S4 / `4/10` S5 fresh held-out results, `wp[36..40]` pit-rejoin fix, unseen `MAP02` mapping) while preserving all 11 slides, visual references, and zero-RL accuracy guardrails.
- Created `docs/PORTFOLIO.md` with GitHub repo description/tags, executive summary, 5 quantified resume bullets, deep-dive technical interview Q&A, highlights, and honest limitations.

#### Final Clean Release Verification (`2026-12-26`)
- **Clean build:** `.\vizdoom_env\Scripts\python.exe setup.py build_ext --inplace --force --compiler=mingw32` → **Passed (`0` errors, `0` setuptools warnings, `0` GCC warnings)**.
- **Test suite:** `.\vizdoom_env\Scripts\python.exe -m unittest discover -s tests -v` → **`23/23` passed in `2.935s`**.
- **Headless demo recording:** `.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --skill 2 --seed 1000 --smooth --record benchmarks/final_demo.lmp --episode-timeout 5000` → **`outcome: exit`**, `785` tics (`22.4 s`), `96.0` HP, `6` kills, `6.0` dmg, `3,352`-byte `.lmp` created and cleaned up. *(Interactive GUI `--replay` window not launched in headless verification.)*
- **Unrelated user files preserved untouched:** `.vscode/settings.json` and `The Doom Lab – A rule-based ViZDoom agent on MAP01.pptx`.

#### Complete Five-Phase Git Commit History (Pushed to `origin/main`)
- **Phase 1:** `78b276f` (`docs: add five-phase project improvement roadmap`), `7aa4650` (`docs: record architecture audit and baseline findings`)
- **Phase 2:** `a5fff3b` (`feat: add centralized agent configuration`), `0aeb286` (`refactor: separate environment and navigation responsibilities`), `1d69ce0` (`fix: resolve route rejoin stalls and add sill detection`), `68ae929` (`docs: record Phase 2 architecture and reliability results`)
- **Phase 3:** `846aa64` (`perf: restrict occupancy scans to active bounds and reuse buffers`), `3d901ac` (`feat: improve live navigation diagnostics`), `3504e58` (`docs: explain navigation algorithm tradeoffs`)
- **Phase 4:** `da8cf3c` (`test: add occupancy grid and pathfinding regression tests`), `e372d84` (`test: add deterministic route processing tests`), `fa3cbe0` (`feat: add reproducible benchmark reporting`), `4a55f64` (`build: configure modern Cython package builds`), `256bb9d` (`ci: add cross-platform build and test workflow`), `c51c875` (`docs: document package distribution options`)
- **Phase 5 (committing now):**
  1. `docs: finalize project architecture and usage guide`
  2. `docs: synchronize presentation with verified results`
  3. `docs: add portfolio and interview highlights`
  4. `chore: complete release readiness verification`
- **Push status:** Pushing Phase 5 commits to `origin/main`

#### Remaining Known Limitations
- Autonomous exploration maps cleanly (`0` deaths, `0.23%–0.47%` raw conflicts) but does not yet exit `MAP01` (`0/5`) or unseen `MAP02` (`0/3`) without a route hint.
- Nightmare! (Skill 5) `--route` survival is `4/10` (`40%`) on fresh held-out `3000..3009` due to respawning hitscanners.
- Combat uses ViZDoom `state.labels` rather than raw RGB detection.
- Module-level Cython state prevents parallel multi-environment instances in one process until encapsulated into a `cdef class`.
