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
  - **Phase 2 — Part 2 (Real-Time Watch Mode & Cython 2D Log-Odds Occupancy Grid): Complete** — Added `--watch` real-time playback (`800x600`, `frame_skip=1`, ~35 FPS) to [main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py), implemented persistent `256 x 256` log-odds occupancy mapping with `nogil` Bresenham raycasting and 1-cell C-space obstacle inflation in [agent_logic.pyx](file:///c:/Users/yaaas/Desktop/AI%20Project/agent_logic.pyx), wired per-episode reset and per-step updates into `run_agent()`, and exported [debug_occupancy_map.png](file:///c:/Users/yaaas/Desktop/AI%20Project/debug_occupancy_map.png).
  - **Pending (Phase 2 Part 3+):** Frontier detection, A* pathfinding, and RL integration are not yet implemented.

---

## 2. Execution Modes, Buffers & GameVariables

Entry point: [main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py)

| Mode | CLI Flag | ViZDoom Mode | Default Res | Window / Pacing | Buffers Enabled |
|---|---|---|---|---|---|
| **AI Agent (fast/headless)** | *(default)* | `vzd.Mode.PLAYER` | `160x120` | Headless (`--visible` optional), unthrottled | `RGB24` screen, `depth_buffer` (`uint8`), `labels_buffer` (`uint8`) |
| **AI Watch (real-time)** | `--watch` | `vzd.Mode.PLAYER` | `800x600` (forced) | Visible + HUD, `frame_skip=1`, `time.sleep(1.0 / 35.0)` (~35 FPS) | `RGB24` screen, `depth_buffer` (`uint8`), `labels_buffer` (`uint8`) |
| **Human Play** | `--manual` | `vzd.Mode.ASYNC_SPECTATOR` | `800x600` | Visible + full HUD, `+use_mouse 1 +freelook 1` | `RGB24` screen |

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

[main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py) defines `AGENT_BUTTONS` (9 channels) used by both `agent_logic.decide_action()` and manual play, with 3 extra channels appended in `create_manual_game()`:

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
| `9` | `TURN_LEFT_RIGHT_DELTA` | Manual only | Horizontal mouse look (`use_mouse=true`) |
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
  - `DEPTH_SCALE = 7.125` Doom map units per `uint8` depth tick (perpendicular camera-Z depth).
  - `0` = invalid/near; `255` = saturated/max-range (`DEPTH_MAX_RAW = 255`, ~`1816.875` map units).
- **Horizon Slice:**
  - `HORIZON_TOP_FRAC = 0.40`, `HORIZON_BOT_FRAC = 0.55` (rows `48..66` at `160x120`) to capture walls/low obstacles while avoiding floor/ceiling/weapon sprites.
- **Dynamic Object Filtering (`labels_buffer` / `state.labels`):**
  - `labels_buffer` values `0` (walls/upper geometry) and `1` (floor/flats) represent static map geometry and do not appear in `state.labels`.
  - Dynamic actors/things (enemies, pickups, `DoomPlayer`/`Self`, projectiles) appear in `state.labels` with dynamic `label.value` IDs and are masked out via a 256-entry `uint8` lookup table.

---

## 5. Occupancy Grid Architecture & Cython Module ([agent_logic.pyx](file:///c:/Users/yaaas/Desktop/AI%20Project/agent_logic.pyx))

- **Grid Geometry & Log-Odds Parameters:**
  - `GRID_SIZE = 256` (`256 x 256` `int8` `log_odds_grid` and `uint8` `nav_grid`), `CELL_SIZE = 24.0` Doom map units (`6144 x 6144` units total).
  - Episode origin `(start_x, start_y)` is anchored at grid center `(128, 128)`.
  - Pure-C `nogil` integer Bresenham raycaster (`bresenham_ray`) decrements interior cells by `L_FREE = -1`, increments endpoint cells by `L_OCC = +3` only when `is_wall_hit == 1`, and clamps values to `[-12, +12]`.
  - `build_nav_grid()` classifies `log_odds <= -2` -> `NAV_FREE (1)`, `log_odds >= 2` -> `NAV_OCCUPIED (2)`, else `NAV_UNKNOWN (0)`, and inflates every raw occupied cell by a `1`-cell radius (`~24` Doom units, accommodating the `16`-unit player radius).
- **Exposed Python Functions:**
  - `build_dynamic_label_mask(labels) -> uint8[256]`
  - `project_depth_to_world(depth_buf, labels_buf, player_x, player_y, angle_deg, dynamic_label_mask=None, ...) -> dict`
  - `reset_occupancy_map(start_x, start_y)`
  - `update_occupancy_map(depth_buf, labels_buf, labels_meta, game_vars) -> dict`
  - `build_nav_grid() -> uint8[256, 256]`
  - `get_nav_grid() -> uint8[256, 256]`
  - `get_log_odds_grid() -> int8[256, 256]`
  - `get_occupancy_stats() -> dict` (`free_cells`, `occupied_cells`, `unknown_cells`)
  - `world_to_grid(wx, wy) -> (gx, gy)`
  - `grid_to_world(gx, gy) -> (wx, wy)`
  - `decide_action(screen_buf, depth_buf, labels_buf, game_vars, step) -> list[int]`

---

## 6. Verification & Run Commands

- **Wall-Stability Verification (Part 1, `freedoom2.wad`, `map01`, `160x120`):**
  - Rotation in place: median NN error `1.66`–`2.77` units (`12.5`–`26.4 µs`/frame).
  - Translation: median NN error `0.33`–`3.64` units (`16.0`–`34.5 µs`/frame).
- **Occupancy Grid Verification (Part 2, `freedoom2.wad`, `map01`, `160x120`):**
  - `main.py --max-steps 400`: `free: 362`, `occupied: 336`, `unknown: 64838`.
  - 450-step snapshot ([debug_occupancy_map.png](file:///c:/Users/yaaas/Desktop/AI%20Project/debug_occupancy_map.png)): `update_occupancy_map` median **`235.8 µs`** (mean `261.7 µs`), `log_odds` clamped to `[-12, 12]`, `free: 363`, `occupied: 335`, `unknown: 64838`.

```powershell
# Compile Cython extension in-place (MinGW-w64)
.\vizdoom_env\Scripts\python.exe setup.py build_ext --inplace --compiler=mingw32

# Run AI agent mode (fast headless 160x120 default)
.\vizdoom_env\Scripts\python.exe main.py --max-steps 500

# Watch AI agent play in real time (800x600 visible, ~35 FPS)
.\vizdoom_env\Scripts\python.exe main.py --watch

# Run manual human-play mode (800x600 visible)
.\vizdoom_env\Scripts\python.exe main.py --manual
```
