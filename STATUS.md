# Project Status (`THE DOOM LAB`)

Current snapshot of the workspace, active ViZDoom configuration, player abilities, maps/difficulties, and execution flow.

---

## 1. Current Project State

- **Workspace & Toolchain**
  - Python virtual environment: `vizdoom_env/` (Python `3.11.0` 64-bit on Windows, `vizdoom` `1.3.3`, `numpy` `2.4.6`, `Cython` `3.3.2`).
  - Cython build setup: [setup.py](file:///c:/Users/yaaas/Desktop/AI%20Project/setup.py) compiles [agent_logic.pyx](file:///c:/Users/yaaas/Desktop/AI%20Project/agent_logic.pyx) in-place with 64-bit MinGW-w64 (`-DMS_WIN64 -D_AMD64_ -O2`, `NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION`, `language_level=3`).
  - Compiled extension present: `agent_logic.cp311-win_amd64.pyd` (alongside generated `agent_logic.c` and `build/`).
  - Workspace IDE config: [.vscode/settings.json](file:///c:/Users/yaaas/Desktop/AI%20Project/.vscode/settings.json) points to `vizdoom_env/Scripts/python.exe`.
- **AI / Agent Status**
  - **Active runner ([main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py)) is currently in manual human-play mode** (`Mode.ASYNC_SPECTATOR`), not AI-controlled.
  - [agent_logic.pyx](file:///c:/Users/yaaas/Desktop/AI%20Project/agent_logic.pyx) contains a compiled starter heuristic (`decide_action(screen_buf, game_vars, step)` returning an 8-action list `[fwd, back, turn_l, turn_r, strafe_l, strafe_r, attack, speed]` via simple central-window RGB scanning), but it is **not currently imported or called** by [main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py).
  - Full search / RL agents, training loops, and `game_variables` / depth / label buffers are not yet enabled in [main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py).

---

## 2. How Doom Is Running Right Now

Entry point: [main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py) (`create_manual_game()` -> `run_manual()`):

- **Execution Mode:** `vzd.Mode.ASYNC_SPECTATOR`
  - Runs the ViZDoom engine asynchronously in real time (default `35` tics/sec) while capturing human keyboard and mouse input from the game window.
- **Startup Arguments:** `game.add_game_args("+use_mouse 1 +freelook 1")`
  - Forces mouse input and vertical mouse look on at startup, backed by [_vizdoom.ini](file:///c:/Users/yaaas/Desktop/AI%20Project/_vizdoom.ini) (`use_mouse=true`, `freelook=true`, `in_mouse=2`, `mouse_capturemode=1`).
- **Display & HUD:**
  - Window visible (`set_window_visible(True)`), `800x600` (`RES_800X600`), `RGB24` screen format.
  - Full HUD enabled (`set_render_hud(True)`, `set_render_minimal_hud(False)`).
- **Episode & Loop Lifecycle:**
  - `episodes=1` by default, episode timeout `10500` tics (~5 minutes at 35 tics/sec).
  - Loops `game.advance_action()` with `time.sleep(0.01)` until `game.is_episode_finished()`, prints `game.get_total_reward()`, handles `KeyboardInterrupt`, and always closes the engine via `try ... finally: game.close()`.

---

## 3. Current Doom Abilities & Controls

[main.py](file:///c:/Users/yaaas/Desktop/AI%20Project/main.py) enables **12 ViZDoom buttons** (`set_available_buttons`) and pairs them with the bindings in [_vizdoom.ini](file:///c:/Users/yaaas/Desktop/AI%20Project/_vizdoom.ini):

| Ability (`vzd.Button`) | Purpose | Current Key / Mouse Binding ([_vizdoom.ini](file:///c:/Users/yaaas/Desktop/AI%20Project/_vizdoom.ini)) |
|---|---|---|
| `MOVE_FORWARD` | Move forward | `w`, `uparrow`, `mouse3` |
| `MOVE_BACKWARD` | Move backward | `s`, `downarrow` |
| `MOVE_LEFT` | Strafe left | `a`, `,` |
| `MOVE_RIGHT` | Strafe right | `d`, `.` |
| `TURN_LEFT` | Keyboard turn left | `leftarrow` |
| `TURN_RIGHT` | Keyboard turn right | `rightarrow` |
| `ATTACK` | Fire current weapon | `mouse1`, `ctrl` |
| `USE` | Open doors / press switches | `e`, `space` |
| `SPEED` | Run / sprint | `shift`, `mouse4` |
| `TURN_LEFT_RIGHT_DELTA` | Horizontal mouse turning | Mouse X axis (`use_mouse=true`) |
| `LOOK_UP_DOWN_DELTA` | Vertical mouse look | Mouse Y axis (`freelook=true`) |
| `JUMP` | Jump | Gamepad `pad_y=+jump` (no keyboard key bound yet in `[Doom.Bindings]`) |

*(Note: Other Doom actions not listed in `set_available_buttons`, such as crouch or direct weapon slot switching via ViZDoom `Button` API, are not exposed as ViZDoom button channels in `main.py`, though engine bindings exist in `_vizdoom.ini`.)*

---

## 4. WADs, Levels, and Difficulties

- **WAD Loading (`resolve_wad_path`):**
  - Currently runs **100% offline** using `freedoom2.wad` by default (resolved from local path or bundled inside `vizdoom_env/Lib/site-packages/vizdoom/freedoom2.wad`).
  - Also bundled in `vizdoom_env/Lib/site-packages/vizdoom/`: `freedoom1.wad` and standard ViZDoom scenario WADs under `scenarios/` (`basic.wad`, `deadly_corridor.wad`, `defend_the_center.wad`, `defend_the_line.wad`, `health_gathering.wad`, `my_way_home.wad`, `predict_position.wad`, `rocket_basic.wad`, `take_cover.wad`, etc.).
- **Loaded Map / Level:**
  - Currently defaults to `map01` (`create_manual_game(..., map_name="map01")`). Any map inside the selected WAD can be passed via `map_name`.
- **Difficulty (`doom_skill`):**
  - Validated to `1`–`5` (`if not (1 <= skill <= 5): raise ValueError(...)`).
  - Currently defaults to `skill=2` in both `create_manual_game` and `run_manual`.

---

## 5. Run Command

From `c:\Users\yaaas\Desktop\AI Project` in PowerShell:

```powershell
.\vizdoom_env\Scripts\Activate.ps1
python main.py
```
```powershell
.\vizdoom_env\Scripts\python.exe main.py
```
