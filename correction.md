# THE DOOM LAB — Five-Phase Architecture, Performance & Portfolio Correction Roadmap (`correction.md`)

> **Living Implementation Tracker**
> This document is the single source of truth for the five-phase upgrade of [DAYYAN2008/the-doom-lab](https://github.com/DAYYAN2008/the-doom-lab).
> Every task is checked off **only after implementation and verification**. Historical measurements in `STATUS.md` (Sections 1–7) are preserved untouched; fresh measurements collected during these five phases are recorded separately in `STATUS.md` Section 8 and `benchmarks/`.
>
> **Accuracy Guardrails**
> - This agent is **purely classical and deterministic** (geometry, occupancy mapping, A* search, BFS frontier clustering, explicit state machines). It uses **no reinforcement learning (RL)** and **no trained neural network**.
> - It reads ViZDoom's `depth_buffer`, `labels_buffer`/`state.labels` object metadata, and 7 `GAME_VARIABLES`.
> - Default **exploration mode** and **`--route` mode** (simplified human trail from `run1.csv`) are distinct navigation pipelines sharing the same mapping/combat core.
> - **Doom game time** (`tics / 35` s) and **CPU compute latency** (`ms/step`) are strictly separated. Tuning seeds (`1000..`) and held-out validation seeds (`3000..`) are always reported separately.

---

## Verified Discrepancy & Baseline Audit Summary (Phase 1)

| # | Area | Documentation Claim | Actual Code / Repo Evidence | Resolution Phase |
|---|---|---|---|---|
| 1 | Compiled Extension | Assumed ready to run | `agent_logic.cp313-win_amd64.pyd` on disk was dated `2026-12-05` (stub exporting only `decide_action`); `agent_logic.pyx` (2,801 lines) was dated `2026-12-26`. | **Phase 1** (recompiled in-place with MinGW-w64 GCC `15.2.0`) |
| 2 | Toolchain Version | `STATUS.md` §1 cites Python `3.11.0`, `cp311`, `numpy 2.4.6`, and `c:/Users/yaaas/Desktop/AI Project/` | Active venv `vizdoom_env/` is **Python `3.13.14`** (64-bit), `vizdoom 1.3.3`, `numpy 2.5.5`, `Cython 3.3.2`, `setuptools 84.2.1`, `pygame-ce 2.5.8` (no `pip`/`pytest`; stdlib `unittest` + `uv` available). | **Phase 1** (documented in `STATUS.md` §8) & **Phase 5** |
| 3 | Grid Dimensions | `STATUS.md` §5 & docstrings in `agent_logic.pyx` (`get_nav_grid`, `get_visited_grid`, `get_log_odds_grid`) say `256x256` | `GRID_SIZE_VAL = 320` (`320x320`, `5120x5120` Doom units @ `16.0` u/cell). | **Phase 2** (fix docstrings) & **Phase 5** |
| 4 | Depth Projection Docstring | `project_depth_to_world` docstring says *"per-column minimum valid depth in `[1, 254]`"* | Implementation computes **`max_d`** across `[0.42, 0.52]` with resolution-aware `wall_sat` (`63` at `w<=160`, `127` at `w<=320`, `255` at `w>=640`). | **Phase 2** (fix docstring) |
| 5 | Window Block Duration | `STATUS.md` §7 Open Problem #1 says temporary window blocks expire after `600` steps | `agent_logic.pyx` (`decide_action` lines ~2460–2488, ~2557–2565) already uses `_perm_block_view` and `_perm_blacklist_view` after stalls/watchdogs, though proactive vertical depth-step sill detection is still absent. | **Phase 2** (empirical probe + sill detection) |
| 6 | Compiler Warning | Clean build assumed | `setup.py` passes `-DMS_WIN64`, causing `warning: 'MS_WIN64' redefined` under Python 3.13 MinGW-w64 headers. | **Phase 4** (clean up `setup.py` flags) |
| 7 | `README.md` Scope | Describes Phase 0 "hybrid search + RL" experiments (14 lines) | Repo implements deterministic exploration, `--route`, `--watch`, `--smooth`, `--record`/`--replay`, `--benchmark`, `--results-csv`, and no RL. | **Phase 5** (full README rewrite) |
| 8 | Human CSV Audit | `presentation.md` Slide 10 matches `human_results.csv` | **Verified exact match:** 14 rows in `human_results.csv` match the 14 `human_s*.csv` files 1-to-1 (noting `human_s2_run3.csv` and `human_s2_run4.csv` were recorded at `skill=3, seed=3002` and `skill=4, seed=3003` before seed-based filenames). Skill 2: `5/5`, `68.30 s`, `89.8` HP; Skill 3: `4/4`, `63.49 s`, `49.3` HP; Skill 4: `2/5` (`40%`), `46.10 s` (exits), `15.0` HP (all). | Verified (preserved intact) |
| 9 | Unrelated Workspace Files | Clean repo assumed | `.vscode/settings.json` has local interpreter path change; `The Doom Lab – A rule-based ViZDoom agent on MAP01.pptx` is untracked in root. | **Preserved untouched** across all 5 phases |

---

## Phase 1 — Repository Audit, Baseline & Planning

### Objective
Audit the full codebase, documentation, CSV datasets, and Windows/MinGW build environment; recompile the stale Cython extension; establish reproducible fresh baseline performance and profiling measurements; and author this five-phase roadmap.

### Existing Problems
- Stale `.pyd` binary prevented inspecting/running the current `agent_logic.pyx` implementation.
- No stage-level CPU profiler existed to quantify `build_nav_grid`, `detect_frontiers`, `update_occupancy_map`, `project_depth_to_world`, `astar_path`, and `decide_action` separately.
- Documentation contained outdated Python version (`3.11`), grid size (`256x256`), docstring (`min_d`), and Phase 0 README text.

### Evidence & Relevant Source Files
- `main.py` (1,599 lines): monolithic CLI, ViZDoom setup, route simplification, PNG rendering, watch/replay loop, and benchmark runner.
- `agent_logic.pyx` (2,801 lines): monolithic Cython core with module-level mutable global arrays (`320x320`), projection, Bresenham raycasting, BFS frontiers, binary-heap A*, combat override, pickup memory, exploration planner, and `--route` state machine.
- `setup.py` (30 lines), `.gitignore` (8 lines), `README.md` (14 lines), `STATUS.md` (206 lines), `presentation.md` (342 lines).
- `run1.csv`, `human_results.csv`, 14 `human_s*.csv` files.

### Proposed Corrections
- Rebuild `agent_logic.cp313-win_amd64.pyd` cleanly with MSYS2 MinGW-w64 GCC `15.2.0`.
- Add `benchmarks/profile_pipeline.py` for isolated per-stage CPU latency and memory reporting.
- Record fresh baseline benchmark CSVs under `benchmarks/` (preserving root CSVs untouched).
- Author `correction.md` and append Phase 1 audit findings to `STATUS.md` §8.

### Implementation Tasks
- [x] Read all relevant docs, configs, source files, and CSV datasets (`README.md`, `STATUS.md`, `presentation.md`, `main.py`, `agent_logic.pyx`, `setup.py`, `.gitignore`, `run1.csv`, `human_results.csv`, `human_s*.csv`)
- [x] Audit Git state, remotes, branch, and user workspace changes (preserve `.vscode/settings.json` and `.pptx`)
- [x] Rebuild `agent_logic.pyx` in-place with MinGW-w64 and verify exported symbols (`GRID_SIZE == 320`, `(320, 320)` grids)
- [x] Run `benchmarks/profile_pipeline.py` on `MAP01` (`160x120` and `800x600`, explore & route modes)
- [x] Run fresh baseline benchmarks (Skill 2 `--route` tuning `1000..1004` & val `3000..3004`; Skill 2 exploration `1000..1002`)
- [x] Author `correction.md` (complete 5-phase roadmap) and update `STATUS.md` §8 with timestamped baseline findings
- [x] Commit Phase 1 deliverables (`docs: add five-phase project improvement roadmap`, `docs: record architecture audit and baseline findings`) and push to `origin/main`

### Dependencies
- Python `3.13.14` venv (`vizdoom_env/`), MSYS2 MinGW-w64 `gcc.exe`, `vizdoom 1.3.3` with bundled `freedoom2.wad`.

### Expected Files
- `correction.md` (new)
- `benchmarks/profile_pipeline.py` (new)
- `benchmarks/phase1_*.csv`, `benchmarks/phase1_*.json` (new baseline artifacts)
- `.gitignore` (updated to ignore temporary `benchmarks/*.png`, `benchmarks/*.lmp`, build/test caches)
- `STATUS.md` (§8 appended; §§1–7 preserved verbatim)

### Acceptance Criteria
- Fresh `.pyd` compiles and exports all 42 symbols including `GRID_SIZE = 320`.
- Baseline stage timings and benchmark CSVs are captured with real timestamps.
- `correction.md` specifies all 5 phases completely with acceptance criteria and verification commands.
- User's `.vscode/settings.json` and `.pptx` remain untouched and unstaged.

### Verification Commands
```powershell
.\vizdoom_env\Scripts\python.exe setup.py build_ext --inplace --compiler=mingw32
.\vizdoom_env\Scripts\python.exe -c "import agent_logic; assert agent_logic.GRID_SIZE == 320; assert agent_logic.get_nav_grid().shape == (320, 320); print('OK')"
.\vizdoom_env\Scripts\python.exe benchmarks/profile_pipeline.py --steps 500 --seed 1000 --json-out benchmarks/phase1_profile_explore.json
.\vizdoom_env\Scripts\python.exe benchmarks/profile_pipeline.py --steps 500 --seed 1000 --route run1.csv --json-out benchmarks/phase1_profile_route.json
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --skill 2 --benchmark 5 --seed 1000 --episode-timeout 5000 --results-csv benchmarks/phase1_baseline_route_s2_tuning.csv
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --skill 2 --benchmark 5 --seed 3000 --episode-timeout 5000 --results-csv benchmarks/phase1_baseline_route_s2_val.csv
.\vizdoom_env\Scripts\python.exe main.py --benchmark 3 --seed 1000 --episode-timeout 3500 --exit 228.0 -648.2 --results-csv benchmarks/phase1_baseline_explore_s2.csv
```

### Risks
- ViZDoom IPC message queues fail inside Windows sandbox (`MessageQueueException: Access is denied`) — resolved by running ViZDoom commands outside the sandbox as single isolated calls.
- No `pip`/`pytest` inside `vizdoom_env` — mitigated by using stdlib `unittest` locally (100% compatible with `pytest` in CI).

### Verified Phase 1 Baseline Snapshot (`2026-12-26`, `freedoom2.wad`, `MAP01`, `Skill 2`)
- **Profiler (`500` steps, `seed=1000`, `160x120` native):**
  - Explore mode: `total_pipeline_step` `0.5160 ms` mean (`0.9468 ms` p95); `update_occupancy_map` `0.4361 ms`; **`build_nav_grid` `0.3606 ms`**; **`detect_frontiers` `0.3652 ms`**; `project_depth_to_world` `0.0206 ms`; `astar_path` `0.0368 ms`; `decide_action` `0.0627 ms`.
  - Route mode: `total_pipeline_step` `0.5785 ms` mean (`1.0392 ms` p95); `update_occupancy_map` `0.5033 ms`; **`build_nav_grid` `0.4138 ms`**; **`detect_frontiers` `0.4177 ms`**; `project_depth_to_world` `0.0181 ms`; `astar_path` `0.0577 ms`; `decide_action` `0.0593 ms`.
  - Downscale overhead at `800x600 -> 160x120`: `0.2337 ms` (explore) / `0.3822 ms` (route).
  - Est. static `320x320` Cython buffers: `7.71 MiB`.
- **Benchmarks (`160x120`):**
  - `--route run1.csv` tuning (`1000..1004`, `n=5`, `timeout=5000`): `5/5` (`100%`) exits, `0` deaths, `715.4` mean / `720.0` med tics, `94.2` HP, `6.4` kills, `9.6` dmg, `0.604 ms/step` mean (`1.277 ms` p95), `5` recoverable stalls (`wp[33]`, `wp[41]×3`, `wp[55]`).
  - `--route run1.csv` validation (`3000..3004`, `n=5`, `timeout=5000`): `5/5` (`100%`) exits, `0` deaths, `735.8` mean / `714.0` med tics, `89.6` HP, `6.4` kills, `15.8` dmg, `0.492 ms/step` mean (`1.009 ms` p95), `6` recoverable stalls (`wp[34]`, `wp[38]`, `wp[41]×2`, `wp[55]`, `wp[77]`).
  - Exploration + `--exit 228.0 -648.2` (`1000..1002`, `n=3`, `timeout=3500`): `0/3` exits, `0/3` deaths, `3/3` timeouts, `102.0` HP, `4.0` kills, `3.3` dmg, `6,310.7` explored cells (`4,452.0` free), `0.617 ms/step` mean (`1.242 ms` p95).

### Progress
- Completed: 7/7 tasks
- Status: Complete
- Remaining work: None (proceeding to Phase 2).

---

## Phase 2 — Core Architecture & Navigation Reliability

### Objective
Refactor the monolithic `main.py` harness into a clean, modular `doom_lab/` Python package with centralized configuration and backward-compatible CLI facade; clean up Cython state initialization, docstrings, and unused per-tic allocations; and address documented navigation reliability issues (proactive window-sill detection, continuous exploration steering, door re-closing, and `wp[36..40]` route-rejoin stall).

### Existing Problems
- `main.py` (1,599 lines) mixes CLI parsing, ViZDoom initialization, frame downscaling, route simplification, PNG encoding, pygame display, and benchmarking in one file.
- `agent_logic.pyx` has stale docstrings (`256x256`, `min_d`), allocates an unused `320x320` copy inside `update_occupancy_map()` via `build_nav_grid()`, and lacks a single explicit `reset_episode_state()` / `get_agent_diagnostics()` API.
- Exploration mode gets `0/5` exits on `MAP01` because waist-high central-hall windows look open at eye level (`[0.42, 0.52]`), and it still uses discrete `TURN_LEFT`/`TURN_RIGHT` buttons instead of continuous yaw delta.
- `--route` mode had a documented `wp[36..40]` pit-rejoin stall on Skill 5 `seed=3014`, and re-closed doors can trigger backup recovery instead of `USE`.

### Evidence & Relevant Source Files
- `main.py`: all functions listed above.
- `agent_logic.pyx`: `project_depth_to_world`, `reset_occupancy_map`, `build_nav_grid`, `update_occupancy_map`, `_select_door_candidate`, `_route_step`, `decide_action`.
- `STATUS.md` §6 (Skill 5 `seed=3014` stuck at `wp[36..40]`) & §7 (Open Problems #1–#3).

### Proposed Corrections
1. Extract `doom_lab/` package (`config.py`, `environment.py`, `route.py`, `visualization.py`, `evaluation.py`, `cli.py`, `__init__.py`), keeping `main.py` as a clean compatibility facade re-exporting public symbols.
2. Separate `cdef void _rebuild_nav_grid_c() noexcept nogil` from Python-copying `build_nav_grid()`; add `reset_episode_state(...)` and `get_agent_diagnostics()`; fix stale docstrings and input validation.
3. Run an empirical `MAP01` depth/label probe comparing stairs vs. central-hall waist-high windows vs. open doors, then implement lower-band vertical sill detection if verified cleanly by the geometry.
4. Upgrade exploration steering & `REC_DOOR_FACE` to continuous `_clamp_turn_delta` (`TURN_LEFT_RIGHT_DELTA`), respecting `--smooth`.
5. Strengthen `_route_step` stall recovery (`_perm_block_view` on repeated stalls without ever blocking visited cells or skipping doors/exit) and proactive `USE` on re-closed doors.

### Implementation Tasks
- [x] Create `doom_lab/` package (`__init__.py`, `config.py`, `environment.py`, `route.py`, `visualization.py`, `evaluation.py`, `cli.py`) and turn `main.py` into a compatibility facade
- [x] Fix stale docstrings (`320x320`, `max_d`), separate `_rebuild_nav_grid_c`, add `reset_episode_state` & `get_agent_diagnostics`, and improve input validation in `agent_logic.pyx`
- [x] Run empirical `MAP01` depth/label probe (stairs vs. waist-high windows vs. doors) and implement verified vertical depth-step sill detection
- [x] Upgrade exploration steering to continuous `TURN_LEFT_RIGHT_DELTA` and prevent repeated unproductive frontier/door cycling
- [x] Resolve `wp[36..40]` repeated route-rejoin stalls and handle re-closed doors cleanly in `_route_step`
- [x] Verify exploration & `--route` (Skill 2 tuning/val + Skill 5 `seed=3014`), update `correction.md`/`STATUS.md`, commit & push

### Dependencies
- Phase 1 baseline completed and Cython build working.

### Expected Files
- `doom_lab/__init__.py`, `config.py`, `environment.py`, `route.py`, `visualization.py`, `evaluation.py`, `cli.py`
- `main.py` (refactored facade)
- `agent_logic.pyx` (state init, docstrings, sill detection, continuous exploration turn, route rejoin fix)
- `correction.md`, `STATUS.md`

### Acceptance Criteria
- All CLI modes (`--manual`, `--watch`, `--smooth`, `--route`, `--benchmark`, `--replay`, `--save-map`, `--results-csv`) work identically through `main.py` and `doom_lab.cli`.
- `update_occupancy_map()` no longer allocates an unused `320x320` copy per tic.
- Sill detection does **not** falsely block ascending `MAP01` starting stairs while detecting waist-high south windows (or documented honestly if engine labels require refinement).
- `--route run1.csv` Skill 2 maintains `5/5` (`100%`) exits on tuning (`1000..1004`) and validation (`3000..3004`).
- `seed=3014` Skill 5 no longer loops indefinitely at `wp[36..40]` (`0` timeouts).

### Verification Commands
```powershell
.\vizdoom_env\Scripts\python.exe setup.py build_ext --inplace --compiler=mingw32
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --skill 2 --benchmark 5 --seed 1000 --episode-timeout 5000 --results-csv benchmarks/phase2_route_s2_tuning.csv
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --skill 2 --benchmark 5 --seed 3000 --episode-timeout 5000 --results-csv benchmarks/phase2_route_s2_val.csv
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --skill 5 --seed 3014 --episodes 1 --episode-timeout 5000
.\vizdoom_env\Scripts\python.exe main.py --benchmark 5 --seed 1000 --episode-timeout 3500 --exit 228.0 -648.2 --save-map benchmarks/phase2_explore_map.png --results-csv benchmarks/phase2_explore_s2.csv
```

### Risks
- Over-aggressive sill detection could block ascending stairs or small ledges — mitigated by verifying on `MAP01` stairs directly with an empirical probe first.
- Permanent stall blocking in `--route` could block a doorway if triggered near a door — mitigated by never blocking `_visited_grid_view == 1` cells and never blocking/skipping `ROUTE_WP_DOOR`/`ROUTE_WP_EXIT` positions.

### Verified Phase 2 Results (`2026-12-26`, `freedoom2.wad`, `MAP01`)
- `--route run1.csv` Skill 2 tuning (`1000..1004`, `n=5`, `timeout=5000`): `5/5` (`100%`) exits, `0` deaths, `649.2` mean / `673.0` med tics (vs. `715.4` Phase 1), `95.0` HP, `7.6` dmg, `0.497 ms/step`, stalls `5 -> 2`.
- `--route run1.csv` Skill 2 validation (`3000..3004`, `n=5`, `timeout=5000`): `5/5` (`100%`) exits, `0` deaths, `676.2` mean / `655.0` med tics (vs. `735.8` Phase 1), `96.4` HP, `5.6` dmg (vs. `15.8`), `0.447 ms/step`, stalls `6 -> 4`.
- `--route run1.csv` Skill 5 `seed=3014`: **Before fix** — `45` stalls (`37×` consecutive on `wp[40]`), died at `3,642` tics (`2,898` free cells). **After fix** — escaped pit cleanly, crossed Door 2 (`wp[41]`), reached `wp[45]` with only `5` stalls (`758` tics, `3,959` free cells; died in Nightmare! hitscan combat — honest limit).
- Exploration + `--exit 228.0 -648.2` (`1000..1002`, `n=3`, `timeout=3500`): `0/3` exits, `0/3` deaths, `0.0` mean dmg, `102.0` HP, `5,104.0` mean explored cells (`seed=1000`: `6,544`, `seed=1001`: `2,590` where Door 1 closed/missed, `seed=1002`: `6,178`), `0.513 ms/step`. Sill detector temp-blocks confirmed waist-high sills without permanently blocking Door 1.

### Progress
- Completed: 6/6 tasks
- Status: Complete
- Remaining work: None (proceeding to Phase 3).

---

## Phase 3 — Performance, Visualization & Algorithm Evaluation

### Objective
Eliminate full-`320x320` grid scan overhead and per-tic working-buffer allocations in Cython; enrich `--watch` and `--save-map` diagnostics while preserving steady `35.0 FPS` pacing; and document rigorous algorithmic trade-offs for all 6 core algorithms.

### Existing Problems
- `build_nav_grid()`, `detect_frontiers()`, and `get_occupancy_stats()` scan all `102,400` cells even when only a small fraction is explored.
- `update_occupancy_map()` allocates a fresh 256-byte mask, four 1D NumPy arrays, and a Python dict every tic via `build_dynamic_label_mask` and `project_depth_to_world`.
- `--watch` displays only a window caption without an on-screen telemetry strip or live occupancy mini-map; `--route --save-map` does not overlay the simplified route waypoints/doors.
- No standalone algorithm complexity & alternative-tradeoff document exists.

### Evidence & Relevant Source Files
- `agent_logic.pyx`: `bresenham_ray`, `_rebuild_nav_grid_c`, `detect_frontiers`, `get_occupancy_stats`, `project_depth_to_world`, `update_occupancy_map`.
- `doom_lab/visualization.py`, `doom_lab/cli.py`.
- `benchmarks/profile_pipeline.py` (Phase 1 vs. Phase 3 measurements).

### Proposed Corrections
1. Track active explored bounding box `(_active_min_gx, _active_max_gx, _active_min_gy, _active_max_gy)` in `O(1)` during `update_occupancy_map`/`bresenham_ray`; bound `_rebuild_nav_grid_c`, `detect_frontiers`, and `get_occupancy_stats` (with exact arithmetic `unknown_cells` outside box).
2. Add pre-allocated 1D working buffers and `cdef void _project_depth_c(...) noexcept nogil` shared by `update_occupancy_map()` (zero per-tic allocations) and public `project_depth_to_world()`.
3. Add optional `route_waypoints` overlay to `save_nav_debug_png` and a toggleable (`Tab` / `--no-overlay`) live telemetry strip + cropped occupancy mini-map in `--watch`.
4. Author `docs/ALGORITHMS.md` covering A*, BFS frontier clustering, log-odds occupancy grid, Bresenham raycasting, RDP/self-loop route simplification, and contiguous array storage vs. alternatives.

### Implementation Tasks
- [x] Implement active explored bounding-box tracking and bounded scans (`_rebuild_nav_grid_c`, `detect_frontiers`, `get_occupancy_stats`)
- [x] Pre-allocate reusable 1D ray-projection working buffers and `cdef _project_depth_c` (`nogil`)
- [x] Re-profile pipeline and verify latency speedup + bit-exact `get_occupancy_stats()` parity vs. Phase 1 baseline
- [x] Add `route_waypoints` overlay to `save_nav_debug_png` and toggleable live telemetry + mini-map overlay to `--watch`
- [x] Author `docs/ALGORITHMS.md` with complexity analysis, memory footprint, cache locality, and measured runtimes
- [x] Update `correction.md`/`STATUS.md`, commit & push Phase 3 deliverables

### Dependencies
- Phase 2 completed (`doom_lab/visualization.py`, `doom_lab/cli.py`, `_rebuild_nav_grid_c` in place).

### Expected Files
- `agent_logic.pyx`
- `doom_lab/visualization.py`, `doom_lab/cli.py`
- `docs/ALGORITHMS.md` (new)
- `benchmarks/phase3_profile_*.json`
- `correction.md`, `STATUS.md`

### Acceptance Criteria
- Measurable reduction in `build_nav_grid`, `detect_frontiers`, and `update_occupancy_map` mean/p95 latency compared to Phase 1 baseline.
- `get_occupancy_stats()` returns identical counts to a full-grid scan.
- `--watch` overlay renders cleanly, toggles via `Tab` / `--no-overlay`, and keeps steady `35.0 FPS` pacing.
- `docs/ALGORITHMS.md` covers all 6 components with real measured data and no irrelevant sorting filler.

### Verification Commands
```powershell
.\vizdoom_env\Scripts\python.exe setup.py build_ext --inplace --compiler=mingw32
.\vizdoom_env\Scripts\python.exe benchmarks/profile_pipeline.py --steps 500 --seed 1000 --json-out benchmarks/phase3_profile_explore.json
.\vizdoom_env\Scripts\python.exe benchmarks/profile_pipeline.py --steps 500 --seed 1000 --route run1.csv --json-out benchmarks/phase3_profile_route.json
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --skill 2 --benchmark 5 --seed 1000 --episode-timeout 5000 --results-csv benchmarks/phase3_route_s2_tuning.csv
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --skill 2 --benchmark 5 --seed 3000 --episode-timeout 5000 --results-csv benchmarks/phase3_route_s2_val.csv
```

### Risks
- Off-by-one margin in active bounding box could miss 1-cell inflation or frontier neighbors — mitigated by using `±2` cell margin and verifying parity in Phase 4 unit tests.

### Verified Phase 3 Results (`2026-12-26`, `freedoom2.wad`, `MAP01`, `160x120`, `500` steps)
- `build_nav_grid`: `0.3606 ms → 0.0436 ms` (**`8.3×`**, explore) / `0.4138 ms → 0.0495 ms` (**`8.4×`**, route).
- `detect_frontiers`: `0.3652 ms → 0.0497 ms` (**`7.3×`**, explore) / `0.4177 ms → 0.0567 ms` (**`7.4×`**, route).
- `update_occupancy_map`: `0.4361 ms → 0.0973 ms` (**`4.5×`**, explore) / `0.5033 ms → 0.0909 ms` (**`5.5×`**, route).
- `total_pipeline_step`: `0.5160 ms → 0.1584 ms` (**`3.3×`**, explore) / `0.5785 ms → 0.1429 ms` (**`4.0×`**, route; `0.50%` of `28.571 ms` tic budget).
- `--route run1.csv` Skill 2 tuning (`1000..1004`): `5/5` (`100%`) exits, `650.0` mean tics, `96.6` HP, `6.0` dmg, **`0.182 ms/step`** mean (`0.363 ms` p95) vs `0.604 ms` Phase 1 (**`3.3×`**).
- `--route run1.csv` Skill 2 validation (`3000..3004`): `5/5` (`100%`) exits, `677.0` mean tics, `96.4` HP, `5.6` dmg, **`0.210 ms/step`** mean (`0.565 ms` p95) vs `0.492 ms` Phase 1 (**`2.3×`**).
- Caught & fixed `nogil` memoryview coercion access violation in `project_depth_to_world()` by binding typed memoryviews before entering `with nogil:`.

### Progress
- Completed: 6/6 tasks
- Status: Complete
- Remaining work: None (proceeding to Phase 4).

---

## Phase 4 — Testing, Benchmarking & Reusable Package

### Objective
Build automated deterministic unit tests and ViZDoom integration smoke tests; run a reproducible multi-mode, multi-skill, and unseen-map benchmark suite separating tuning vs. held-out validation seeds; configure modern PEP 517/518 Cython packaging (`pyproject.toml`, cross-platform `setup.py`, `requirements.txt`, `LICENSE`); add GitHub Actions CI; and document library distribution options (Cython wheels vs. CMake C++).

### Existing Problems
- Zero automated tests exist in the repository.
- No `pyproject.toml`, `requirements.txt`, `LICENSE`, or CI workflow exists.
- `setup.py` triggers `-DMS_WIN64` redefinition warning on Python 3.13 MinGW-w64 and lacks MSVC/POSIX optimization flags.
- No reproducible benchmark runner generates unified Markdown/CSV summary reports across exploration, `--route`, Skills 1–5, and `MAP02`.

### Evidence & Relevant Source Files
- `setup.py`, `agent_logic.pyx`, `doom_lab/*`, `run1.csv`.

### Proposed Corrections
1. Add `unittest.TestCase` suite under `tests/` (compatible with both `python -m unittest discover` and `pytest` in CI) covering coordinates, depth projection, sill detection, occupancy/log-odds/inflation, active-bounds parity, frontiers, A*, route simplification, CSV logging, episode reset, input validation, and ViZDoom smoke integration.
2. Add `benchmarks/run_benchmarks.py` saving metadata-tagged CSV + Markdown reports under `benchmarks/results/` (tuning vs. held-out validation vs. exploration vs. `MAP02`).
3. Update `setup.py` (clean Windows MinGW/MSVC & POSIX flags), add `pyproject.toml`, `requirements.txt`, `LICENSE` (MIT), and `.github/workflows/ci.yml`.
4. Write `docs/PACKAGING.md` evaluating Python+Cython wheels (`cibuildwheel`, sdist, GitHub Releases) vs. CMake C++ library extraction (`pybind11`/`nanobind`, `vcpkg`/`Conan`).

### Implementation Tasks
- [x] Add deterministic unit tests (`test_coordinates_and_projection.py`, `test_occupancy_and_inflation.py`, `test_frontiers_and_astar.py`, `test_route_and_csv.py`, `test_reset_and_validation.py`)
- [x] Add ViZDoom integration smoke tests (`test_vizdoom_integration.py`) with graceful skip when ViZDoom/WAD is absent
- [x] Add `benchmarks/run_benchmarks.py` and run fresh verified suite (Route S1–S5 held-out `3000..3009`, Route S2 tuning `1000..1004`, Explore S2 `1000..1004` unguided & `--exit`, `MAP02` S2 `1000..1002`)
- [x] Update `setup.py` and add `pyproject.toml`, `requirements.txt`, `LICENSE` (MIT)
- [x] Add `.github/workflows/ci.yml` (Ubuntu & Windows across Python 3.11–3.13)
- [x] Author `docs/PACKAGING.md`, update `correction.md`/`STATUS.md`, commit & push Phase 4 deliverables

### Dependencies
- Phases 2–3 complete.

### Expected Files
- `tests/test_*.py` (6 test files)
- `benchmarks/run_benchmarks.py`, `benchmarks/results/*`
- `setup.py`, `pyproject.toml`, `requirements.txt`, `LICENSE`
- `.github/workflows/ci.yml`
- `docs/PACKAGING.md`
- `correction.md`, `STATUS.md`

### Acceptance Criteria
- All deterministic unit tests and ViZDoom integration tests pass with `0` failures.
- Benchmark reports clearly separate historical `STATUS.md` results, tuning seeds, held-out validation seeds, exploration, `--route`, and `MAP02` unseen-map results.
- `setup.py` builds cleanly without `MS_WIN64` redefinition warning.
- CI workflow YAML is valid and documents unsupported ViZDoom CI limitations honestly.

### Verification Commands
```powershell
.\vizdoom_env\Scripts\python.exe setup.py build_ext --inplace --compiler=mingw32
.\vizdoom_env\Scripts\python.exe -m unittest discover -s tests -v
.\vizdoom_env\Scripts\python.exe benchmarks/run_benchmarks.py
```

### Risks
- ViZDoom itself is optional on headless CI runners without `freedoom2.wad` — CI runs deterministic unit tests unconditionally and documents ViZDoom integration as local/optional.

### Verified Phase 4 Results (`2026-12-26`, `freedoom2.wad`, `160x120`)
- **Automated Tests:** `23/23` passed (`20` deterministic unit tests + `3` ViZDoom integration smoke tests).
- **Clean Compiler Build:** `setup.py build_ext --inplace --force --compiler=mingw32` → **0 errors, 0 GCC warnings** (removed redundant `-DMS_WIN64`); `pyproject.toml` updated to SPDX `license = "MIT"`.
- **Fresh 68-Episode Benchmark Suite (`benchmarks/results/benchmark_summary.md`):**
  - `Route Tuning (S2, 1000..1004, n=5)`: `5/5 (100%)`, `18.57 s (650.0 tics)`, `96.6 HP`, `6.0 dmg`, `0.189 ms` mean / `0.365 ms` p95.
  - `Route Val (S1, 3000..3009, n=10)`: `10/10 (100%)`, `19.49 s (682.0 tics)`, `97.9 HP`, `4.1 dmg`, `0.286 ms`.
  - `Route Val (S2, 3000..3009, n=10)`: `10/10 (100%)`, `19.25 s (673.9 tics)`, `95.7 HP`, `6.4 dmg`, `0.247 ms`.
  - `Route Val (S3, 3000..3009, n=10)`: `10/10 (100%)`, `19.75 s (691.4 tics)`, `93.1 HP`, `10.0 dmg`, `0.204 ms`.
  - `Route Val (S4, 3000..3009, n=10)`: **`10/10 (100%)`**, `24.11 s (843.8 tics)`, `65.8 HP`, `38.6 dmg`, `0.351 ms`.
  - `Route Val (S5, 3000..3009, n=10)`: **`4/10 (40%)`**, `6` deaths, `0` timeouts, `20.99 s (734.5 tics)`, `8.6 HP`, `95.4 dmg`, `0.400 ms`.
  - `Explore Unguided (MAP01, S2, 1000..1004, n=5)`: `0/5` exits, `0/5` deaths, `101.2 HP`, `1.0 dmg`, `5,204` explored (`0.28%` raw conflicts), `0.206 ms`.
  - `Explore + --exit (MAP01, S2, 1000..1004, n=5)`: `0/5` exits, `0/5` deaths, `101.2 HP`, `1.0 dmg`, `5,527` explored (`0.47%` raw conflicts), `0.214 ms`.
  - `Unseen MAP02 Explore (S2, 1000..1002, n=3)`: `0/3` exits, **`0/3` deaths**, `75.0 HP`, `14.7` kills, `6,695` explored (**`0.23%` raw conflicts**), `0.245 ms`.

### Progress
- Completed: 6/6 tasks
- Status: Complete
- Remaining work: None (proceeding to Phase 5).

---

## Phase 5 — Documentation, Release Readiness & Portfolio

### Objective
Finalize `README.md`, synchronize `presentation.md` with fresh verified findings, author `docs/PORTFOLIO.md` (resume bullets, GitHub metadata, technical interview Q&A), run final clean release verification, finalize `correction.md` and `STATUS.md`, and push all authorized commits to GitHub.

### Existing Problems
- `README.md` is a 14-line Phase 0 stub referencing future RL.
- `presentation.md` needs latency/architecture/exploration claims verified against Phases 2–4 results.
- No concise portfolio/interview summary document exists.

### Evidence & Relevant Source Files
- `README.md`, `presentation.md`, `presentation_assets/*`, `docs/*`, `benchmarks/results/*`, `correction.md`, `STATUS.md`.

### Proposed Corrections
1. Rewrite `README.md` with complete architecture, diagrams, embedded real screenshots, installation, CLI reference, verified results, complexity summary, limitations, packaging, and license.
2. Synchronize `presentation.md` claims with verified Phase 4 outputs while preserving all 11 slides, visual references, and zero-RL accuracy guardrails.
3. Author `docs/PORTFOLIO.md` with GitHub repo description/tags, executive summary, 5 quantified resume bullets, deep-dive interview explanations, verified highlights, limitations, and future research directions.
4. Perform clean rebuild, full test run, representative CLI smoke checks (`--route`, exploration, `--record`/`--replay`), final `correction.md`/`STATUS.md` sign-off, commit, and push.

### Implementation Tasks
- [x] Rewrite `README.md` with architecture diagram, screenshots, setup, CLI modes, verified results, limitations, and license
- [x] Synchronize `presentation.md` with verified Phase 2–4 architecture, latency, exploration, and benchmark results
- [x] Author `docs/PORTFOLIO.md` (GitHub About, summary, 5 resume bullets, technical interview Q&A)
- [x] Run final clean rebuild, full test suite, and CLI smoke verification (`--route`, `--smooth --record`)
- [x] Finalize `correction.md` & `STATUS.md` (commit hashes, timestamps, push status) and verify `git status` preserves user files
- [x] Commit & push final release readiness commit to `origin/main` and deliver final handoff report

### Dependencies
- Phases 1–4 verified and committed.

### Expected Files
- `README.md` (rewritten)
- `presentation.md` (synchronized)
- `docs/PORTFOLIO.md` (new)
- `correction.md`, `STATUS.md` (finalized)

### Acceptance Criteria
- Clean build and all tests pass with `0` errors.
- Every numeric claim across `README.md`, `presentation.md`, `docs/PORTFOLIO.md`, `correction.md`, and `STATUS.md` traces directly to verified CSVs/reports.
- Git history uses clean Conventional Commits; user's `.vscode/settings.json` and `.pptx` remain untouched; commits are pushed to `origin/main`.

### Verification Commands
```powershell
.\vizdoom_env\Scripts\python.exe setup.py build_ext --inplace --compiler=mingw32
.\vizdoom_env\Scripts\python.exe -m unittest discover -s tests -v
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --skill 2 --seed 1000 --episodes 1 --episode-timeout 5000 --record benchmarks/final_demo.lmp
.\vizdoom_env\Scripts\python.exe main.py --replay benchmarks/final_demo.lmp --episode-timeout 1
git status
git log -n 20 --oneline
```

### Risks
- `--replay` opens a pygame window; in non-interactive shells, verify recording size and headless playback logic or document GUI replay check honestly.

### Final Release Verification (`2026-12-26`)
- Clean Cython rebuild (`setup.py build_ext --inplace --force --compiler=mingw32`): **`0` errors, `0` warnings**.
- Full test suite (`python -m unittest discover -s tests -v`): **`23/23` passed** in `2.935s`.
- Headless `--route run1.csv --skill 2 --seed 1000 --smooth --record benchmarks/final_demo.lmp`: **`outcome: exit`**, `785` tics, `96.0` HP, `6` kills, `6.0` dmg, `3,352` bytes verified & cleaned up.
- Note: Interactive GUI `--replay` window was not opened in headless verification; `.lmp` file generation was verified.

### Progress
- Completed: 6/6 tasks (All 5 phases: **31/31 tasks complete**)
- Status: Complete
- Remaining work: None (honest future research directions documented in `README.md` and `docs/PORTFOLIO.md`).
