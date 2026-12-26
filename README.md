# THE DOOM LAB

A fast, explainable, **zero-RL** classical robotics and algorithmic planning agent for *Freedoom: Phase 2* (`MAP01` & `MAP02`) built with **Python**, **Cython (`nogil`)**, and **ViZDoom**.

> **Honesty & Sensor Scope**
> - **No reinforcement learning (RL) and no trained neural network.** Every action comes from deterministic geometry, occupancy mapping, A* search, BFS frontier clustering, and explicit combat/door/route state machines.
> - **Inputs:** reads ViZDoom's `depth_buffer`, `labels_buffer` / `state.labels` object metadata (names, IDs, bounding boxes, world positions), and 7 `GAME_VARIABLES` (`HEALTH`, `AMMO2`, `POSITION_X`, `POSITION_Y`, `ANGLE`, `KILLCOUNT`, `DAMAGE_TAKEN`).
> - **Two distinct navigation modes:** default autonomous **exploration mode** (maps from scratch with zero prior route) and **`--route` mode** (executes a simplified path extracted from a single human completion, `run1.csv`, with live A* rejoin, combat, and door state machines).
> - **Clock separation:** Doom game time is always reported in **game seconds (`tics / 35`)** at Doom's fixed `35 Hz` clock (`28.571 ms/tic`). **Per-step latency (`ms/step`)** is CPU compute time per decision — *not* human reaction time.

---

## Problem Statement

Autonomous first-person navigation in Doom 2.5D environments requires solving multiple coupled robotics problems simultaneously at `35 Hz`: turning quantized depth images into accurate floorplans, handling ascending stairs vs. solid walls and waist-high window sills, opening doors, fighting hitscan enemies without detonating nearby explosive barrels, collecting survival pickups, and recovering when wedged on geometry.

Rather than treating gameplay as an opaque neural policy, **THE DOOM LAB** explores how far transparent, inspectable, and sub-millisecond classical robotics algorithms can go.

---

## Key Features

- **Calibrated Pinhole Depth Projection:** Converts `160×120` horizon depth slices (`[0.42, 0.52]`, per-column `max_d`) with near-plane offset calibration (`z = (d + 1.0) × 7.125`, cutting wall MAE from `7.01` to `1.06` Doom units), dynamic actor label masking, and resolution-aware saturation handling (`wall_sat = 63 / 127 / 255`).
- **Active-Bounds `320×320` Log-Odds Occupancy Grid (`nogil` C):** `16.0` u/cell (`5120×5120` Doom units), integer Bresenham raycasting with `O(1)` per-frame stamp deduplication, visited-cell traversability safeguard, and **free-only** 1-cell C-space inflation. Active explored bounding-box scanning achieves **`8.3–8.4×` faster** nav-grid rebuilds and **`3.3–4.0×` faster** total step latency (`0.143–0.158 ms/step` = **`0.50%` of a Doom tic**).
- **Autonomous Frontier Exploration Mode:** 8-connected BFS frontier clustering, binary-heap 8-connected A* (no diagonal corner cutting, `3.5×` inflated-cell cost), continuous yaw steering (`TURN_LEFT_RIGHT_DELTA`), persistent window-sill detection (`detect_window_sills`), 90-step progress watchdog, pickup memory, recessed door probing, and optional `--exit X Y`.
- **`--route` Mode (Human-Trail Execution & Recovery):** Simplifies `run1.csv` via self-loop shortcutting (`16 u`) + Ramer-Douglas-Peucker (`8 u`) into **81 waypoints, 4 doors, and 1 exit switch** (`11,856.6 → 7,642.1` units). Features cross-track A* rejoin, center-depth door verification, pit-rejoin stall blocking, and SR40 strafe-running (`±38.66°`).
- **Selective Combat & Survival:** Label-driven living-monster filtering (skips flat corpses with `height < 0.75 × width`), hitscanner priority (`ShotgunGuy`/`ChaingunGuy` > `Zombieman`), `ExplosiveBarrel` line-of-fire safety, off-FOV damage-reaction scan, and opportunistic armor/weapon/medikit/ammo detours.
- **Crisp Real-Time `--watch`, `--smooth`, `--record` & `--replay`:** Native `800×600` rendering with stride-downscaled `160×120` logic buffers, drift-free `35.0 FPS` pacing (`_FramePacer`), toggleable (`Tab` / `--no-overlay`) live telemetry strip + cropped occupancy mini-map, smooth turn capping (`12°/tic`, disables SR40), and `.lmp` recording/replay.
- **Modular Package, Tests, Benchmarks & CI:** Clean `doom_lab/` package + `main.py` facade, `pyproject.toml`, `23` automated `unittest`/`pytest` tests, reproducible multi-suite benchmark runner, and GitHub Actions CI across Windows & Ubuntu (`Python 3.11–3.13`).

---

## Architecture — 4-Stage Sense → Map → Decide → Act Pipeline

```mermaid
flowchart LR
    S["SENSE (ViZDoom 35 tics/s)<br/>RGB24 + Depth + Object Labels<br/>7 Game Variables"]
    M["MAP (agent_logic.pyx, nogil)<br/>Dynamic Label Mask<br/>Pinhole Horizon Projection<br/>Active-Bounds 320x320 Log-Odds & Nav Grid"]
    D["DECIDE (agent_logic.pyx)<br/>1. Combat Override (Hitscan Priority, Barrel Safety)<br/>2. --route (RDP + Door SM + A* Rejoin + SR40)<br/>OR Exploration (BFS Frontiers + A* + Sill Check)"]
    A["ACT (10 Channels)<br/>Move, Strafe, Attack, Use,<br/>Speed, Yaw Delta"]

    S --> M --> D --> A --> S
```

### Visual Gallery

| Live `320×320` Occupancy Map (`MAP01`, S3, Seed 3000) | Autonomous Exploration Frontiers (`MAP01`, S2) |
|---|---|
| ![MAP01 annotated occupancy map](presentation_assets/map01_annotated_debug_map.png) | ![MAP01 exploration frontiers](presentation_assets/map01_exploration_frontiers.png) |

| Combat Override (Shotgun vs. `DoomImp`) | Door `FACE → USE → WAIT` State Machine | Exit Switch Alignment (`wp[80]`) |
|---|---|---|
| ![Gameplay combat](presentation_assets/gameplay_combat.png) | ![Gameplay door](presentation_assets/gameplay_door.png) | ![Gameplay exit](presentation_assets/gameplay_exit.png) |

---

## Repository Structure

```text
the-doom-lab/
├── doom_lab/                   # Modular Python execution harness
│   ├── __init__.py             # Package version & public exports
│   ├── config.py               # AgentRuntimeConfig, constants, validators
│   ├── environment.py          # ViZDoom setup, buttons, downscaling, _FramePacer
│   ├── route.py                # CSV parsing, self-loop shortcutting, RDP
│   ├── evaluation.py           # Outcome classification, CSV logging, summaries
│   ├── visualization.py        # Pure-Python PNG map export & pygame watch HUD
│   └── cli.py                  # CLI parser & runners (agent, benchmark, manual, replay)
├── agent_logic.pyx             # Compiled Cython (nogil) perception, mapping, A*, combat & route core
├── main.py                     # Backward-compatible CLI facade re-exporting doom_lab.*
├── setup.py                    # Cross-platform Cython build script (MinGW-w64, MSVC, POSIX)
├── pyproject.toml              # PEP 517/518 package config & `doom-lab` console script
├── requirements.txt            # Runtime and build dependencies
├── tests/                      # 23 unittest/pytest tests (20 deterministic + 3 ViZDoom smoke)
├── benchmarks/                 # Pipeline profiler, reproducible runner & fresh results/
├── docs/
│   ├── ALGORITHMS.md           # Complexity, cache locality, memory & measured trade-offs
│   ├── PACKAGING.md            # Cython wheel vs. CMake C++ library evaluation
│   └── PORTFOLIO.md            # Resume bullets, GitHub metadata & interview Q&A
├── presentation.md             # 11-slide Canva presentation blueprint (synced with results)
├── presentation_assets/        # Captured gameplay & debug-map PNGs
├── run1.csv                    # Human reference run (MAP01, Skill 2, 2,644 tics)
├── human_results.csv           # Human benchmark summary (14 runs, Skills 2–4)
├── correction.md               # Five-phase upgrade roadmap & completion tracker
├── STATUS.md                   # Historical (§§1–7) + timestamped upgrade log (§8)
└── .github/workflows/ci.yml    # Ubuntu & Windows build/test CI (Python 3.11–3.13)
```

---

## Dependencies & Installation

### Requirements
- **Python `>= 3.11`** (tested locally on **Python `3.13.14`** 64-bit Windows)
- **C compiler** for compiling `agent_logic.pyx` (MSYS2 MinGW-w64 GCC on Windows, MSVC Build Tools, or GCC/Clang on Linux/macOS)
- Core runtime: `numpy>=1.26`
- Build: `Cython>=3.0`, `setuptools>=68`
- Optional gameplay & live viewer: `vizdoom>=1.2` (includes `freedoom2.wad`), `pygame-ce>=2.4`

### Setup & Cython Compilation

**Windows PowerShell (MinGW-w64):**
```powershell
python -m venv vizdoom_env
.\vizdoom_env\Scripts\python.exe -m pip install -r requirements.txt
.\vizdoom_env\Scripts\python.exe setup.py build_ext --inplace --compiler=mingw32
```

**Windows (MSVC) or Linux / macOS:**
```bash
python setup.py build_ext --inplace
```

**Editable / Package Install (optional):**
```bash
pip install -e ".[vizdoom,watch,dev]"
```
*(This installs the `doom-lab` console entry point. See [docs/PACKAGING.md](docs/PACKAGING.md) for wheel distribution and CMake C++ evaluation.)*

---

## Usage & CLI Modes

All examples below use `.\vizdoom_env\Scripts\python.exe main.py` (or `doom-lab` if installed as a package).

### 1. Watch Mode (Live `800×600` Display + Telemetry Overlay at `35 FPS`)
```powershell
# Smooth viewing (recommended for demos; Tab toggles HUD/mini-map, --no-overlay hides it)
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --skill 3 --seed 3000 --watch --smooth --save-map demo_route.png
```

### 2. Default Autonomous Exploration Mode (No Recorded Route)
```powershell
.\vizdoom_env\Scripts\python.exe main.py --max-steps 3500 --seed 1000 --save-map demo_explore.png
# Optional world exit coordinate hint:
.\vizdoom_env\Scripts\python.exe main.py --max-steps 3500 --exit 228.0 -648.2 --save-map demo_explore_exit.png
```

### 3. `--route` Mode (Simplified Human Trail + A* Rejoin + Doors + Combat)
```powershell
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --skill 4 --seed 3000 --episode-timeout 5000
```

### 4. Seeded Benchmarking & Unified CSV Logging
```powershell
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --skill 4 --benchmark 10 --seed 3000 --episode-timeout 5000 --results-csv results.csv
# Full reproducible multi-mode suite:
.\vizdoom_env\Scripts\python.exe benchmarks/run_benchmarks.py
# Per-stage CPU profiler:
.\vizdoom_env\Scripts\python.exe benchmarks/profile_pipeline.py --steps 500 --seed 1000 --route run1.csv
```

### 5. Record & Replay (`.lmp` Doom Lump Files)
```powershell
.\vizdoom_env\Scripts\python.exe main.py --route run1.csv --skill 3 --seed 3000 --smooth --record demo.lmp
.\vizdoom_env\Scripts\python.exe main.py --replay demo.lmp
```

### 6. Interactive Human Baseline (`--manual`)
```powershell
.\vizdoom_env\Scripts\python.exe main.py --manual --skill 2 --seed 3000 --log-csv my_run.csv --results-csv human_results.csv
```

---

## Algorithms & Measured Performance

For full Big-O analysis, cache locality, memory breakdown (`~7.71 MiB` static working set), and alternative algorithm evaluations, see **[docs/ALGORITHMS.md](docs/ALGORITHMS.md)**.

### Phase 1 Baseline vs. Phase 3 Active-Bounds Optimization (`500` steps, `MAP01`, `Skill 2`, `160×120`)

| Pipeline Stage | Phase 1 Explore | Phase 3 Explore | Explore Speedup | Phase 1 Route | Phase 3 Route | Route Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `build_nav_grid` | `0.3606 ms` | **`0.0436 ms`** | **`8.3×`** | `0.4138 ms` | **`0.0495 ms`** | **`8.4×`** |
| `detect_frontiers` | `0.3652 ms` | **`0.0497 ms`** | **`7.3×`** | `0.4177 ms` | **`0.0567 ms`** | **`7.4×`** |
| `update_occupancy_map` | `0.4361 ms` | **`0.0973 ms`** | **`4.5×`** | `0.5033 ms` | **`0.0909 ms`** | **`5.5×`** |
| **`total_pipeline_step`** | `0.5160 ms` | **`0.1584 ms`** | **`3.3×`** | `0.5785 ms` | **`0.1429 ms`** | **`4.0×`** |

*`0.1429 ms` equals **0.50%** of Doom's `28.571 ms` tic budget (`35 Hz`).*

---

## Verified Benchmark Results

### Fresh Phase 4 Multi-Mode Suite (`benchmarks/results/benchmark_summary.md`, `2026-12-26`, `160×120`)

| Suite | Map | Mode | Skill | Seeds (`n`) | Exits | Deaths | Timeouts | Mean Exit Time (s / tics) | Mean HP | Dmg | Explored | CPU Mean / p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Route Tuning** | `map01` | `route` | 2 | `1000..1004` (`5`) | **5/5 (100%)** | 0 | 0 | `18.57 s` (`650.0`) | `96.6` | `6.0` | `8,202` | `0.189` / `0.365` |
| **Route Val (S1)** | `map01` | `route` | 1 | `3000..3009` (`10`) | **10/10 (100%)** | 0 | 0 | `19.49 s` (`682.0`) | `97.9` | `4.1` | `8,391` | `0.286` / `0.905` |
| **Route Val (S2)** | `map01` | `route` | 2 | `3000..3009` (`10`) | **10/10 (100%)** | 0 | 0 | `19.25 s` (`673.9`) | `95.7` | `6.4` | `8,362` | `0.247` / `0.800` |
| **Route Val (S3)** | `map01` | `route` | 3 | `3000..3009` (`10`) | **10/10 (100%)** | 0 | 0 | `19.75 s` (`691.4`) | `93.1` | `10.0` | `8,416` | `0.204` / `0.492` |
| **Route Val (S4)** | `map01` | `route` | 4 | `3000..3009` (`10`) | **10/10 (100%)** | 0 | 0 | `24.11 s` (`843.8`) | `65.8` | `38.6` | `8,586` | `0.351` / `1.198` |
| **Route Val (S5)** | `map01` | `route` | 5 | `3000..3009` (`10`) | **4/10 (40%)** | 6 | 0 | `20.99 s` (`734.5`) | `8.6` | `95.4` | `7,248` | `0.400` / `1.189` |
| **Explore Unguided** | `map01` | `explore` | 2 | `1000..1004` (`5`) | `0/5 (0%)` | 0 | 5 | N/A | `101.2` | `1.0` | `5,204` | `0.206` / `0.407` |
| **Explore + `--exit`** | `map01` | `explore_exit` | 2 | `1000..1004` (`5`) | `0/5 (0%)` | 0 | 5 | N/A | `101.2` | `1.0` | `5,527` | `0.214` / `0.403` |
| **Unseen `MAP02`** | `map02` | `explore` | 2 | `1000..1002` (`3`) | `0/3 (0%)` | 0 | 3 | N/A | `75.0` | `30.7` | `6,695` | `0.245` / `0.441` |

*Raw-occupied visited conflict rate (without override): `0.23%` on unseen `MAP02`, `0.28%–0.47%` on `MAP01` exploration, `0.32%–1.15%` on `--route`.*

### Human Play Baseline (`human_results.csv`, `MAP01`, Every Attempt Counted)

| Skill (Doom Name) | Seeds (`n`) | Exits | Deaths | Mean Exit Time (s / tics) | Mean Final HP (All Runs) |
|---|---|---|---|---|---|
| **2** (Hey, Not Too Rough) | `3000–3004` (`5`) | `5/5 (100%)` | 0 | `68.30 s` (`2,390.6`) | `89.8` |
| **3** (Hurt Me Plenty) | `3000–3002, 3004` (`4`) | `4/4 (100%)` | 0 | `63.49 s` (`2,222.0`) | `49.3` |
| **4** (Ultra-Violence) | `3000–3004` (`5`) | `2/5 (40%)` | 3 | `46.10 s` (`1,613.5`, `n=2`) | `15.0` *(37.5 on exits)* |

*On matched held-out validation seeds, `--route` completes `MAP01` **`3.5×` faster on Skill 2** (`19.25 s` vs `68.30 s`), **`3.2×` faster on Skill 3** (`19.75 s` vs `63.49 s`), and **`100%` vs `40%` on Skill 4** (`10/10` vs `2/5`, with historical 20-seed results recorded in [STATUS.md](STATUS.md) §6: `20/20` S1–S3, `19/20` S4, `6/20` S5). Separate human route source `run1.csv` (Skill 2) took `75.54 s` (`2,644` tics).*

---

## Testing

```powershell
# Run all 23 unit + ViZDoom integration tests locally:
.\vizdoom_env\Scripts\python.exe -m unittest discover -s tests -v
# Or with pytest (used in GitHub Actions CI):
pytest tests -v
```

*(ViZDoom smoke tests in `tests/test_vizdoom_integration.py` skip gracefully on headless CI runners without `freedoom2.wad`.)*

---

## Known Limitations & Future Work

1. **Autonomous Exploration Exits (`0/5` on `MAP01`, `0/3` on `MAP02`):** Both survive with `0` deaths and clean mapping (`0.23%–0.47%` raw conflicts), but `MAP01`'s central-hall waist-high windows and general multi-door/switch discovery remain open challenges for zero-route completion.
2. **Nightmare! Survival (`4/10` on Phase 4 held-out `3000..3009`):** Respawning hitscanners overwhelm reactive move-and-shoot; cover-seeking behavior, weapon switching, and a residual combat-positioning policy are natural next steps.
3. **Engine-Label & Route Reliance:** Combat targets ViZDoom `state.labels` rather than raw RGB pixels, and fast exits rely on `run1.csv` (`--route`). Replacing labels with a lightweight detector or pairing this classical navigator with a residual RL combat policy (hybrid search + RL) is future research.
4. **Module-Level Cython State:** Encapsulating globals into a Cython `cdef class` would enable parallel multi-environment evaluation.

---

## License

Released under the [MIT License](LICENSE). *Freedoom: Phase 2* is bundled with ViZDoom under its own BSD license.
