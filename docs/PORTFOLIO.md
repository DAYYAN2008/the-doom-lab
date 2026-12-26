# Portfolio, Resume & Interview Highlights (`docs/PORTFOLIO.md`)

## GitHub Repository Metadata

- **Short Description (About):**
  > Real-time, zero-RL classical robotics agent for ViZDoom (Freedoom2) in Python & `nogil` Cython: calibrated depth mapping, active-bounds `320×320` log-odds grid, binary-heap A*, frontier exploration, and route-assisted gameplay (`0.14 ms/step`, `3.2–3.5×` faster than human play).
- **Recommended Topics / Tags:**
  `vizdoom` · `doom` · `cython` · `astar` · `occupancy-grid` · `robotics` · `pathfinding` · `game-ai` · `python` · `classical-ai`

---

## Executive Project Summary

**THE DOOM LAB** is an explainable, deterministic game AI system built for *Freedoom: Phase 2* using **ViZDoom**, **Python**, and a compiled **`nogil` Cython** computational core. Rather than relying on black-box reinforcement learning, it executes a real-time **Sense → Map → Decide → Act** robotics pipeline at `35 Hz`: pinhole horizon projection of depth buffers, dynamic actor label masking, a `320×320` log-odds occupancy grid with free-only C-space inflation, 8-connected binary-heap A* search (no diagonal corner cutting), BFS frontier clustering, hitscanner-priority combat with barrel safety, and an optional human-trail `--route` mode with SR40 strafe-running and A* rejoin.

---

## Resume Bullet Points (Ready to Copy)

- Built a real-time classical robotics agent for **ViZDoom (`Freedoom2`)** in **Python + `nogil` Cython** (`doom_lab/` package + `agent_logic.pyx`), achieving **`100%` completion across Skills 1–4** (`10/10` held-out seeds each, `MAP01`, `--route` mode) — **`3.5×` faster than human play on Skill 2** (`19.25 s` vs `68.30 s`) and **`100%` vs `40%` on Ultra-Violence (Skill 4)**.
- Engineered an **active-bounds `320×320` log-odds occupancy mapper** with integer Bresenham raycasting, `O(1)` per-frame stamp deduplication, and reusable 1D projection buffers — cutting **`build_nav_grid` latency by `8.3–8.4×`** (`0.414 → 0.050 ms`), **`detect_frontiers` by `7.3–7.4×`**, and **total per-step CPU latency by `3.3–4.0×`** (`0.579 → 0.143 ms/step`, **`0.5%` of the `28.57 ms` tic budget**).
- Calibrated ViZDoom's `uint8` software-renderer depth model (`z = (d + 1.0) × 7.125`, `wall_sat = 63/127/255`, `max_d` eye-level band `[0.42, 0.52]`), slashing wall projection MAE from **`7.01 → 1.06` units** and achieving **`0.23%` raw visited-cell occupancy conflicts** on an **unseen map (`MAP02`)**.
- Implemented **`nogil` binary-heap 8-connected A\*** (octile heuristic, strict no-corner-cutting, `3.5×` inflated-cell penalty), **hitscanner-priority combat with explosive-barrel LOF safety**, and **RDP/self-loop route simplification** (`11,857 → 7,642` u, 4 doors + exit), eliminating a `37×` pit-rejoin stall loop on Nightmare! `seed 3014`.
- Delivered production engineering hygiene: **23 automated `unittest`/`pytest` regression & integration tests**, a **68-episode reproducible benchmark suite**, **PEP 517 `pyproject.toml`** packaging (zero-warning MinGW-w64/MSVC/POSIX build), **GitHub Actions CI** (Ubuntu + Windows, Python `3.11–3.13`), and a crisp **`35.0 FPS` live telemetry + mini-map overlay**.

---

## Technical Interview Talking Points & Q&A

### 1. *Why classical robotics instead of PPO / Deep RL?*
> *"Explainability, debuggability, and zero training cost. Every failure — getting stuck on a doorframe, detonating a barrel, or looping in a pit — shows up directly on a 2D occupancy map or state transition. We fixed real bugs mathematically (depth offset, saturation, corner cutting, pit rejoin) in minutes and hit `0.14–0.21 ms/step` CPU latency on a laptop CPU with zero GPU training."*

### 2. *What was the trickiest perception bug you solved?*
> *"Three Doom 2.5D software-renderer quirks combined at once: (1) at `160×120`, the 8-bit depth buffer saturates at `63`, not `255` — treating `63` as a wall planted phantom walls across open rooms; (2) a `-7.0` unit near-plane quantization offset fixed by `(d + 1.0) × 7.125`, cutting wall MAE from `7.01 → 1.06` u; and (3) taking `min_d` across the horizon latched onto ascending stair risers, so switching to `max_d` on `[0.42, 0.52]` cleared stairs while keeping walls solid."*

### 3. *How did you optimize latency by `3.3–4.0×`?*
> *"I profiled every stage first instead of guessing. That showed `build_nav_grid` (`0.36–0.41 ms`) and `detect_frontiers` (`0.37–0.42 ms`) dominated ~82% of frame time because they scanned all `102,400` cells of the `320×320` grid every tic. Tracking the active explored bounding box in `O(1)` inside Bresenham raycasting restricted both passes to explored cells (`±2` margin) with exact arithmetic `unknown_cells`, while reusable 1D projection buffers eliminated per-tic NumPy/dict allocations. Profiling also caught a subtle Cython `nogil` memoryview coercion crash in `project_depth_to_world()`."*

### 4. *How do you keep your benchmark claims honest?*
> *"I strictly separate exploration mode from human-guided `--route` mode, separate tuning seeds (`1000..`) from held-out validation seeds (`3000..`), count every human death/failure in completion rates, test zero-retuning mapping on unseen `MAP02` (`0.23%` conflicts, `0/3` exits), and distinguish Doom game time (`tics / 35 s`) from CPU compute latency (`ms/step`)."*

### 5. *Why not Jump Point Search, D\* Lite, or a C++ rewrite?*
> *"JPS breaks on our `3.5×` weighted inflated cells and dynamic stall blocks; D\* Lite adds priority-key complexity when A\* already runs in `~0.04–0.08 ms`; and rewriting ~3,150 lines of working Cython into C++ wouldn't speed up ViZDoom because our core already uses only `0.5%` of the `28.57 ms` tic budget. PEP 517 Cython + `cibuildwheel` gives the best ROI."*

---

## Verified Highlights & Honest Limitations

- **Verified Highlights:** `10/10` held-out exits on Skills 1–4 (`--route`), `4/10` on Nightmare! (Skill 5), `0` deaths in exploration across both `MAP01` (`0/5`) and unseen `MAP02` (`0/3`), `0.143–0.158 ms/step` profiled CPU latency, `23/23` tests passing, `0` GCC warnings.
- **Limitations:** Autonomous exploration does not yet exit `MAP01` or `MAP02` without a route hint; Nightmare! (`4/10`) needs cover-aware combat and weapon switching; actor detection reads ViZDoom `state.labels` rather than raw RGB pixels.
