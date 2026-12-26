# Algorithm Evaluation & Complexity Trade-offs (`docs/ALGORITHMS.md`)

This document explains why **THE DOOM LAB** selects its six core classical robotics and planning algorithms, compares each against realistic engineering alternatives, and grounds the discussion in **measured CPU execution latency** on `freedoom2.wad` (`MAP01`, Python `3.13.14`, Cython `3.3.2`, MSYS2 MinGW-w64 GCC `15.2.0`).

> **Scope & Timing Distinction**
> - The agent uses **zero reinforcement learning and zero trained neural networks**.
> - All runtimes below are **CPU compute time per decision (`ms/step`)** measured by `benchmarks/profile_pipeline.py` (`500` steps, `seed=1000`, `Skill 2`, `160x120` logic).
> - **Doom game time** is measured separately in **game seconds (`tics / 35`)** at Doom's fixed `35 Hz` clock (`28.571 ms` per tic).

---

## Measured Pipeline Speedup (Phase 1 Baseline vs. Phase 3 Optimized)

| Stage (`160x120` native, `500` steps) | Phase 1 Explore | Phase 3 Explore | Explore Speedup | Phase 1 Route | Phase 3 Route | Route Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `downscale_buffers_for_logic` (no-op copy) | `0.0133 ms` | `0.0133 ms` | `1.0×` | `0.0124 ms` | `0.0100 ms` | `1.2×` |
| `project_depth_to_world` (isolated call) | `0.0206 ms` | `0.0194 ms` | `1.1×` | `0.0181 ms` | `0.0185 ms` | `1.0×` |
| **`update_occupancy_map`** (mask + proj + rays + nav rebuild) | `0.4361 ms` | **`0.0973 ms`** | **`4.5×`** (`-77.7%`) | `0.5033 ms` | **`0.0909 ms`** | **`5.5×`** (`-81.9%`) |
| **`build_nav_grid`** (isolated Pass 1 + Pass 2 + copy) | `0.3606 ms` | **`0.0436 ms`** | **`8.3×`** (`-87.9%`) | `0.4138 ms` | **`0.0495 ms`** | **`8.4×`** (`-88.0%`) |
| **`detect_frontiers`** (mask + 8-conn BFS + centroids) | `0.3652 ms` | **`0.0497 ms`** | **`7.3×`** (`-86.4%`) | `0.4177 ms` | **`0.0567 ms`** | **`7.4×`** (`-86.4%`) |
| `astar_path` (single query to frontier centroid)* | `0.0368 ms` | `0.1723 ms` | *(larger explored box)* | `0.0577 ms` | `0.0809 ms` | *(larger explored box)* |
| `decide_action` | `0.0627 ms` | `0.0454 ms` | `1.4×` | `0.0593 ms` | `0.0402 ms` | `1.5×` |
| **`total_pipeline_step`** (mean) | `0.5160 ms` | **`0.1584 ms`** | **`3.3×`** (`-69.3%`) | `0.5785 ms` | **`0.1429 ms`** | **`4.0×`** (`-75.3%`) |
| **`total_pipeline_step`** (p95) | `0.9468 ms` | **`0.3670 ms`** | **`2.6×`** | `1.0392 ms` | **`0.3125 ms`** | **`3.3×`** |

*\*Note: In Phase 3, explore mode covered `2,893` free cells vs. `1,046` in Phase 1 at step 500 (due to Phase 2 continuous yaw steering + sill detection), so isolated `astar_path` queries spanned longer paths. Even including that larger map, `total_pipeline_step` is **3.3–4.0× faster** (`0.50%–0.55%` of the `28.571 ms` tic budget).*

At `800x600 -> 160x120` downscaled (`--watch` mode):
- `total_pipeline_step`: `0.7103 ms → 0.2503 ms` (`2.8×`) in explore mode; `1.1068 ms → 0.2749 ms` (`4.0×`) in route mode.
- `downscale_buffers_for_logic`: `0.1691–0.1819 ms` mean (center-stride NumPy slicing).

---

## 1. Pathfinding — 8-Connected Binary-Heap A*

- **Implemented Approach:** Pure-C `nogil` 8-connected A* (`_astar_search_c` in `agent_logic.pyx`) with an admissible octile heuristic, binary min-heap (`_heap_f`, `_heap_node`, capacity `204,800`), `O(1)` generation-stamp reset (`_astar_stamp`), strict **no-corner-cutting** on diagonal transitions, and **`3.5×` traversal penalty** on `NAV_INFLATED` wall-adjacent cells.
- **Complexity:**
  - Time: $O((V + E) \log V)$ worst-case, where $V \le N^2$ ($N = 320$), typically expanding a small fraction of explored free cells (`~0.04–0.17 ms/query`).
  - Space: $O(V)$ pre-allocated static arrays (`~4.9 MiB` across `g`, `parent`, `seen`, `closed`, `path`, and heap).
- **Cache Locality:** High — flat 1D row-major arrays indexed by `y * 320 + x`; no pointer chasing or dynamic heap nodes per search.
- **Alternatives Evaluated:**
  | Alternative | Why Chosen / Not Chosen |
  |---|---|
  | **Dijkstra (`h = 0`)** | Expands uniformly in all directions across explored rooms; unnecessary overhead when a tight admissible octile heuristic exists. |
  | **Dial / Bucketed Queue** | Avoids $\log V$ heap pushes only for small integer edge weights. Our edges combine `1.0`, `√2 ≈ 1.414`, and `3.5×` inflated costs, making float buckets awkward and less clean than a flat binary heap. |
  | **Jump Point Search (JPS)** | Assumes **uniform-cost** open grids. JPS breaks optimality and correctness around our `3.5×` C-space inflated cells, dynamic door openings, and temporary/permanent stall blocks. |
  | **D* Lite** | Excels when edge costs change slightly far from the agent on massive maps. On a `320×320` grid where A* already finishes in `0.03–0.08 ms`, D* Lite's priority-key maintenance (`k1, k2`), rhs-values, and dynamic-obstacle edge cases add substantial complexity for minimal real-world gain. |
- **Suitability:** Optimal for Doom 2.5D indoor maps with doorways, pillars, and wall-clearance inflation.

---

## 2. Frontier Grouping — Active-Box 8-Connected BFS Clustering

- **Implemented Approach:** Mark traversable cells (`NAV_FREE` or `NAV_INFLATED`) bordering `NAV_UNKNOWN` inside the active explored bounding box (`±2` cells), group adjacent frontier cells via 8-connected BFS (`_bfs_queue`), and snap each cluster's centroid to the closest traversable member cell (preferring `NAV_FREE` over `NAV_INFLATED`).
- **Complexity:**
  - Time: $O(A)$ where $A = (x_{\max} - x_{\min} + 5)(y_{\max} - y_{\min} + 5) \ll N^2$ (typically `5–15%` of the `102,400`-cell grid on `MAP01`). Measured: **`0.365 ms → 0.050 ms` (`7.3×` speedup)**.
  - Space: $O(N^2)$ pre-allocated (`_frontier_mask`, `_cluster_vis`, `_bfs_queue` = `~600 KiB`).
- **Alternatives Evaluated:**
  | Alternative | Why Chosen / Not Chosen |
  |---|---|
  | **Two-Pass Union-Find (DSU)** | Same asymptotic $O(A \cdot \alpha(A))$ time and good for static binary images, but BFS immediately collects each cluster's contiguous member list in `_bfs_queue` for centroid snapping without a second label-remapping pass. |
  | **Unclustered Nearest Frontier** | Picks single noisy 1-cell slivers behind pillars or window seams, causing oscillatory backtracking. Clustering + `min_cluster_size = 2` and scoring `path_cost / (1 + 0.5 · √size)` balances distance against information gain. |
- **Suitability:** Clean, fast, and directly produces passable A* goal coordinates.

---

## 3. Mapping — Clamped `int8` Log-Odds Occupancy Grid

- **Implemented Approach:** `320×320` `int8` grid (`16.0` Doom units/cell = `5120×5120` units), `L_FREE = -1`, `L_OCC = +3`, clamped to `[-12, +12]`, classified as Free (`≤ -2`), Raw Wall (`≥ +2`), else Unknown, with `uint32` per-frame stamp deduplication (`_free_stamp`, `_occ_stamp`), visited-cell traversability safeguard, and **free-only** 1-cell C-space inflation.
- **Complexity:**
  - Update: $O(R \cdot L)$ raycasting ($R = 160$ columns, $L \le 30$ cells) + $O(A)$ bounded nav-grid rebuild. Measured total (`update_occupancy_map`): **`0.436–0.503 ms → 0.091–0.097 ms` (`4.5–5.5×` speedup)**.
  - Space: `102.4 KiB` for log-odds, `102.4 KiB` for nav grid, `102.4 KiB` for visited mask, `819.2 KiB` for stamps.
- **Alternatives Evaluated:**
  | Alternative | Why Chosen / Not Chosen |
  |---|---|
  | **Binary Hit/Miss Grid** | One stray pixel, dynamic actor leak, or stair riser permanently flips a cell to Wall. Log-odds integrates repeated evidence (`+3` wall, `-1` free) and allows closed doors to clear quickly once opened. |
  | **`float64` Bayesian Probability Grid** | Requires `8×` the memory (`800 KiB` per layer, hurting L1/L2 cache hit rate) and floating-point `log`/`exp` multiplies every update, while integer `[-12, +12]` saturating arithmetic is branch-predicted, exact, and sufficient for Doom's crisp software-rendered depth buffer. |
- **Suitability:** Ideal probabilistic robustness at minimal memory and CPU cost.

---

## 4. Ray Traversal — `nogil` Integer Bresenham Raycasting

- **Implemented Approach:** Pure-C `nogil` integer Bresenham line stepping (`bresenham_ray`) from player cell `(x0, y0)` to each valid horizon ray endpoint `(x1, y1)`, updating `_active_min/max` bounds in `O(1)` and skipping duplicate cell updates within the same tic via `_free_stamp` / `_occ_stamp`.
- **Complexity:** Time $O(R \cdot L)$ with integer-only additions/shifts; Space $O(1)$ stack registers.
- **Alternatives Evaluated:**
  | Alternative | Why Chosen / Not Chosen |
  |---|---|
  | **Amanatides-Woo 2D DDA** | Visits *every* grid cell mathematically intersected by the continuous ray (no diagonal skipping), at the cost of floating-point `tMax`/`tDelta` divisions. Because Doom walls are axis-aligned/thick polygons and we cast `160` adjacent columns across a `90°` FOV with `16`-unit cells, Bresenham's integer inner loop misses no wall boundaries while staying faster and simpler. |
  | **Fixed-Step Float Raymarching** | Wastes iterations resampling the same cell and risks stepping across thin 1-cell doorways or pillars. |
- **Suitability:** Fast, deterministic, zero floating-point drift in the inner traversal loop.

---

## 5. Route Simplification — Self-Loop Shortcutting + RDP

- **Implemented Approach:** In `--route` mode (`doom_lab/route.py`), recorded human trajectories (`run1.csv`) are segmented at merged `USE` anchors (4 doors + 1 exit switch), pruned of backtracking loops via `_shortcut_self_loops(tol=16.0 u)`, and simplified with Ramer-Douglas-Peucker (`_rdp_simplify(eps=8.0 u)`). On `run1.csv`, this compresses `2,224` rows (`11,856.6` units) into **`81` waypoints (`7,642.1` units)** while preserving every required door/exit position and facing angle.
- **Complexity:**
  - Self-loop shortcutting: $O(n^2)$ worst-case on raw segment length (runs **once** at startup in `< 5 ms`).
  - RDP: $O(n \log n)$ average / $O(n^2)$ worst-case.
  - Space: $O(n)$.
- **Alternatives Evaluated:**
  | Alternative | Why Chosen / Not Chosen |
  |---|---|
  | **Visvalingam-Whyatt (area pruning)** | Produces visually smooth curves, but can shave corners slightly further than a strict perpendicular tolerance `eps = 8 u` — risking clipping Doom's `16`-unit player radius against narrow doorframes or pillars. |
  | **Uniform Temporal Subsampling (e.g., every 10th tic)** | Drops sharp corner turns while leaving redundant waypoints during pauses/combat, and loses exact `USE` trigger angles. |
- **Suitability:** Guarantees bounded spatial deviation (`≤ 8 u`) while strictly keeping every door and exit `USE` anchor.

---

## 6. Grid Storage — Contiguous `320×320` Cython/NumPy Arrays + Active Bounds

- **Implemented Approach:** Flat contiguous row-major `320×320` arrays (`102,400` cells, covering `5120×5120` Doom units) with estimated total static working set **`7.71 MiB`** (including A* heaps, BFS queue, stamps, and block masks), combined with `O(1)`-maintained active explored bounding box `(_active_min/max_gx/gy)` so per-tic scans touch only explored cells.
- **Complexity:**
  - Random access: $O(1)$ single offset multiply-add (`y * 320 + x`).
  - Space: $O(N^2)$ fixed (`7.71 MiB`, well within modern L3 CPU caches and negligible vs. ViZDoom's own RSS).
- **Alternatives Evaluated:**
  | Alternative | Why Chosen / Not Chosen |
  |---|---|
  | **Sparse Hash Grid (`dict` / `unordered_map`)** | Saves RAM on unbounded city-scale worlds, but every cell lookup in Bresenham, inflation, and A* incurs hashing, collision probing, and poor cache locality — far slower for a single Doom level. |
  | **Quadtree / Tiled Chunks** | Great for multi-kilometer outdoor maps with mixed resolutions; adds tree-descent overhead and boundary-neighbor complexity on a uniform `16`-unit indoor floorplan where a `7.71 MiB` flat array fits comfortably in L3 cache. |
- **Suitability:** Maximum cache locality and predictability for Doom-sized maps (`MAP01` fits inside roughly `140×110` active cells).

---

## Memory Footprint Breakdown (`320×320` Static Buffers)

| Buffer Group | Element Type | Bytes | Purpose |
|---|---|---:|---|
| Core Grids (`log_odds`, `nav`, `visited`, `sill_hits`, `perm_block`, `perm_blacklist`) | `int8` / `uint8` (×6) | `614,400` | Occupancy, 4-state nav, visited safeguard, sill & block masks |
| Stamp & Timer Grids (`free_stamp`, `occ_stamp`, `blacklist_until`, `door_tried_until`, `temp_block_until`) | `uint32` / `int32` (×5) | `2,048,000` | `O(1)` per-frame ray dedup and expiry timers |
| Frontier Buffers (`frontier_mask`, `cluster_vis`, `bfs_queue`) | `uint8`×2 + `int32` | `614,400` | Active-box BFS clustering |
| A* Arrays (`g`, `parent`, `seen`, `closed`, `path`, `heap_f`, `heap_node`) | `float64`/`int32`/`uint32` | `4,915,200` | Zero-allocation `nogil` binary-heap A* |
| **Total Estimated Static Grid Working Set** | | **`~7.71 MiB`** | Fixed allocation across entire session (no GC churn) |

*(Note: 1D reusable projection scratch buffers add only `~18 KiB` for `PROJ_BUF_CAP = 1024`.)*
