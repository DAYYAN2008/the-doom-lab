# THE DOOM LAB — Presentation Blueprint (`presentation.md`)

> **How to use this document (Canva Builder Instructions)**
> This file is a complete, self-contained specification for building an 11-slide presentation in Canva. Every slide below has:
> 1. **Slide Title** (the takeaway)
> 2. **On-Slide Bullets** (at most 4 short, scannable bullets — keep text large and minimal)
> 3. **Visual Specification** (Mermaid diagram, chart data table, or image file from `presentation_assets/`)
> 4. **Speaker Notes** (plain-English narration + code provenance for the presenter — **do not put code file/function names on the slide itself**)

---

## Global Visual Style Guide (Canva Theme)

- **Canvas:** 16:9 widescreen (`1920 × 1080`).
- **Color Palette:**
  - Primary Background: Deep Charcoal `#101218`
  - Secondary Card / Diagram Surface: Dark Slate `#181C26`
  - Primary Text: Crisp Off-White `#F4F6FA`
  - Muted Secondary Text / Captions: Cool Gray `#A6B0C3`
  - Single Accent Color: Red-Orange `#FF4D2E` (use for key numbers, highlights, active states, and borders)
- **Typography:**
  - Clean sans-serif (e.g., Inter, Montserrat, or Space Grotesk).
  - Slide titles: `36–44 pt` Bold.
  - On-slide bullets: `22–26 pt` Regular, generous line spacing, max 4 bullets per slide.
  - Table / diagram labels: `16–20 pt` minimum so everything is readable from the back of a room.
- **Layout Principle:** Diagrams, screenshots, and charts dominate (`60–70%` of slide area); zero paragraphs on slides; minimal jargon.
- **Accuracy Guardrails (Important for Narration & Labels):**
  - This agent uses **no reinforcement learning (RL) and no trained neural network**. Never describe it as "learning" or "trained". It is a classical, deterministic robotics and algorithmic planning agent written in Python and Cython.
  - The agent **reads ViZDoom object labels** (`labels_buffer` and `state.labels` object names, IDs, bounding boxes, and world positions) rather than detecting enemies from raw RGB pixels.
  - **`--route` mode follows a path recorded from a human run** (`run1.csv`, Skill 2), simplified into 81 waypoints, 4 doors, and 1 exit switch.
  - **Game time** is always compared in **game seconds (`tics / 35`)** at Doom's fixed 35 tics/sec clock. **Per-step latency** is CPU compute time per decision, **not** human reaction time.

---

## Mode & Algorithm Scope Reference (For Accurate Slide Labeling)

| Component / Algorithm | Default Exploration Mode | `--route` Mode |
|---|---|---|
| Depth-to-world projection & dynamic label mask | Yes | Yes |
| 2D log-odds occupancy grid, Bresenham raycasting & 1-cell inflation | Yes | Yes |
| 8-connected binary-heap A* (no corner cutting) | Yes (frontiers, pickups, doors, `--exit`) | Yes (off-route rejoin & pickup detours) |
| Frontier detection, BFS clustering & frontier scoring | **Yes (Exploration only)** | No |
| 90-step progress watchdog & permanent window/frontier blacklist | **Yes (Exploration only)** | No |
| Recessed door-candidate probing & optional `--exit X Y` | **Yes (Exploration only)** | No |
| Recorded human route simplification (self-loop + RDP) | No | **Yes (`--route` only)** |
| Cross-track segment rejoin & door/exit `USE` state machine | No | **Yes (`--route` only)** |
| SR40 strafe-running (`±38.66°`) & continuous steering | No (discrete `TURN_LEFT`/`TURN_RIGHT` for nav) | **Yes (`--route` only)** |
| Combat override (aiming, firing, strafing) | Yes (nearest living monster `≤ 850 u`) | Yes (hitscanner-priority move-and-shoot, barrel safety, off-FOV damage scan) |
| Seen-pickup memory & A* detours | Yes (`HP < 55` or `ammo < 15`) | Yes (armor, weapon, `HP < 85` major medikits, `ammo < 6`) |

---

## Slide 1 — Classical Robotics Meets Doom: Fast, Explainable Navigation Without RL

### On-Slide Bullets
- **THE DOOM LAB:** A real-time, deterministic AI agent for *Freedoom: Phase 2* (`MAP01`) built in ViZDoom + Cython.
- **No RL, no trained model:** Built entirely from geometry, occupancy mapping, A* search, and state machines.
- **Honest sensor scope:** Reads ViZDoom depth, game variables, and object labels; `--route` follows a path recorded from a human run.
- **Result:** Completes `MAP01` in ~19–24 game seconds across Skills 1–4 (`100%` on fresh Phase 4 `n=10`/skill held-out seeds; `95–100%` on historical `n=20`/skill validation) with **sub-millisecond (`0.14–0.40 ms`)** CPU decision latency.

### Visual to Use
- **Hero full-bleed dark visual** using `presentation_assets/map01_annotated_debug_map.png` on the right half (slightly framed with a thin `#FF4D2E` border) and bold title + subtitle on the left half.

### Speaker Notes
- Welcome everyone. Today we are presenting *The Doom Lab* — an autonomous game agent built for *Freedoom: Phase 2* `MAP01` using ViZDoom and compiled Cython.
- Right up front, we want to be completely transparent about what this system is and is not: there is no reinforcement learning and no trained neural network here. Every decision comes from classical robotics algorithms — depth projection, 2D occupancy mapping, A* pathfinding, and explicit combat and door state machines.
- We also want to be transparent about inputs: the agent reads ViZDoom's depth buffer, exact game variables, and engine-provided object labels, and in its `--route` mode it follows a simplified path recorded from a single human run.
- **Code provenance (notes only):** Modular package `doom_lab/` (`cli.py`, `environment.py`, `config.py`, `route.py`, `evaluation.py`, `visualization.py`) with `main.py` compatibility facade; compiled Cython core `agent_logic.pyx` (`decide_action`, `update_occupancy_map`); build config `setup.py` + `pyproject.toml`.

---

## Slide 2 — Goal: Beat Doom MAP01 Reliably and Fast Using Explainable Algorithms

### On-Slide Bullets
- **The challenge:** Navigate multi-room 3D levels, open doors, fight hitscan enemies, manage health/ammo, and trigger the exit switch.
- **Why classical robotics?** Every failure can be inspected on a 2D map, diagnosed mathematically, and fixed without retraining.
- **Two operating modes:** Autonomous **exploration mode** (builds and explores from scratch) and **`--route` mode** (executes a recorded human trail at high speed).
- **Success criteria:** Higher completion rate and faster game time than human play across Doom Skills 1–5, running well within the 35 FPS tic budget.

### Visual to Use
- **Two-column comparison graphic** on dark cards with `#FF4D2E` top accent bars:
  - Left card: **Exploration Mode** — Unknown map → Build grid → Find frontiers → A* → Probe doors.
  - Right card: **`--route` Mode** — Recorded human trail (`run1.csv`) → Simplify to 81 waypoints → Strafe-run + Combat + Doors + A* rejoin.

### Speaker Notes
- Playing Doom well requires solving several problems at once: spatial mapping, door interaction, combat under fire, pickup management, and recovering when stuck on geometry.
- Instead of treating the game as a black-box neural policy, our goal was to see how far classical, inspectable robotics algorithms can go. When the agent gets stuck on a staircase or dies to an explosive barrel, we can inspect the exact grid cell or state transition and fix the root cause.
- We built two modes on the same mapping and combat core: an autonomous exploration mode for unguided mapping, and a `--route` mode that follows a path recorded from a human run so we can benchmark speed, combat survival, and multi-skill reliability all the way to the exit.
- **Code provenance (notes only):** CLI mode switching in `main.py` (`parse_args`, `load_route_from_csv`, `run_agent`, `run_benchmark`); mode dispatch in `agent_logic.pyx` (`set_route`, `decide_action`).

---

## Slide 3 — Every Game Tic Flows Through a 4-Stage Sense-Map-Decide-Act Pipeline

### On-Slide Bullets
- **Sense:** ViZDoom supplies `160×120` logic buffers (RGB screen, `uint8` depth, `uint8` object labels) plus 7 game variables (`HP`, `Ammo`, `X`, `Y`, `Angle`, `Kills`, `Damage`).
- **Map:** Dynamic actors are masked out; static horizon depth rays update a `320×320` 2D occupancy grid in Cython.
- **Decide:** Combat override runs first; otherwise either `--route` execution or frontier/A* exploration selects the next maneuver.
- **Act:** Outputs 10 unified buttons (movement, strafe, attack, use, sprint, and continuous yaw delta `TURN_LEFT_RIGHT_DELTA`).

### Visual to Use
- **Mermaid Flowchart (Render as clean horizontal pipeline diagram in Canva):**

```mermaid
flowchart LR
    S["SENSE (ViZDoom 35 tics/s)<br/>RGB + Depth + Object Labels<br/>7 Game Variables"]
    M["MAP (Cython)<br/>Dynamic Label Mask<br/>Depth -> World Projection<br/>320x320 Log-Odds & Nav Grid"]
    D["DECIDE (Cython)<br/>1. Combat Override<br/>2. Route Mode OR Exploration<br/>(A* / Frontiers / Doors / Pickups)"]
    A["ACT (10 Buttons)<br/>Move, Strafe, Attack, Use,<br/>Speed, Yaw Delta"]

    S --> M --> D --> A --> S
```

### Speaker Notes
- Here is the full loop that executes on every single Doom tic — 35 times per game second.
- First, ViZDoom gives us the rendered frame, a depth buffer, an object-label buffer with metadata for visible actors, and seven game variables including health, ammo, world X and Y position, facing angle, kill count, and cumulative damage taken. In watch mode, the game renders crisply at `800×600` for the viewer and stride-downscales the buffers to `160×120` so the logic stays identical.
- Second, the Cython mapper filters out dynamic actors like monsters and pickups, projects the remaining static wall depths into 2D world coordinates, and updates our occupancy grid.
- Third, the decision module checks for immediate combat threats first, and if clear, hands control to either the `--route` controller or the frontier-and-A* exploration planner.
- Finally, the agent sends a 10-channel button vector back to ViZDoom, including a continuous horizontal turn delta for crisp aiming and steering.
- **Code provenance (notes only):** `main.py` (`AGENT_BUTTONS`, `GAME_VARIABLES`, `downscale_buffers_for_logic`, `run_agent`); `agent_logic.pyx` (`update_occupancy_map`, `decide_action`).

---

## Slide 4 — Calibrated Horizon Depth Projection Turns Pixels into World Coordinates

### On-Slide Bullets
- **Pinhole geometry:** Horizontal `90°` FOV (`tan(FOV/2) = 1.0`) maps each screen column `u` to a world ray using player `(X, Y, Angle)`.
- **Calibrated depth scale:** `z = (d + 1.0) × 7.125` Doom units — adding the `1.0` near-plane offset cut wall position error from `7.01` to `1.06` units.
- **Horizon band (`42%–52%` height):** Takes per-column **maximum** valid static depth (`max_d`), clearing stair risers and door overhangs while keeping walls solid.
- **Dynamic masking & saturation:** Actors from `state.labels` are ignored; saturated wall readings (`d = 63` at `160×120`) act as max-range free rays (`~449` units), not fake walls.

### Visual to Use
- **Custom clean geometry diagram** (build in Canva from the schematic below) + key calibration callout badge (`MAE: 7.01 → 1.06 units`, `160×120 wall_sat = 63`):
  - Show a top-down camera frustum (`90°` FOV) from player `(X, Y)` with forward vector `(cos θ, sin θ)` and right vector `(sin θ, -cos θ)`.
  - Highlight one column `u` projecting to `X_w = X + z·cos θ + x_c·sin θ`, `Y_w = Y + z·sin θ - x_c·cos θ`, where `x_c = z · x_ndc · tan(45°)`.
  - Side callout showing a `160×120` frame with the `42%–52%` horizontal slice highlighted in `#FF4D2E`.

### Speaker Notes
- Turning a 2D depth image into an accurate floorplan took careful calibration against ViZDoom's software renderer.
- We use a standard pinhole camera model with Doom's 90-degree horizontal field of view. Early on, our walls were systematically shifted by 7 map units because the raw 8-bit depth buffer has a near-plane quantization offset. Adding `1.0` before multiplying by `7.125` units per tick dropped our wall measurement error from 7.01 units down to 1.06 units.
- Two more quirks mattered hugely in Doom's 2.5D engine. First, at `160×120`, ViZDoom's depth buffer saturates at `63`, not `255` — treating `63` as a wall planted phantom walls across open rooms, so we treat saturated pixels as free max-range rays. Second, we sample a narrow eye-level horizon band from 42% to 52% of screen height and take the maximum static depth in each column, after masking out monsters and pickups using ViZDoom's object labels. That lets the agent look right over ascending stairs without mistaking steps for solid walls.
- **Code provenance (notes only):** `agent_logic.pyx` (`DEPTH_SCALE_DEFAULT = 7.125`, `DEPTH_OFFSET_DEFAULT = 1.0`, `HORIZON_TOP_FRAC_DEFAULT = 0.42`, `HORIZON_BOT_FRAC_DEFAULT = 0.52`, `build_dynamic_label_mask`, `project_depth_to_world`).

---

## Slide 5 — Log-Odds Raycasting and C-Space Inflation Build a Safe 2D Nav Grid

### On-Slide Bullets
- **Grid scale:** `320 × 320` cells at `16` Doom units/cell (`5120 × 5120` units), anchored at spawn `(160, 160)` to cover all of `MAP01`.
- **Integer Bresenham raycasting (`nogil` C):** Interior cells get `L_FREE = -1`; wall endpoints get `L_OCC = +3`, deduplicated per frame and clamped to `[-12, +12]`.
- **4-state nav grid:** `≤ -2` = Free, `≥ +2` = Wall, else Unknown; cells the player physically visited are safeguarded as Free (`0.40%` raw conflict rate across 5 exploration runs).
- **Free-only inflation:** Pass 2 marks the 8-neighbors of unvisited walls as **Inflated** (`3.5×` A* traversal cost) without inflating Unknown cells, preventing phantom frontiers.

### Visual to Use
- **Image:** `presentation_assets/map01_annotated_debug_map.png`
- **Caption on slide:** *Live `320×320` occupancy map built during a `MAP01` run (Skill 3, Seed 3000): white = Free, black = Wall, orange = Inflated C-space, blue = Agent trajectory.*

### Speaker Notes
- Once each column's depth is projected into world coordinates, we trace integer Bresenham rays in pure C — with Python's GIL released — from the player's grid cell to each ray endpoint.
- Every cell a ray passes through gets a log-odds update of minus one for free space, and wall hits add plus three at the endpoint, clamped between minus twelve and plus twelve. Per-frame stamp arrays ensure a cell is only updated once per frame even if multiple rays cross it.
- We then classify the grid into four states: Unknown, Free, Raw Wall, and Inflated. Because the Doom player has a 16-unit body radius, we inflate one cell around every wall so A* prefers staying away from wall edges unless it has to squeeze through a doorway. Crucially, we only inflate Free cells, never Unknown cells — otherwise the outer edges of walls would look like explorable space.
- Before these calibration fixes, 12.8% of visited cells had wall conflicts; afterward, raw conflicts dropped to 0.0% on our 1000-step patrol test and 0.40% across full multi-room exploration.
- **Code provenance (notes only):** `agent_logic.pyx` (`GRID_SIZE_VAL = 320`, `CELL_SIZE_VAL = 16.0`, `L_FREE_VAL = -1`, `L_OCC_VAL = 3`, `bresenham_ray`, `update_occupancy_map`, `build_nav_grid`, `get_occupancy_stats`).

---

## Slide 6 — Exploration Mode Uses Frontier Clustering and Binary-Heap A*

### On-Slide Bullets
- **Exploration mode only:** Finds Free/Inflated cells bordering Unknown space and groups them with 8-connected BFS clustering (`min_cluster_size = 2`).
- **8-connected A\* (`nogil` C):** Uses a binary min-heap, octile heuristic, strict no-corner-cutting on diagonals, and `3.5×` cost on Inflated cells.
- **Frontier selection:** Evaluates up to 16 nearest clusters and picks the lowest `path_cost / (1 + 0.5 · √cluster_size)` to balance distance against information gain.
- **Persistence & fallback:** Keeps goals until reached or blocked; a 90-step watchdog blacklists unreachable targets, and recessed door probing kicks in when no frontiers remain.

### Visual to Use
- **Image:** `presentation_assets/map01_exploration_frontiers.png`
- **Caption on slide:** *Exploration mode snapshot (Step 420, `MAP01`, Skill 2, Seed 1000): cyan = frontier clusters, yellow = chosen goal, magenta = A* path, blue = trajectory.*

### Speaker Notes
- When running without a pre-recorded route — in default exploration mode — the agent decides where to go using frontier-based exploration.
- A frontier is any traversable cell that sits right next to unknown space. We cluster adjacent frontier cells using 8-connected breadth-first search in Cython and snap each cluster's center to a passable cell.
- Next, our Cython A* planner computes exact paths to the top candidate clusters. A* uses an 8-connected grid with a binary min-heap, forbids diagonal corner-cutting around walls, and penalizes inflated wall-adjacent cells by 3.5x. We score each frontier by path cost divided by one plus half the square root of cluster size, so the agent favors large, nearby unexplored openings.
- If a goal stops making progress for 90 steps, it is blacklisted; if no reachable frontiers remain, the agent searches for recessed wall alcoves with unknown space behind them and probes them with `USE` to open closed doors. Note that frontier detection and door probing run **only** in exploration mode, not in `--route` mode.
- **Code provenance (notes only):** `agent_logic.pyx` (`detect_frontiers`, `_astar_search_c`, `astar_path`, `_select_door_candidate`, `decide_action` exploration branch).

---

## Slide 7 — `--route` Mode Executes Simplified Human Waypoints with Door & Stuck Recovery

### On-Slide Bullets
- **Route extraction (`--route` only):** Reads a manual telemetry CSV (`run1.csv`), shortcuts self-loops (`≤ 16 u`), simplifies with RDP (`8 u`), and merges `USE` clusters into **81 waypoints, 4 doors, and 1 exit switch** (`11,857 → 7,642` units).
- **Door & exit state machine:** Approaches within `36–40 u`, snaps facing angle, presses `USE`, and verifies door opening by checking center-screen depth (`+6` ticks or `≥ 22`).
- **Smart A\* rejoin:** Uses cross-track distance to the route segment (`> 140 u`) so long straights never falsely trigger rejoin, and never skips a required door or exit.
- **Stuck recovery:** If displacement `< 32 u` over 28 tics, backs up, temporarily blocks a `3×3` patch ahead (`250` steps), and replans around ledges or pillars via A*.

### Visual to Use
- **Left (60%):** Mermaid State Machine Diagram (for `--route` mode):

```mermaid
stateDiagram-v2
    [*] --> FollowRoute
    FollowRoute --> CombatOverride : Living threat in priority range
    CombatOverride --> FollowRoute : Threat cleared / out of ammo
    FollowRoute --> PickupDetour : Armor / Weapon / HP<85 / Ammo<6
    PickupDetour --> AStarRejoin : Collected or 35-tic timeout
    FollowRoute --> AStarRejoin : Off-route (cross-track > 140 u)
    AStarRejoin --> FollowRoute : Within 56 u of rejoin waypoint
    FollowRoute --> DoorExitSM : At DOOR (<=36 u) or EXIT (<=40 u)
    DoorExitSM --> FollowRoute : Center depth opens (door) / retries
    FollowRoute --> StuckBackup : Disp < 32 u in 28 tics
    StuckBackup --> AStarRejoin : Back up 10 tics + temp 3x3 block
```

- **Right (40%):** `presentation_assets/gameplay_door.png`
  - *Caption: Agent approaching Door 1 (`wp[20]`) on `MAP01` before entering the `FACE → USE → WAIT` sequence.*

### Speaker Notes
- In `--route` mode, we start from a single human completion (`run1.csv`) and compress the raw 11,857-unit trail down to 81 clean waypoints totaling 7,642 units, while preserving every required door and exit `USE` location and angle.
- Rather than blindly replaying button presses — which would fail immediately when enemies or physics vary across seeds — the agent actively tracks its position along the route. If combat or a pickup pulls it more than 140 units off the route segment, it invokes our A* planner on the live occupancy grid to rejoin safely without ever skipping a required door.
- At each door, a dedicated state machine faces the recorded door angle, presses `USE`, and watches the center depth buffer to confirm the door actually lifted before sprinting through. If the agent ever gets wedged on a pillar or ledge for 28 tics, it backs up, temporarily blocks the obstacle cells in front of it, and routes around.
- **Code provenance (notes only):** `main.py` (`load_route_from_csv`, `_shortcut_self_loops`, `_rdp_simplify`); `agent_logic.pyx` (`_route_step`, `_route_plan_rejoin_path`, `_route_advance_forward`, `_measure_center_depth`, `RDOOR_*` states).

---

## Slide 8 — Selective Combat, Pickup Detours, and SR40 Strafe-Running Drive Speed & Survival

### On-Slide Bullets
- **Label-driven combat:** Reads `state.labels` to target living monsters (filtering out corpses with `height < 0.75 × width`, pickups, and projectiles) and snaps aim in 1 tic via `TURN_LEFT_RIGHT_DELTA`.
- **Threat priority & safety (`--route`):** Prioritizes hitscanners (`ShotgunGuy`/`ChaingunGuy` > `Zombieman` > blockers), keeps moving along the route while firing, checks `ExplosiveBarrel` line-of-fire, and runs an off-FOV damage-reaction spin.
- **Opportunistic pickups:** Remembers seen items and takes short A* detours (`≤ 10–16` cells, 35-tic cap) for armor, weapons, major health (`HP < 85`), and ammo (`< 6`) in `--route` mode (`HP < 55` / `ammo < 15` in exploration).
- **SR40 strafe-running (`--route`):** Combines forward + strafe + sprint at `±38.66°` on clear straights, boosting average speed from `6.99` to `11.12` units/tic (disabled in `--smooth` watch mode).

### Visual to Use
- **Left (55%):** `presentation_assets/gameplay_combat.png`
  - *Caption: Live combat override firing Shotgun dead-center at a `DoomImp` on `MAP01` (Skill 3, Seed 3000).*
- **Right (45%):** **Speed & Survival Impact Callout Table** (render as clean dark KPI cards with `#FF4D2E` numbers):

| Optimization (`MAP01`, `--route`) | Before | After |
|---|---|---|
| Part 5 → Part 6 Speed (`Skill 2`, `seeds 1000–1004`, `n=5`) | `1,636.8` tics (`46.77 s`) | `612.4` tics (`17.50 s`, **-62.6%**) |
| Skill 3 Damage Taken (`seeds 1000–1009`, `n=10`) | `39.9` mean dmg | `17.2` mean dmg (**-56.9%**) |
| Skill 5 Survival (`seeds 1000–1009`, `n=10`) | `1/10` exits (`10%`) | `4/10` exits (**40%**) |

### Speaker Notes
- Speed and survival come from three tightly integrated behaviors.
- First, combat. Because we read ViZDoom's object labels, the agent knows which visible sprites are living monsters and skips flat corpses, pickups, and fireballs. In `--route` mode, it prioritizes high-damage hitscanners like ShotgunGuys first, projects its movement onto the route so it keeps advancing while shooting, refuses to fire when an explosive barrel is in the line of fire, and briefly spins to spot off-screen attackers if it takes damage.
- Second, pickups. Whenever the agent sees armor, a shotgun, a medikit, or ammo, it remembers the world coordinates and takes short, A*-planned detours capped at 35 tics so it never wastes time on unreachable items.
- Third, movement. On open straights in `--route` mode, the agent uses Doom's classic SR40 strafe-running technique — angling 38.66 degrees off the path while holding forward, strafe, and sprint — which increased overall speed from 6.99 to 11.12 map units per tic and cut completion time by 62.6%. For comfortable human viewing, `--smooth` disables SR40 and caps turn rate at 12 degrees per tic.
- **Code provenance (notes only):** `agent_logic.pyx` (`LIVING_MONSTER_NAMES`, `HIGH_THREAT_HITSCAN_NAMES`, `decide_action` combat block, `_route_steer_to_point`, `_select_pickup_from_pool`, `set_smooth_mode`).

---

## Slide 9 — Walkthrough: One `MAP01` Run Shows How Every Component Hands Off Control

### On-Slide Bullets
- **Stage 1 — Start Corridor → Door 1 (`wp0–20`):** SR40 strafe-run east, grab armor/shotgun if seen, trigger `RDOOR_FACE → USE → WAIT` at Door 1 (`tic ~70`).
- **Stage 2 — Central Two-Pillar Hall (`wp21–41`):** Hitscanner-priority move-and-shoot clears `Zombieman`/`ShotgunGuy` threats; A* rejoin recovers any combat detour before Door 2.
- **Stage 3 — East Wing & South Corridor (`wp42–66`):** Open Door 3 (`wp54`), grab medikit/ammo if needed, navigate south hallway with barrel-safe combat, and open Door 4 (`wp66`).
- **Stage 4 — Exit Room (`wp67–80`):** Clear final `DoomImp` guard, approach exit switch (`wp80`), align to `99.1°`, and fire `RDOOR_EXIT_USE` (`tic ~754`, `21.5 s`).

### Visual to Use
- **Split Visual:**
  - **Left (65%):** `presentation_assets/map01_annotated_debug_map.png` (annotated `START → Door 1 → Door 2 → Door 3 → Door 4 → EXIT` path, Skill 3, Seed 3000, 755 steps).
  - **Right (35%):** `presentation_assets/gameplay_exit.png`
    - *Caption: Agent aligned at `wp[80]` pressing `USE` on the `MAP01` exit switch (`tic 754`).*

### Speaker Notes
- Let's trace one actual completed run on `MAP01` — Skill 3, Seed 3000 — to see how these pieces fit together in real time.
- At spawn on the left, the agent initializes the occupancy grid and immediately SR40 strafe-runs down the starting hallway. Around tic 60 to 70, it reaches Door 1, snaps to the door angle, presses `USE`, and confirms the depth buffer opened before running into the central two-pillar hall.
- In the central hall, combat override takes priority against hitscan enemies while projecting movement toward Door 2, and A* rejoin pulls the agent cleanly back onto the route after any sidestep or pickup detour.
- It then clears the east wing through Door 3, sweeps west along the south corridor through Door 4, defeats the Imp guarding the final chamber, and reaches the exit switch at waypoint 80 — hitting `USE` at tic 754, or 21.5 game seconds.
- **Code provenance (notes only):** `main.py` (`load_route_from_csv`, `save_nav_debug_png`); `agent_logic.pyx` (`_route_step`, `decide_action`); captured from `freedoom2.wad`, `map01`, Skill 3, Seed 3000.

---

## Slide 10 — Results: `--route` Agent Beats Human Speed by 2–3× Across Skills 2–4

### On-Slide Bullets
- **Faster & more consistent (Skills 2–4):** On `MAP01`, `--route` finishes in **19.3–24.1 s** (`10/10` on fresh Phase 4 held-out `3000–3009`) vs **46.1–68.3 s** for human play, with **40–100%** human completion (`2/5` on Skill 4).
- **Every human attempt counted:** Human Skill 4 had **3 deaths in 5 attempts** (`2/5 = 40%` exits; `15.0` mean HP across all 5 runs), compared to **`10/10` (`100%`)** on fresh Phase 4 `3000–3009` and **`19/20` (`95%`)** on historical `3000–3019`.
- **Nightmare! (Skill 5) remains hard:** Agent survives **`4/10` (`40%`)** on fresh Phase 4 `3000–3009` (`6` deaths, `0` timeouts; historical `6/20 = 30%` on `3000–3019`) due to fast/respawning hitscanners (no human Skill 5 runs recorded).
- **Sub-millisecond CPU latency (not human reaction time):** After Phase 3 active-bounds optimization, `total_pipeline_step` dropped **`3.3–4.0×`** to **`0.143–0.158 ms/step`** (`0.189–0.400 ms/step` across full Phase 4 benchmark suites) — **`0.5–1.4%`** of Doom's `28.57 ms` tic budget.

### Visual to Use
- **Grouped Bar Chart (Completion % and Mean Exit Time in Game Seconds)** + **Compact Data Tables** below (build charts in Canva directly from these exact numbers):

#### Table 1 — `MAP01` (`freedoom2.wad`) Human (`manual`) vs Agent (`--route run1.csv`, `160×120`, timeout `5000`)

| Skill (Doom Name) | Player / Mode | Seeds & Sample (`n`) | Completion | Deaths | Mean Time of Completed Runs | Mean Final HP (All Runs) |
|---|---|---|---|---|---|---|
| **1** (I'm Too Young To Die) | Human (`manual`) | Not tested (`n = 0`) | N/A | N/A | N/A | N/A |
| **1** (I'm Too Young To Die) | Agent (`--route`) | `3000–3019` (`n = 20`) | **20/20 (100%)** | 0 | **19.95 s** (`698.2` tics) | **97.7** |
| **2** (Hey, Not Too Rough) | Human (`manual`) | `3000–3004` (`n = 5`) | 5/5 (100%) | 0 | 68.30 s (`2,390.6` tics) | 89.8 |
| **2** (Hey, Not Too Rough) | Agent (`--route`) | `3000–3019` (`n = 20`) | **20/20 (100%)** | 0 | **20.28 s** (`709.9` tics) | **90.6** |
| **3** (Hurt Me Plenty) | Human (`manual`) | `3000–3002, 3004` (`n = 4`) | 4/4 (100%) | 0 | 63.49 s (`2,222.0` tics) | 49.3 |
| **3** (Hurt Me Plenty) | Agent (`--route`) | `3000–3019` (`n = 20`) | **20/20 (100%)** | 0 | **21.14 s** (`739.8` tics) | **89.7** |
| **4** (Ultra-Violence) | Human (`manual`) | `3000–3004` (`n = 5`) | 2/5 (40%) | 3 | 46.10 s (`1,613.5` tics, `n = 2`) | 15.0 *(37.5 on exits)* |
| **4** (Ultra-Violence) | Agent (`--route`) | `3000–3019` (`n = 20`) | **19/20 (95%)** | 1 | **23.85 s** (`834.7` tics, `n = 19`) | **61.4** |
| **5** (Nightmare!) | Human (`manual`) | Not tested (`n = 0`) | N/A | N/A | N/A | N/A |
| **5** (Nightmare!) | Agent (`--route`) | `3000–3019` (`n = 20`) | **6/20 (30%)** | 14 | **24.34 s** (`851.8` tics, `n = 6`) | **5.5** |

*Note: On the exact matched Skill 2 seeds `3000–3004` (`n = 5`, fresh run), Agent `--route` achieved `5/5 (100%)`, `0` deaths, `21.02 s` (`735.8` tics) mean exit time, and `89.6` mean HP. Separate human reference route `run1.csv` (Skill 2) took `75.54 s` (`2,644` tics).*

#### Table 2 — Per-Step Compute Latency (`160×120` Logic, `MAP01`, Skill 2; **Compute Time ≠ Human Reaction Time**)

| Mode & Dataset | Seeds & Sample (`n`) | Mean Latency | Median Latency | p95 Latency | Share of 35 FPS Tic (`28.57 ms`) |
|---|---|---|---|---|---|
| `--route` (Phase 3 Profile, active bounds) | `1000` (`500` steps) | **`0.143 ms`** | **`0.114 ms`** | **`0.313 ms`** | **`0.5%`** (mean) |
| Exploration (Phase 3 Profile, active bounds) | `1000` (`500` steps) | **`0.158 ms`** | **`0.127 ms`** | **`0.367 ms`** | **`0.6%`** (mean) |
| `--route` (Phase 4 Benchmark, tuning) | `1000–1004` (`n = 5`) | **`0.189 ms`** | `0.151 ms` *(p3)* | **`0.365 ms`** | **`0.7%`** (mean) |
| `--route` (Phase 4 Benchmark, held-out) | `3000–3009` (`n = 10`) | **`0.247 ms`** | — | **`0.800 ms`** | **`0.9%`** (mean) |
| `--route` (Historical `STATUS.md` Part 6) | `2000–2019` (`n = 20`) | `0.535 ms` | `0.507 ms` | `0.713 ms` | `1.9%` (mean) |

### Speaker Notes
- Here are our head-to-head results on `MAP01`, comparing human attempts from `human_results.csv` against our `--route` agent across all five Doom skills. All times are converted to game seconds by dividing tics by 35, and every human attempt is counted — including deaths.
- On Skill 2, both human and agent finish 100% of runs, but the agent finishes in 20.3 seconds compared to 68.3 seconds for the human — more than 3 times faster. On Skill 3, the agent maintains 100% completion and finishes with 89.7 average HP versus 49.3 for the human.
- On Skill 4, Ultra-Violence, the human died in 3 of 5 attempts (`40%` completion, `46.1` seconds on the 2 completions), whereas the agent completed 19 of 20 unseen validation seeds (`95%`) in 23.9 seconds with 61.4 average HP.
- On Skill 5, Nightmare, enemy speed and respawns drop the agent to 6 of 20 completions (`30%`), though with zero timeouts.
- Finally, look at step latency: our Cython pipeline takes roughly half a millisecond to a few milliseconds per tic depending on host CPU load — well under the 28.57-millisecond budget of a 35 FPS game tic. To be clear, this is per-step CPU compute time, not a measure of human reaction time.
- **Code provenance (notes only):** Human data from `human_results.csv` (14 rows across Skills 2, 3, 4) and `run1.csv`; agent data from `STATUS.md` Part 4/6/8 (`main.py --benchmark 20 --seed 3000 --route run1.csv --skill 1..5`) and fresh verification run (`seeds 3000–3004`, Skill 2).

---

## Slide 11 — Limitations and Future Work: Unseen Maps, Nightmare!, and Perception

### On-Slide Bullets
- **Unseen maps (Exploration `0/5` on `MAP01`, `0/3` on `MAP02`):** Survives `100%` (`0` deaths) with `0.23%–0.47%` raw occupancy conflicts; Phase 2 added vertical sill detection and continuous yaw steering, yet autonomous door/switch discovery remains future work.
- **Nightmare! survival (`4/10` on fresh `3000–3009`):** Phase 2 resolved the `wp[36..40]` pit-rejoin loop (`seed 3014`: `45 → 5` stalls, escaping past Door 2), but respawning hitscanners still overwhelm linear pushing — needs cover-seeking combat & weapon switching.
- **Sensor assumptions:** Currently relies on ViZDoom object labels (`state.labels`) and a human-recorded route (`--route`) for exits — future work can replace labels with lightweight vision and generalize switch discovery.
- **Achieved in Phase 3 & 4:** Active explored bounding-box scans cut `build_nav_grid` by **`8.3–8.4×`** and total step latency by **`3.3–4.0×`** (`0.14–0.16 ms/step`); `23` automated unit/integration tests and GitHub Actions CI are now in place.

### Visual to Use
- **4-quadrant Roadmap Grid** on dark cards with `#FF4D2E` numbered badges (`01`–`04`):
  1. **Unseen Maps** — Autonomous door/exit switch discovery beyond `MAP01`/`MAP02` mapping (`0.23%` conflicts).
  2. **Nightmare! Survival** — Cover-seeking combat & weapon switching (pit-rejoin loop fixed in Phase 2).
  3. **Hybrid / Vision-Only** — Replace engine labels with lightweight RGB detection or residual RL combat.
  4. **Cython Encapsulation** — Convert module globals to a `cdef class` for parallel multi-agent rollouts.

### Speaker Notes
- We want to close with an honest look at what still breaks and what comes next.
- First, on unseen maps without a recorded route, our exploration agent survives 100% of runs and maps over 6,500 cells, but still gets `0/5` exits on `MAP01`. The reason is a classic 2.5D robotics problem: three waist-high windows in the central hall are open at eye level, so depth rays see straight into the courtyard beyond and create tempting frontiers the player cannot walk through. Detecting vertical depth steps below the horizon will let the agent recognize window sills immediately.
- Second, on Nightmare difficulty, 30% completion shows that reactive move-and-shoot is not enough against respawning hitscanners; adding cover-aware movement and fixing a rare pit-rejoin loop at waypoints 36 to 40 are our next survival targets.
- Third, our current system leans on ViZDoom's object labels for combat and a human-recorded route for fast exits; reducing that reliance and bounding our `320×320` grid scans to the active explored region are clear next engineering steps. Thank you!
- **Code provenance (notes only):** Exploration benchmark in `STATUS.md` Part 4 & Section 7 (`Open Problems`); window-blocking logic in `agent_logic.pyx` (`_perm_block_view`, `_perm_blacklist_area`); full-grid scans in `agent_logic.pyx` (`build_nav_grid`, `detect_frontiers`).
