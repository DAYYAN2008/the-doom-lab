"""Profile per-stage CPU latency and static grid memory of THE DOOM LAB pipeline.

Measures mean, median, and p95 latency (ms and us) for:
  - downscale_buffers_for_logic (when render_res != logic_res)
  - project_depth_to_world
  - update_occupancy_map (includes dynamic mask, projection, raycasting, nav rebuild)
  - build_nav_grid
  - detect_frontiers
  - astar_path (sample query across active grid)
  - decide_action
"""

import argparse
import json
import os
import sys
import time
import numpy as np

# Ensure repository root is importable when invoked as a script
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import agent_logic
import main as doom_main


def _stats(samples_ms):
    if not samples_ms:
        return {"count": 0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "max_ms": float(arr.max()),
    }


def profile_episode(
    wad_path="freedoom2.wad",
    map_name="map01",
    skill=2,
    seed=1000,
    max_steps=500,
    resolution="160x120",
    route_path=None,
    episode_timeout=5000,
):
    if route_path:
        waypoints, _ = doom_main.load_route_from_csv(route_path)
        agent_logic.set_route(waypoints)
    else:
        agent_logic.clear_route()
    agent_logic.clear_exit_goal()
    agent_logic.set_smooth_mode(False)

    game = doom_main.create_agent_game(
        wad_path=wad_path,
        map_name=map_name,
        skill=skill,
        resolution=resolution,
        window_visible=False,
        episode_timeout=episode_timeout,
    )

    timings = {
        "downscale_buffers_for_logic": [],
        "project_depth_to_world": [],
        "update_occupancy_map": [],
        "build_nav_grid": [],
        "detect_frontiers": [],
        "astar_path": [],
        "decide_action": [],
        "total_pipeline_step": [],
    }
    try:
        game.set_seed(seed)
        game.new_episode()
        step = 0
        map_reset = False
        start_gx, start_gy = agent_logic.GRID_SIZE // 2, agent_logic.GRID_SIZE // 2
        while not game.is_episode_finished() and step < max_steps:
            state = game.get_state()
            if state is None:
                break
            screen_buf = state.screen_buffer
            depth_buf = state.depth_buffer
            labels_buf = state.labels_buffer
            game_vars = np.asarray(state.game_variables, dtype=np.float64)

            if not map_reset:
                agent_logic.reset_occupancy_map(float(game_vars[2]), float(game_vars[3]))
                start_gx, start_gy = agent_logic.world_to_grid(float(game_vars[2]), float(game_vars[3]))
                map_reset = True

            t_all0 = time.perf_counter()

            t0 = time.perf_counter()
            l_screen, l_depth, l_labels, l_meta = doom_main.downscale_buffers_for_logic(
                screen_buf, depth_buf, labels_buf, state.labels
            )
            t1 = time.perf_counter()
            timings["downscale_buffers_for_logic"].append((t1 - t0) * 1000.0)

            t0 = time.perf_counter()
            agent_logic.update_occupancy_map(l_depth, l_labels, l_meta, game_vars)
            t1 = time.perf_counter()
            timings["update_occupancy_map"].append((t1 - t0) * 1000.0)

            t0 = time.perf_counter()
            action = agent_logic.decide_action(l_screen, l_depth, l_labels, game_vars, step, l_meta)
            t1 = time.perf_counter()
            timings["decide_action"].append((t1 - t0) * 1000.0)

            t_all1 = time.perf_counter()
            timings["total_pipeline_step"].append((t_all1 - t_all0) * 1000.0)

            # Isolated micro-benchmarks sampled after updating state (every step for accurate p95)
            dyn_mask = agent_logic.build_dynamic_label_mask(l_meta)
            t0 = time.perf_counter()
            agent_logic.project_depth_to_world(
                l_depth, l_labels, float(game_vars[2]), float(game_vars[3]), float(game_vars[4]), dyn_mask
            )
            t1 = time.perf_counter()
            timings["project_depth_to_world"].append((t1 - t0) * 1000.0)

            t0 = time.perf_counter()
            agent_logic.build_nav_grid()
            t1 = time.perf_counter()
            timings["build_nav_grid"].append((t1 - t0) * 1000.0)

            t0 = time.perf_counter()
            clusters, _ = agent_logic.detect_frontiers(2)
            t1 = time.perf_counter()
            timings["detect_frontiers"].append((t1 - t0) * 1000.0)

            if clusters:
                cur_gx, cur_gy = agent_logic.world_to_grid(float(game_vars[2]), float(game_vars[3]))
                tgx, tgy, _ = clusters[0]
                t0 = time.perf_counter()
                agent_logic.astar_path(cur_gx, cur_gy, tgx, tgy)
                t1 = time.perf_counter()
                timings["astar_path"].append((t1 - t0) * 1000.0)

            game.make_action(action, 1)
            step += 1

        stats = agent_logic.get_occupancy_stats()
    finally:
        game.close()

    gsize = agent_logic.GRID_SIZE
    static_grid_bytes = (
        gsize * gsize * 1   # log_odds (int8)
        + gsize * gsize * 1 # nav_grid (uint8)
        + gsize * gsize * 1 # visited_grid (uint8)
        + gsize * gsize * 4 # free_stamp (uint32)
        + gsize * gsize * 4 # occ_stamp (uint32)
        + gsize * gsize * 1 # frontier_mask (uint8)
        + gsize * gsize * 1 # cluster_vis (uint8)
        + gsize * gsize * 4 # bfs_queue (int32)
        + gsize * gsize * 8 # astar_g (float64)
        + gsize * gsize * 4 # astar_parent (int32)
        + gsize * gsize * 4 # astar_seen (uint32)
        + gsize * gsize * 4 # astar_closed (uint32)
        + (gsize * gsize * 2) * (8 + 4) # heap_f + heap_node
        + gsize * gsize * 4 # astar_path (int32)
        + gsize * gsize * 4 * 3 # blacklist_until, door_tried_until, temp_block_until
        + gsize * gsize * 1 * 2 # perm_block, perm_blacklist
    )

    return {
        "map": map_name,
        "skill": skill,
        "seed": seed,
        "resolution": resolution,
        "mode": "route" if route_path else "explore",
        "steps_run": step,
        "grid_size": gsize,
        "static_grid_bytes_est": int(static_grid_bytes),
        "occupancy_stats": stats,
        "timings": {k: _stats(v) for k, v in timings.items()},
    }


def main():
    parser = argparse.ArgumentParser(description="Profile THE DOOM LAB pipeline stages")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--skill", type=int, default=2)
    parser.add_argument("--map", dest="map_name", default="map01")
    parser.add_argument("--route", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    res_list = []
    for res in ("160x120", "800x600"):
        report = profile_episode(
            map_name=args.map_name,
            skill=args.skill,
            seed=args.seed,
            max_steps=args.steps,
            resolution=res,
            route_path=args.route,
        )
        res_list.append(report)
        print(
            f"\n=== Profile: {report['map']} | mode={report['mode']} | skill={report['skill']} "
            f"| seed={report['seed']} | render={res} -> logic=160x120 | steps={report['steps_run']} ==="
        )
        print(
            f"  Grid: {report['grid_size']}x{report['grid_size']} | "
            f"Est static arrays: {report['static_grid_bytes_est'] / (1024 * 1024):.2f} MiB | "
            f"Explored free={report['occupancy_stats']['free_cells']}, "
            f"raw_occ={report['occupancy_stats']['raw_occupied_cells']}, "
            f"inf={report['occupancy_stats']['inflated_cells']}, "
            f"visited={report['occupancy_stats']['visited_cells']}"
        )
        print(f"  {'Stage':30s} {'Count':>6s} {'Mean ms':>9s} {'Med ms':>9s} {'p95 ms':>9s} {'Max ms':>9s}")
        for name, st in report["timings"].items():
            print(
                f"  {name:30s} {st['count']:6d} {st['mean_ms']:9.4f} {st['median_ms']:9.4f} "
                f"{st['p95_ms']:9.4f} {st['max_ms']:9.4f}"
            )

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res_list, f, indent=2)
        print(f"\nSaved JSON profile to: {args.json_out}")


if __name__ == "__main__":
    main()
