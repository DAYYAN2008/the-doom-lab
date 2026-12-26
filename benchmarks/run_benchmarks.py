"""Reproducible multi-mode benchmark runner for THE DOOM LAB.

Runs and writes timestamped CSVs plus a unified Markdown report under benchmarks/results/,
strictly separating:
  - --route mode (uses simplified human trail run1.csv) vs. independent exploration mode
  - Tuning seeds (1000..) vs. held-out validation seeds (3000..)
  - MAP01 vs. unseen MAP02 exploration checks
  - Doom game time (tics / 35 s) vs. CPU compute latency (ms/step)
"""

import argparse
import datetime
import json
import os
import sys
import time
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import agent_logic
import cython
import vizdoom as vzd
from doom_lab.config import DOOM_TIC_FPS, format_skill_label
from doom_lab.environment import create_agent_game, downscale_buffers_for_logic
from doom_lab.evaluation import (
    append_result_csv,
    classify_episode_outcome,
    collect_episode_metrics,
    summarize_benchmark_results,
)
from doom_lab.route import load_route_from_csv


def _run_suite(
    name,
    map_name,
    skill,
    n_episodes,
    base_seed,
    episode_timeout,
    results_csv,
    route_path=None,
    exit_goal=None,
    resolution="160x120",
):
    agent_logic.set_smooth_mode(False)
    route_meta = None
    if route_path:
        wps, route_meta = load_route_from_csv(route_path)
        agent_logic.set_route(wps)
        agent_logic.clear_exit_goal()
        mode_label = "route"
    else:
        agent_logic.clear_route()
        if exit_goal is not None:
            agent_logic.set_exit_goal(float(exit_goal[0]), float(exit_goal[1]))
            mode_label = "explore_exit"
        else:
            agent_logic.clear_exit_goal()
            mode_label = "explore"

    if os.path.exists(results_csv):
        os.remove(results_csv)

    game = create_agent_game(
        map_name=map_name,
        skill=skill,
        resolution=resolution,
        window_visible=False,
        episode_timeout=episode_timeout,
    )
    results = []
    all_latencies_ms = []
    conflicts_total = 0
    visited_total = 0
    try:
        print(
            f"\n[{name}] map={map_name} mode={mode_label} skill={format_skill_label(skill)} "
            f"seeds={base_seed}..{base_seed + n_episodes - 1} timeout={episode_timeout}"
        )
        for ep in range(n_episodes):
            seed = base_seed + ep
            game.set_seed(seed)
            game.new_episode()
            step = 0
            map_reset = False
            ep_lat = []
            last_tic = 0
            last_hp = 100.0
            last_kills = 0
            last_dmg = 0.0

            while not game.is_episode_finished():
                state = game.get_state()
                if state is None:
                    break
                last_tic = int(state.tic)
                gv = np.asarray(state.game_variables, dtype=np.float64)
                last_hp = float(gv[0])
                if len(gv) > 5:
                    last_kills = int(round(float(gv[5])))
                if len(gv) > 6:
                    last_dmg = float(gv[6])
                if not map_reset:
                    agent_logic.reset_occupancy_map(float(gv[2]), float(gv[3]))
                    map_reset = True

                t0 = time.perf_counter()
                l_scr, l_dep, l_lbl, l_meta = downscale_buffers_for_logic(
                    state.screen_buffer, state.depth_buffer, state.labels_buffer, state.labels
                )
                agent_logic.update_occupancy_map(l_dep, l_lbl, l_meta, gv)
                action = agent_logic.decide_action(l_scr, l_dep, l_lbl, gv, step, l_meta)
                t1 = time.perf_counter()
                ep_lat.append((t1 - t0) * 1000.0)
                game.make_action(action, 1)
                step += 1

            outcome = classify_episode_outcome(game, episode_timeout)
            tics, final_hp, kills, dmg = collect_episode_metrics(
                game, outcome, last_tic, last_hp, last_kills, last_dmg
            )
            append_result_csv(results_csv, mode_label, skill, seed, outcome, tics, final_hp, kills, dmg)
            stats = agent_logic.get_occupancy_stats()
            rstate = agent_logic.get_route_debug_state() if route_path else None
            conflicts_total += stats["visited_raw_occ_conflicts"]
            visited_total += stats["visited_cells"]
            all_latencies_ms.extend(ep_lat)
            results.append(
                {
                    "outcome": outcome,
                    "tics": tics,
                    "hp": final_hp,
                    "kills": kills,
                    "damage_taken": dmg,
                    "explored_cells": stats["free_cells"] + stats["occupied_cells"],
                    "free_cells": stats["free_cells"],
                    "failures": rstate["failures"] if rstate else [],
                }
            )
    finally:
        game.close()

    summary = summarize_benchmark_results(
        results, all_latencies_ms, skill, base_seed, route_meta=route_meta, results_csv=results_csv
    )
    summary["name"] = name
    summary["map"] = map_name
    summary["mode"] = mode_label
    summary["timeout"] = episode_timeout
    summary["raw_conflicts"] = conflicts_total
    summary["visited_total"] = visited_total
    summary["conflict_pct"] = (100.0 * conflicts_total / visited_total) if visited_total else 0.0
    ex_s = f"{summary['exit_tics_mean'] / DOOM_TIC_FPS:.2f}s" if summary["exit_tics_mean"] is not None else "N/A"
    lat_m = summary["latency"]["mean_ms"] if summary["latency"] else 0.0
    lat_p95 = summary["latency"]["p95_ms"] if summary["latency"] else 0.0
    print(
        f"  -> {summary['exits']}/{summary['episodes']} ({summary['completion_pct']:.1f}%) exits | "
        f"deaths={summary['deaths']} timeouts={summary['timeouts']} | "
        f"exit_time={ex_s} | HP={summary['hp_mean']:.1f} | dmg={summary['dmg_mean']:.1f} | "
        f"explored={summary['explored_mean']:.0f} | CPU={lat_m:.3f}ms (p95 {lat_p95:.3f}ms)"
    )
    return summary


def write_markdown_report(out_md, summaries, meta):
    lines = [
        "# THE DOOM LAB — Reproducible Phase 4 Benchmark Report",
        "",
        f"- **Generated:** `{meta['timestamp']}`",
        f"- **Python:** `{meta['python']}` | **NumPy:** `{meta['numpy']}` | **Cython:** `{meta['cython']}` | **ViZDoom:** `{meta['vizdoom']}`",
        f"- **Logic Resolution:** `160x120` | **Grid:** `{agent_logic.GRID_SIZE}x{agent_logic.GRID_SIZE}` (`16.0 u/cell`)",
        f"- **Clock Note:** Doom game time = `tics / 35` s (`28.571 ms/tic`). CPU latency (`ms/step`) is decision compute time, **not** human reaction time.",
        "",
        "## Summary Table",
        "",
        "| Suite | Map | Mode | Skill | Seeds (`n`) | Exits | Deaths | Timeouts | Mean Exit Time (s / tics) | Worst Exit (tics) | Mean HP | Kills | Dmg | Explored | CPU Mean / p95 (ms) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        if s["exit_tics_mean"] is not None:
            et = f"{s['exit_tics_mean'] / DOOM_TIC_FPS:.2f} s ({s['exit_tics_mean']:.1f})"
            wt = f"{s['exit_tics_worst']}"
        else:
            et = "N/A"
            wt = "N/A"
        lat = s["latency"] or {"mean_ms": 0.0, "p95_ms": 0.0}
        lines.append(
            f"| {s['name']} | `{s['map']}` | `{s['mode']}` | {s['skill']} | "
            f"`{s['base_seed']}..{s['end_seed']}` (`{s['episodes']}`) | "
            f"**{s['exits']}/{s['episodes']} ({s['completion_pct']:.0f}%)** | {s['deaths']} | {s['timeouts']} | "
            f"{et} | {wt} | {s['hp_mean']:.1f} | {s['kills_mean']:.1f} | {s['dmg_mean']:.1f} | "
            f"{s['explored_mean']:.0f} | `{lat['mean_ms']:.3f}` / `{lat['p95_ms']:.3f}` |"
        )
    lines.extend(["", "## Raw-Occupied Visited Conflict Rate (Without Override)", ""])
    for s in summaries:
        lines.append(
            f"- **{s['name']}:** `{s['raw_conflicts']}/{s['visited_total']}` (`{s['conflict_pct']:.2f}%`)"
        )
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run reproducible Phase 4 benchmark suite")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "benchmarks", "results"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    run1 = os.path.join(REPO_ROOT, "run1.csv")

    summaries = []
    # 1. Tuning seed set (--route, Skill 2, seeds 1000..1004)
    summaries.append(
        _run_suite(
            "Route Tuning (S2)", "map01", 2, 5, 1000, 5000,
            os.path.join(args.out_dir, "route_s2_tuning_1000_1004.csv"),
            route_path=run1,
        )
    )
    # 2. Held-out validation set (--route, Skills 1..5, seeds 3000..3009)
    for sk in (1, 2, 3, 4, 5):
        summaries.append(
            _run_suite(
                f"Route Val (S{sk})", "map01", sk, 10, 3000, 5000,
                os.path.join(args.out_dir, f"route_s{sk}_val_3000_3009.csv"),
                route_path=run1,
            )
        )
    # 3. Default autonomous exploration on MAP01 (unguided & with --exit)
    summaries.append(
        _run_suite(
            "Explore Unguided (S2)", "map01", 2, 5, 1000, 2500,
            os.path.join(args.out_dir, "explore_map01_unguided_s2.csv"),
            route_path=None, exit_goal=None,
        )
    )
    summaries.append(
        _run_suite(
            "Explore + --exit (S2)", "map01", 2, 5, 1000, 3500,
            os.path.join(args.out_dir, "explore_map01_exit_s2.csv"),
            route_path=None, exit_goal=(228.0, -648.2),
        )
    )
    # 4. Unseen-map exploration check on MAP02 (unguided)
    summaries.append(
        _run_suite(
            "Unseen MAP02 Explore (S2)", "map02", 2, 3, 1000, 2000,
            os.path.join(args.out_dir, "explore_map02_unguided_s2.csv"),
            route_path=None, exit_goal=None,
        )
    )

    meta = {
        "timestamp": datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cython": cython.__version__,
        "vizdoom": vzd.__version__,
    }
    json_path = os.path.join(args.out_dir, "benchmark_summary.json")
    md_path = os.path.join(args.out_dir, "benchmark_summary.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"metadata": meta, "suites": summaries}, f, indent=2)
    write_markdown_report(md_path, summaries, meta)
    print(f"\nSaved benchmark report to:\n  - {md_path}\n  - {json_path}")


if __name__ == "__main__":
    main()
