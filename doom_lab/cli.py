"""Command-line interface and execution runners for THE DOOM LAB."""

import argparse
import csv
import os
import time
import numpy as np

import agent_logic

from .config import (
    LOGIC_HEIGHT,
    LOGIC_WIDTH,
    RESOLUTIONS,
    USE_BUTTON_INDEX,
    format_skill_label,
    parse_resolution,
    validate_positive_int,
    validate_skill,
    vzd,
)
from .environment import (
    AGENT_BUTTONS,
    create_agent_game,
    create_manual_game,
    downscale_buffers_for_logic,
)
from .evaluation import (
    append_result_csv,
    classify_episode_outcome,
    collect_episode_metrics,
    summarize_benchmark_results,
)
from .route import load_route_from_csv
from .visualization import _create_watch_display, render_watch_overlay, save_nav_debug_png


def _resolve_episode_record_path(record_path, ep_idx, total_episodes):
    """Return episode-specific recording path and ensure parent directory exists."""
    if not record_path:
        return ""
    if total_episodes > 1:
        root, ext = os.path.splitext(record_path)
        path = f"{root}_ep{ep_idx + 1}{ext or '.lmp'}"
    else:
        path = record_path
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path


def _configure_navigation_mode(route_path, exit_goal, smooth, max_turn_deg):
    """Configure smooth mode and either --route or exploration (+ optional --exit) mode."""
    agent_logic.set_smooth_mode(bool(smooth), float(max_turn_deg))
    route_meta = None
    waypoints = None
    if route_path:
        waypoints, route_meta = load_route_from_csv(route_path)
        agent_logic.set_route(waypoints)
        agent_logic.clear_exit_goal()
        print(
            f"Route loaded from {route_path}: {route_meta['num_waypoints']} waypoints "
            f"({len(route_meta['doors'])} doors, exit={'yes' if route_meta['exit'] else 'no'}), "
            f"length {route_meta['raw_length']:.1f} -> {route_meta['simplified_length']:.1f} units "
            f"(ref {route_meta['reference_tics']} tics)"
        )
    else:
        agent_logic.clear_route()
        if exit_goal is not None:
            agent_logic.set_exit_goal(float(exit_goal[0]), float(exit_goal[1]))
        else:
            agent_logic.clear_exit_goal()
    return waypoints, route_meta


def _route_waypoints_to_grid(waypoints):
    """Convert loaded route waypoints [(wx, wy, act, ang), ...] to [(gx, gy, act), ...]."""
    if not waypoints:
        return None
    out = []
    for wx, wy, act_type, _ in waypoints:
        gx, gy = agent_logic.world_to_grid(float(wx), float(wy))
        out.append((gx, gy, int(act_type)))
    return out


def run_agent(
    wad_path="freedoom2.wad",
    map_name="map01",
    skill=2,
    episodes=1,
    resolution="160x120",
    window_visible=False,
    frame_skip=1,
    max_steps=0,
    episode_timeout=10500,
    watch=False,
    save_map=None,
    exit_goal=None,
    route_path=None,
    seed=None,
    smooth=False,
    max_turn_deg=12.0,
    record_path=None,
    results_csv=None,
    no_overlay=False,
):
    validate_positive_int(frame_skip, "frame_skip", minimum=1)
    validate_skill(skill)

    print(f"Active skill: {format_skill_label(skill)}")
    route_waypoints, _ = _configure_navigation_mode(route_path, exit_goal, smooth, max_turn_deg)

    res_w, res_h = parse_resolution(resolution)
    watch_display_size = (max(800, res_w), max(600, res_h))
    pg = None
    pg_screen = None
    pacer = None
    show_overlay = not no_overlay
    overlay_font = None
    if watch:
        window_visible = False
        frame_skip = 1
        pg, pg_screen, pacer = _create_watch_display(
            watch_display_size,
            title=f"THE DOOM LAB — Watch ({resolution}, 35 FPS, Skill {skill})",
        )

    game = create_agent_game(
        wad_path=wad_path,
        map_name=map_name,
        skill=skill,
        resolution=resolution,
        window_visible=window_visible,
        episode_timeout=episode_timeout,
    )
    mode_label = "watch" if watch else ("route" if route_path else "agent")
    try:
        user_closed = False
        for ep in range(episodes):
            ep_seed = (seed + ep) if seed is not None else None
            if ep_seed is not None:
                game.set_seed(ep_seed)
            ep_record = _resolve_episode_record_path(record_path, ep, episodes)
            seed_str = f", Seed: {ep_seed}" if ep_seed is not None else ""
            watch_str = (
                f"True (render {resolution}, display {watch_display_size[0]}x{watch_display_size[1]}, 35 FPS)"
                if watch
                else "False"
            )
            smooth_str = f"True (max_turn={max_turn_deg:g} deg/tic, no SR40)" if smooth else "False"
            rec_str = f", Record: {ep_record}" if ep_record else ""
            print(
                f"Agent episode {ep + 1}/{episodes} — Map: {map_name}, Skill: {format_skill_label(skill)}{seed_str}, "
                f"RenderRes: {resolution}, LogicRes: {LOGIC_WIDTH}x{LOGIC_HEIGHT}, "
                f"FrameSkip: {frame_skip}, Watch: {watch_str}, Smooth: {smooth_str}{rec_str}"
            )
            if ep_record:
                game.new_episode(ep_record)
            else:
                game.new_episode()
            if pacer is not None:
                pacer.reset()

            step = 0
            total_reward = 0.0
            map_reset = False
            trajectory = []
            last_angle = 0.0
            last_tic = 0
            last_hp = 100.0
            last_kills = 0
            last_damage_taken = 0.0
            stopped_by_max_steps = False

            while not game.is_episode_finished():
                if max_steps > 0 and step >= max_steps:
                    stopped_by_max_steps = True
                    break

                if watch:
                    for event in pg.event.get():
                        if event.type == pg.QUIT or (
                            event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE
                        ):
                            user_closed = True
                            break
                        if event.type == pg.KEYDOWN and event.key == pg.K_TAB:
                            show_overlay = not show_overlay
                    if user_closed:
                        break

                state = game.get_state()
                if state is None:
                    break
                last_tic = int(state.tic)

                screen_buf = state.screen_buffer
                depth_buf = state.depth_buffer
                labels_buf = state.labels_buffer
                game_vars = np.asarray(state.game_variables, dtype=np.float64)
                last_hp = float(game_vars[0])
                if len(game_vars) > 5:
                    last_kills = int(round(float(game_vars[5])))
                if len(game_vars) > 6:
                    last_damage_taken = float(game_vars[6])

                if screen_buf is None or depth_buf is None or labels_buf is None:
                    raise RuntimeError("Expected screen, depth, and labels buffers to be populated")

                logic_screen, logic_depth, logic_labels_buf, logic_labels_meta = (
                    downscale_buffers_for_logic(
                        screen_buf, depth_buf, labels_buf, state.labels
                    )
                )

                t_step0 = time.perf_counter()
                if not map_reset:
                    agent_logic.reset_occupancy_map(float(game_vars[2]), float(game_vars[3]))
                    map_reset = True

                agent_logic.update_occupancy_map(
                    logic_depth,
                    logic_labels_buf,
                    logic_labels_meta,
                    game_vars,
                )

                gx, gy = agent_logic.world_to_grid(float(game_vars[2]), float(game_vars[3]))
                trajectory.append((gx, gy))
                last_angle = float(game_vars[4])

                if step == 0:
                    print(
                        f"  Initial obs — render: {screen_buf.shape} {screen_buf.dtype}, "
                        f"logic_depth: {logic_depth.shape} {logic_depth.dtype}, "
                        f"logic_labels: {logic_labels_buf.shape} {logic_labels_buf.dtype}, "
                        f"game_vars: {game_vars.tolist()}"
                    )

                action = agent_logic.decide_action(
                    logic_screen, logic_depth, logic_labels_buf, game_vars, step, logic_labels_meta
                )
                step_ms = (time.perf_counter() - t_step0) * 1000.0
                if len(action) != len(AGENT_BUTTONS):
                    raise ValueError(
                        f"Action length mismatch: got {len(action)}, expected {len(AGENT_BUTTONS)}"
                    )

                if watch:
                    h, w, _ = screen_buf.shape
                    frame_surf = pg.image.frombuffer(
                        np.ascontiguousarray(screen_buf), (w, h), "RGB"
                    )
                    if (w, h) != watch_display_size:
                        frame_surf = pg.transform.scale(frame_surf, watch_display_size)
                    pg_screen.blit(frame_surf, (0, 0))
                    if show_overlay:
                        diag = agent_logic.get_agent_diagnostics()
                        pstate = agent_logic.get_planner_debug_state()
                        overlay_font = render_watch_overlay(
                            pg,
                            pg_screen,
                            agent_logic.get_nav_grid(),
                            gx,
                            gy,
                            last_angle,
                            diag,
                            game_vars,
                            skill,
                            last_tic,
                            step_ms,
                            font=overlay_font,
                            path=pstate["path"],
                            goal=pstate["goal"],
                        )
                    pg.display.flip()
                    if step % 5 == 0:
                        smooth_tag = " | SMOOTH" if smooth else ""
                        pg.display.set_caption(
                            f"THE DOOM LAB — Watch ({w}x{h}, 35 FPS, Skill {skill}{smooth_tag}) | "
                            f"Tic {last_tic} | HP {int(last_hp)} | Ammo {int(game_vars[1])} | Kills {last_kills}"
                        )
                    pacer.wait()

                total_reward += game.make_action(action, frame_skip)
                step += 1

            stats = agent_logic.get_occupancy_stats()
            outcome = classify_episode_outcome(
                game, episode_timeout, stopped_by_max_steps=stopped_by_max_steps, interrupted=user_closed
            )
            ep_tics, final_hp, kills, damage_taken = collect_episode_metrics(
                game, outcome, last_tic, last_hp, last_kills, last_damage_taken
            )
            append_result_csv(
                results_csv, mode_label, skill, ep_seed, outcome, ep_tics, final_hp, kills, damage_taken
            )
            print(
                f"Episode {ep + 1} finished after {step} steps ({ep_tics} tics, skill: {skill}, outcome: {outcome}, "
                f"hp: {final_hp:.1f}, kills: {kills}, dmg_taken: {damage_taken:.1f}). "
                f"Total reward: {total_reward:.2f} (engine total: {game.get_total_reward():.2f}) | "
                f"Map coverage — free: {stats['free_cells']}, raw_occ: {stats['raw_occupied_cells']}, "
                f"inflated: {stats['inflated_cells']}, unknown: {stats['unknown_cells']}"
            )
            if results_csv:
                print(f"  Logged episode metrics to: {results_csv}")
            if ep_record:
                print(f"  Saved ViZDoom episode recording to: {ep_record}")
            if save_map:
                pstate = agent_logic.get_planner_debug_state()
                save_nav_debug_png(
                    save_map,
                    agent_logic.get_nav_grid(),
                    trajectory,
                    last_angle,
                    frontiers=pstate["frontiers"],
                    goal=pstate["goal"],
                    path=pstate["path"],
                    route_grid_pts=_route_waypoints_to_grid(route_waypoints),
                )
                print(f"  Saved nav debug PNG to: {save_map}")
            if route_path:
                rstate = agent_logic.get_route_debug_state()
                if rstate["failures"]:
                    print(f"  Route failure points ({len(rstate['failures'])}): {rstate['failures']}")
            if user_closed:
                break
    except KeyboardInterrupt:
        print("\nStopped agent run.")
    finally:
        game.close()
        if pg is not None:
            pg.quit()


def run_replay(
    replay_path,
    wad_path="freedoom2.wad",
    map_name="map01",
    skill=2,
    resolution="800x600",
    episode_timeout=10500,
):
    """Replay a recorded ViZDoom episode (.lmp) at high resolution and steady 35 FPS."""
    if not os.path.exists(replay_path):
        raise FileNotFoundError(f"Recording file not found: {replay_path}")

    res_w, res_h = parse_resolution(resolution)
    display_size = (max(800, res_w), max(600, res_h))
    pg, pg_screen, pacer = _create_watch_display(
        display_size,
        title=f"THE DOOM LAB — Replay ({resolution}, 35 FPS)",
    )

    game = create_agent_game(
        wad_path=wad_path,
        map_name=map_name,
        skill=skill,
        resolution=resolution,
        window_visible=False,
        episode_timeout=episode_timeout,
    )
    try:
        print(
            f"Replaying ViZDoom recording: {replay_path} — Map: {map_name}, "
            f"RenderRes: {resolution}, Display: {display_size[0]}x{display_size[1]}, 35 FPS"
        )
        game.replay_episode(replay_path)
        pacer.reset()

        step = 0
        last_tic = 0
        last_hp = 100.0
        user_closed = False

        while not game.is_episode_finished():
            for event in pg.event.get():
                if event.type == pg.QUIT or (
                    event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE
                ):
                    user_closed = True
                    break
            if user_closed:
                break

            state = game.get_state()
            if state is None:
                break
            last_tic = int(state.tic)
            screen_buf = state.screen_buffer
            game_vars = np.asarray(state.game_variables, dtype=np.float64)
            last_hp = float(game_vars[0])

            h, w, _ = screen_buf.shape
            frame_surf = pg.image.frombuffer(
                np.ascontiguousarray(screen_buf), (w, h), "RGB"
            )
            if (w, h) != display_size:
                frame_surf = pg.transform.scale(frame_surf, display_size)
            pg_screen.blit(frame_surf, (0, 0))
            pg.display.flip()
            if step % 5 == 0:
                pg.display.set_caption(
                    f"THE DOOM LAB — Replay ({w}x{h}, 35 FPS) | "
                    f"Tic {last_tic} | HP {int(last_hp)} | Ammo {int(game_vars[1])}"
                )
            pacer.wait()

            game.advance_action()
            step += 1

        outcome = classify_episode_outcome(game, episode_timeout, interrupted=user_closed)
        ep_tics = int(game.get_episode_time())
        if ep_tics <= 0 and last_tic > 0:
            ep_tics = last_tic
        final_hp = 0.0 if outcome == "death" else last_hp
        print(
            f"Replay finished after {step} frames ({ep_tics} tics, outcome: {outcome}, hp: {final_hp:.1f})."
        )
    except KeyboardInterrupt:
        print("\nStopped replay.")
    finally:
        game.close()
        pg.quit()


def run_benchmark(
    n_episodes,
    base_seed=1000,
    wad_path="freedoom2.wad",
    map_name="map01",
    skill=2,
    resolution="160x120",
    window_visible=False,
    frame_skip=1,
    max_steps=0,
    episode_timeout=10500,
    save_map=None,
    exit_goal=None,
    route_path=None,
    smooth=False,
    max_turn_deg=12.0,
    results_csv=None,
):
    """Run N seeded episodes and report completion rate, tics, deaths, HP, kills, damage, explored cells, latency, and failures."""
    validate_positive_int(n_episodes, "--benchmark N", minimum=1)
    validate_positive_int(frame_skip, "frame_skip", minimum=1)
    validate_skill(skill)

    print(f"Active skill: {format_skill_label(skill)}")
    route_waypoints, route_meta = _configure_navigation_mode(
        route_path, exit_goal, smooth, max_turn_deg
    )
    if route_meta:
        for d_idx, dx, dy, dang in route_meta["doors"]:
            print(f"  Door wp[{d_idx:2d}]: ({dx:7.1f}, {dy:7.1f}) ang={dang:5.1f} deg")
        if route_meta["exit"]:
            e_idx, ex, ey, eang = route_meta["exit"]
            print(f"  Exit wp[{e_idx:2d}]: ({ex:7.1f}, {ey:7.1f}) ang={eang:5.1f} deg")

    game = create_agent_game(
        wad_path=wad_path,
        map_name=map_name,
        skill=skill,
        resolution=resolution,
        window_visible=window_visible,
        episode_timeout=episode_timeout,
    )

    results = []
    all_latencies_ms = []
    last_trajectory = []
    last_angle = 0.0
    mode_label = "benchmark_route" if route_path else "benchmark"

    try:
        print(
            f"Benchmark: {n_episodes} seeded episodes (seeds {base_seed}..{base_seed + n_episodes - 1}) "
            f"— Map: {map_name}, Skill: {format_skill_label(skill)}, RenderRes: {resolution}, LogicRes: {LOGIC_WIDTH}x{LOGIC_HEIGHT}, "
            f"FrameSkip: {frame_skip}, Smooth: {smooth}, MaxSteps: {max_steps}, Timeout: {episode_timeout}"
        )
        for ep in range(n_episodes):
            seed = base_seed + ep
            game.set_seed(seed)
            game.new_episode()

            step = 0
            map_reset = False
            stopped_by_max_steps = False
            ep_latencies_ms = []
            trajectory = []
            last_angle = 0.0
            last_hp = 100.0
            last_kills = 0
            last_damage_taken = 0.0
            last_tic = 0

            while not game.is_episode_finished():
                if max_steps > 0 and step >= max_steps:
                    stopped_by_max_steps = True
                    break

                state = game.get_state()
                if state is None:
                    break
                last_tic = int(state.tic)

                screen_buf = state.screen_buffer
                depth_buf = state.depth_buffer
                labels_buf = state.labels_buffer
                game_vars = np.asarray(state.game_variables, dtype=np.float64)
                last_hp = float(game_vars[0])
                if len(game_vars) > 5:
                    last_kills = int(round(float(game_vars[5])))
                if len(game_vars) > 6:
                    last_damage_taken = float(game_vars[6])

                if not map_reset:
                    agent_logic.reset_occupancy_map(float(game_vars[2]), float(game_vars[3]))
                    map_reset = True

                t0 = time.perf_counter()
                logic_screen, logic_depth, logic_labels_buf, logic_labels_meta = (
                    downscale_buffers_for_logic(
                        screen_buf, depth_buf, labels_buf, state.labels
                    )
                )
                agent_logic.update_occupancy_map(
                    logic_depth,
                    logic_labels_buf,
                    logic_labels_meta,
                    game_vars,
                )
                action = agent_logic.decide_action(
                    logic_screen, logic_depth, logic_labels_buf, game_vars, step, logic_labels_meta
                )
                t1 = time.perf_counter()
                ep_latencies_ms.append((t1 - t0) * 1000.0)

                gx, gy = agent_logic.world_to_grid(float(game_vars[2]), float(game_vars[3]))
                trajectory.append((gx, gy))
                last_angle = float(game_vars[4])

                game.make_action(action, frame_skip)
                step += 1

            outcome = classify_episode_outcome(
                game, episode_timeout, stopped_by_max_steps=stopped_by_max_steps
            )
            tics, final_hp, kills, damage_taken = collect_episode_metrics(
                game, outcome, last_tic, last_hp, last_kills, last_damage_taken
            )
            append_result_csv(
                results_csv, mode_label, skill, seed, outcome, tics, final_hp, kills, damage_taken
            )
            stats = agent_logic.get_occupancy_stats()
            rstate = agent_logic.get_route_debug_state() if route_path else None
            ep_failures = rstate["failures"] if rstate else []
            explored = stats["free_cells"] + stats["occupied_cells"]
            mean_lat = float(np.mean(ep_latencies_ms)) if ep_latencies_ms else 0.0
            all_latencies_ms.extend(ep_latencies_ms)
            last_trajectory = trajectory

            results.append(
                {
                    "skill": skill,
                    "seed": seed,
                    "outcome": outcome,
                    "tics": tics,
                    "steps": step,
                    "hp": final_hp,
                    "kills": kills,
                    "damage_taken": damage_taken,
                    "free_cells": stats["free_cells"],
                    "raw_occupied_cells": stats["raw_occupied_cells"],
                    "inflated_cells": stats["inflated_cells"],
                    "explored_cells": explored,
                    "mean_latency_ms": mean_lat,
                    "failures": ep_failures,
                    "final_wp": rstate["wp_index"] if rstate else None,
                }
            )
            fail_str = f" | failures={len(ep_failures)}" if route_path else ""
            print(
                f"  Ep {ep + 1:2d}/{n_episodes} (seed={seed}): outcome={outcome:9s} | "
                f"tics={tics:5d} | hp={final_hp:5.1f} | kills={kills:2d} | dmg={damage_taken:5.1f} | "
                f"explored={explored:4d} (free={stats['free_cells']:4d}, "
                f"raw_occ={stats['raw_occupied_cells']:3d}, inf={stats['inflated_cells']:3d}) | "
                f"latency={mean_lat:.3f} ms/step{fail_str}"
            )
            if ep_failures:
                for fl in ep_failures:
                    print(
                        f"    [fail] step={fl['step']} wp[{fl['wp_idx']}] ({fl['x']}, {fl['y']}) "
                        f"reason={fl['reason']}"
                    )

        if save_map and results:
            pstate = agent_logic.get_planner_debug_state()
            save_nav_debug_png(
                save_map,
                agent_logic.get_nav_grid(),
                last_trajectory,
                last_angle,
                frontiers=pstate["frontiers"],
                goal=pstate["goal"],
                path=pstate["path"],
                route_grid_pts=_route_waypoints_to_grid(route_waypoints),
            )
            print(f"  Saved last episode nav debug PNG to: {save_map}")

    except KeyboardInterrupt:
        print("\nBenchmark interrupted.")
    finally:
        game.close()

    if not results:
        return

    summary = summarize_benchmark_results(
        results, all_latencies_ms, skill, base_seed, route_meta=route_meta, results_csv=results_csv
    )
    n = summary["episodes"]
    print("\n=== Benchmark Summary ===")
    print(f"  Skill:           {summary['skill_label']}")
    print(f"  Episodes:        {n} (seeds {summary['base_seed']}..{summary['end_seed']})")
    print(f"  Completion rate: {summary['exits']}/{n} ({summary['completion_pct']:.1f}%)")
    print(f"  Deaths:          {summary['deaths']}/{n} ({100.0 * summary['deaths'] / n:.1f}%)")
    print(f"  Timeouts/Cap:    {summary['timeouts']}/{n} ({100.0 * summary['timeouts'] / n:.1f}%)")
    if summary["exits"] > 0:
        ref_str = ""
        if summary["reference_tics"]:
            ref_t = summary["reference_tics"]
            ref_str = f" vs ref {ref_t} ({summary['exit_tics_mean'] - ref_t:+.1f} tics)"
        print(
            f"  Tics to finish:  mean={summary['exit_tics_mean']:.1f}, "
            f"median={summary['exit_tics_median']:.1f}{ref_str} "
            f"(all episodes: mean={summary['all_tics_mean']:.1f}, median={summary['all_tics_median']:.1f})"
        )
    else:
        print(
            f"  Tics to finish:  N/A (0 completions; all episodes: "
            f"mean={summary['all_tics_mean']:.1f}, median={summary['all_tics_median']:.1f})"
        )
    print(
        f"  Final HP:        mean={summary['hp_mean']:.1f} "
        f"(min={summary['hp_min']:.1f}, max={summary['hp_max']:.1f})"
    )
    print(
        f"  Kills:           mean={summary['kills_mean']:.1f} "
        f"(min={summary['kills_min']}, max={summary['kills_max']})"
    )
    print(
        f"  Damage taken:    mean={summary['dmg_mean']:.1f} "
        f"(min={summary['dmg_min']:.1f}, max={summary['dmg_max']:.1f})"
    )
    print(
        f"  Explored cells:  mean={summary['explored_mean']:.1f} "
        f"(min={summary['explored_min']}, max={summary['explored_max']}) | "
        f"free mean={summary['free_mean']:.1f} "
        f"(min={summary['free_min']}, max={summary['free_max']})"
    )
    if summary["latency"] is not None:
        lat = summary["latency"]
        print(
            f"  Step latency:    mean={lat['mean_ms']:.3f} ms, median={lat['median_ms']:.3f} ms, "
            f"p95={lat['p95_ms']:.3f} ms ({lat['steps']} steps)"
        )
    if route_path:
        print(f"  Failure points:  {summary['failure_points']} logged across {n} episodes")
    if results_csv:
        print(f"  Results CSV:     {results_csv}")


def run_manual(
    wad_path="freedoom2.wad",
    map_name="map01",
    skill=2,
    episodes=1,
    resolution="800x600",
    episode_timeout=10500,
    log_csv=None,
    seed=None,
    results_csv=None,
):
    print(f"Active skill: {format_skill_label(skill)}")
    game = create_manual_game(
        wad_path=wad_path,
        map_name=map_name,
        skill=skill,
        resolution=resolution,
        episode_timeout=episode_timeout,
    )

    csv_file = None
    csv_writer = None
    if log_csv:
        parent = os.path.dirname(os.path.abspath(log_csv))
        if parent:
            os.makedirs(parent, exist_ok=True)
        csv_file = open(log_csv, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["episode", "tic", "pos_x", "pos_y", "angle", "use_pressed", "outcome"])

    try:
        for ep in range(episodes):
            ep_seed = (seed + ep) if seed is not None else None
            if ep_seed is not None:
                game.set_seed(ep_seed)
            seed_str = f", Seed: {ep_seed}" if ep_seed is not None else ""
            print(
                f"Manual episode {ep + 1}/{episodes} — Map: {map_name}, "
                f"Skill: {format_skill_label(skill)}{seed_str}"
            )
            game.new_episode()
            ep_rows = []
            last_logged_tic = -1
            last_tic = 0
            last_hp = 100.0
            last_kills = 0
            last_damage_taken = 0.0
            interrupted = False

            try:
                while not game.is_episode_finished():
                    game.advance_action()
                    state = game.get_state()
                    if state is not None:
                        last_tic = int(state.tic)
                        gv = state.game_variables
                        if gv is not None and len(gv) > 0:
                            last_hp = float(gv[0])
                            if len(gv) > 5:
                                last_kills = int(round(float(gv[5])))
                            if len(gv) > 6:
                                last_damage_taken = float(gv[6])
                        if csv_writer is not None and state.tic != last_logged_tic:
                            last_act = game.get_last_action()
                            use_pressed = (
                                1
                                if (
                                    last_act is not None
                                    and len(last_act) > USE_BUTTON_INDEX
                                    and last_act[USE_BUTTON_INDEX]
                                )
                                else 0
                            )
                            ep_rows.append(
                                [
                                    ep + 1,
                                    int(state.tic),
                                    f"{float(gv[2]):.3f}",
                                    f"{float(gv[3]):.3f}",
                                    f"{float(gv[4]):.3f}",
                                    use_pressed,
                                ]
                            )
                            last_logged_tic = state.tic
                    time.sleep(0.01)
            except KeyboardInterrupt:
                interrupted = True
                print("\nStopped manual play.")

            outcome = classify_episode_outcome(game, episode_timeout, interrupted=interrupted)
            ep_tics, final_hp, kills, damage_taken = collect_episode_metrics(
                game, outcome, last_tic, last_hp, last_kills, last_damage_taken
            )
            append_result_csv(
                results_csv, "manual", skill, ep_seed, outcome, ep_tics, final_hp, kills, damage_taken
            )
            if csv_writer is not None:
                if ep_rows:
                    for row in ep_rows:
                        csv_writer.writerow(row + [outcome])
                else:
                    csv_writer.writerow([ep + 1, ep_tics, "", "", "", 0, outcome])
                csv_file.flush()

            print(
                f"Episode {ep + 1} finished (skill: {skill}, outcome: {outcome}, tics: {ep_tics}, "
                f"hp: {final_hp:.1f}, kills: {kills}, dmg_taken: {damage_taken:.1f}). "
                f"Total reward: {game.get_total_reward()}"
            )
            if results_csv:
                print(f"  Logged episode metrics to: {results_csv}")
            if interrupted:
                break
    finally:
        if csv_file is not None:
            csv_file.close()
            print(f"Saved manual telemetry CSV to: {log_csv}")
        game.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="ViZDoom Freedoom2 AI Agent & Manual Runner")
    parser.add_argument("--manual", action="store_true", help="Run in manual human-play mode")
    parser.add_argument(
        "--log-csv",
        default=None,
        help="In --manual mode, log per-tic position, angle, tic, USE presses, and outcome to CSV",
    )
    parser.add_argument(
        "--results-csv",
        default=None,
        metavar="PATH",
        help="Append episode summary metrics (mode, skill, seed, outcome, tics, hp, kills, damage_taken) to CSV (works for --manual, agent, --route, --watch, --benchmark)",
    )
    parser.add_argument(
        "--benchmark",
        type=int,
        default=0,
        metavar="N",
        help="Run N seeded episodes and print benchmark summary metrics",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Episode seed (defaults to 1000 in --benchmark mode; optional in normal/--watch mode)",
    )
    parser.add_argument(
        "--save-map",
        default=None,
        metavar="PATH",
        help="Save a debug PNG of the nav grid with trajectory and heading (e.g., debug_occupancy_map.png)",
    )
    parser.add_argument(
        "--exit",
        dest="exit_goal",
        nargs=2,
        type=float,
        default=None,
        metavar=("X", "Y"),
        help="Optional world (X, Y) exit switch goal (agent heads for it once a known path exists)",
    )
    parser.add_argument(
        "--route",
        default=None,
        metavar="CSV_PATH",
        help="Follow waypoints and USE actions extracted from a manual telemetry CSV (e.g., run1.csv)",
    )
    parser.add_argument("--wad", default="freedoom2.wad", help="Path to IWAD file")
    parser.add_argument("--map", dest="map_name", default="map01", help="Map name (e.g., map01)")
    parser.add_argument(
        "--skill",
        type=int,
        default=2,
        choices=[1, 2, 3, 4, 5],
        help="Doom skill level (1-5, default: 2)",
    )
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to run")
    parser.add_argument(
        "--res",
        default=None,
        choices=list(RESOLUTIONS.keys()),
        help="Screen resolution (default: 160x120 for agent, 800x600 for manual)",
    )
    parser.add_argument(
        "--visible",
        action="store_true",
        help="Show game window during agent mode (headless by default)",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Real-time watch mode (renders at 800x600 by default, downscales buffers to 160x120 for logic, steady 35 FPS)",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Disable the live telemetry and mini-map overlay in --watch mode",
    )
    parser.add_argument(
        "--smooth",
        action="store_true",
        help="Smooth viewing mode: limit turn per tic (default 12 deg/tic) and disable SR40 strafe-running",
    )
    parser.add_argument(
        "--max-turn",
        type=float,
        default=12.0,
        metavar="DEG",
        help="Max degrees per tic when --smooth is enabled (default: 12.0)",
    )
    parser.add_argument(
        "--record",
        default=None,
        metavar="PATH",
        help="Record ViZDoom episode(s) to a Doom lump file (.lmp) via game.new_episode(PATH)",
    )
    parser.add_argument(
        "--replay",
        default=None,
        metavar="PATH",
        help="Replay a recorded ViZDoom episode (.lmp) at high resolution and steady 35 FPS",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=1,
        help="Number of tics per agent action (default: 1)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Optional max steps per episode (0 = run until episode finished)",
    )
    parser.add_argument(
        "--episode-timeout",
        type=int,
        default=10500,
        help="Episode timeout in tics (default: 10500)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.replay:
        run_replay(
            replay_path=args.replay,
            wad_path=args.wad,
            map_name=args.map_name,
            skill=args.skill,
            resolution=args.res or "800x600",
            episode_timeout=args.episode_timeout,
        )
    elif args.manual:
        run_manual(
            wad_path=args.wad,
            map_name=args.map_name,
            skill=args.skill,
            episodes=args.episodes,
            resolution=args.res or "800x600",
            episode_timeout=args.episode_timeout,
            log_csv=args.log_csv,
            seed=args.seed,
            results_csv=args.results_csv,
        )
    elif args.benchmark > 0:
        run_benchmark(
            n_episodes=args.benchmark,
            base_seed=1000 if args.seed is None else args.seed,
            wad_path=args.wad,
            map_name=args.map_name,
            skill=args.skill,
            resolution=args.res or "160x120",
            window_visible=args.visible,
            frame_skip=args.frame_skip,
            max_steps=args.max_steps,
            episode_timeout=args.episode_timeout,
            save_map=args.save_map,
            exit_goal=args.exit_goal,
            route_path=args.route,
            smooth=args.smooth,
            max_turn_deg=args.max_turn,
            results_csv=args.results_csv,
        )
    else:
        default_res = "800x600" if args.watch else "160x120"
        run_agent(
            wad_path=args.wad,
            map_name=args.map_name,
            skill=args.skill,
            episodes=args.episodes,
            resolution=args.res or default_res,
            window_visible=args.visible,
            frame_skip=1 if args.watch else args.frame_skip,
            max_steps=args.max_steps,
            episode_timeout=args.episode_timeout,
            watch=args.watch,
            save_map=args.save_map,
            exit_goal=args.exit_goal,
            route_path=args.route,
            seed=args.seed,
            smooth=args.smooth,
            max_turn_deg=args.max_turn,
            record_path=args.record,
            results_csv=args.results_csv,
            no_overlay=args.no_overlay,
        )
