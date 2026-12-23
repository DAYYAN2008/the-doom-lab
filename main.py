import argparse
import csv
import math
import os
import struct
import time
import zlib
import numpy as np
import vizdoom as vzd

import agent_logic


USE_BUTTON_INDEX = 7


AGENT_BUTTONS = [
   vzd.Button.MOVE_FORWARD,
   vzd.Button.MOVE_BACKWARD,
   vzd.Button.TURN_LEFT,
   vzd.Button.TURN_RIGHT,
   vzd.Button.MOVE_LEFT,      # Strafe left
   vzd.Button.MOVE_RIGHT,     # Strafe right
   vzd.Button.ATTACK,
   vzd.Button.USE,            # Open doors / press switches
   vzd.Button.SPEED,          # Run / sprint
]

GAME_VARIABLES = [
   vzd.GameVariable.HEALTH,
   vzd.GameVariable.AMMO2,
   vzd.GameVariable.POSITION_X,
   vzd.GameVariable.POSITION_Y,
   vzd.GameVariable.ANGLE,
   vzd.GameVariable.KILLCOUNT,
]

RESOLUTIONS = {
   "160x120": vzd.ScreenResolution.RES_160X120,
   "320x240": vzd.ScreenResolution.RES_320X240,
   "640x480": vzd.ScreenResolution.RES_640X480,
   "800x600": vzd.ScreenResolution.RES_800X600,
}


def resolve_wad_path(wad_path="freedoom2.wad"):
   if os.path.isabs(wad_path) and os.path.exists(wad_path):
      return wad_path
   if os.path.exists(wad_path):
      return os.path.abspath(wad_path)
   bundled = os.path.join(os.path.dirname(vzd.__file__), wad_path)
   if os.path.exists(bundled):
      return bundled
   raise FileNotFoundError(f"Could not find WAD file: {wad_path}")


def create_agent_game(
   wad_path="freedoom2.wad",
   map_name="map01",
   skill=2,
   resolution="160x120",
   window_visible=False,
   episode_timeout=10500,
):
   if not (1 <= skill <= 5):
      raise ValueError("skill must be between 1 and 5")
   if resolution not in RESOLUTIONS:
      raise ValueError(f"Unsupported resolution '{resolution}'. Choose from: {list(RESOLUTIONS)}")

   game = vzd.DoomGame()
   try:
      game.set_doom_game_path(resolve_wad_path(wad_path))
      game.set_doom_map(map_name)
      game.set_doom_skill(skill)

      game.set_mode(vzd.Mode.PLAYER)
      game.set_available_buttons(AGENT_BUTTONS)
      game.set_available_game_variables(GAME_VARIABLES)

      game.set_screen_format(vzd.ScreenFormat.RGB24)
      game.set_screen_resolution(RESOLUTIONS[resolution])
      game.set_depth_buffer_enabled(True)
      game.set_labels_buffer_enabled(True)

      game.set_episode_timeout(episode_timeout)
      game.set_window_visible(window_visible)
      game.set_render_hud(window_visible)
      game.set_render_minimal_hud(False)
      game.init()
      return game
   except Exception:
      game.close()
      raise


def _write_png_rgb(filepath, rgb_array):
   """Write an (H, W, 3) uint8 RGB array to a PNG file using only stdlib zlib/struct."""
   h, w, c = rgb_array.shape
   if c != 3 or rgb_array.dtype != np.uint8:
      raise ValueError("rgb_array must have shape (H, W, 3) and dtype uint8")

   # Prepend PNG filter byte (0 = None) to each scanline
   raw_rows = np.concatenate(
      [np.zeros((h, 1), dtype=np.uint8), np.ascontiguousarray(rgb_array).reshape(h, w * 3)],
      axis=1,
   )
   compressed = zlib.compress(raw_rows.tobytes(), level=6)

   def _chunk(tag, data):
      crc = zlib.crc32(tag + data) & 0xFFFFFFFF
      return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

   ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
   png_bytes = (
      b"\x89PNG\r\n\x1a\n"
      + _chunk(b"IHDR", ihdr)
      + _chunk(b"IDAT", compressed)
      + _chunk(b"IEND", b"")
   )
   parent = os.path.dirname(os.path.abspath(filepath))
   if parent:
      os.makedirs(parent, exist_ok=True)
   with open(filepath, "wb") as f:
      f.write(png_bytes)


def _draw_line(img, x0, y0, x1, y1, color, thickness=1):
   """Draw an integer Bresenham line on an (H, W, 3) RGB image."""
   h, w, _ = img.shape
   dx = abs(x1 - x0)
   dy = -abs(y1 - y0)
   sx = 1 if x0 < x1 else -1
   sy = 1 if y0 < y1 else -1
   err = dx + dy
   cx, cy = x0, y0
   r = max(0, thickness // 2)
   while True:
      y_lo, y_hi = max(0, cy - r), min(h, cy + r + 1)
      x_lo, x_hi = max(0, cx - r), min(w, cx + r + 1)
      if y_lo < y_hi and x_lo < x_hi:
         img[y_lo:y_hi, x_lo:x_hi] = color
      if cx == x1 and cy == y1:
         break
      e2 = 2 * err
      if e2 >= dy:
         err += dy
         cx += sx
      if e2 <= dx:
         err += dx
         cy += sy


def _draw_disc(img, cx, cy, radius, color):
   """Draw a filled circle on an (H, W, 3) RGB image."""
   h, w, _ = img.shape
   r2 = radius * radius
   for dy in range(-radius, radius + 1):
      py = cy + dy
      if 0 <= py < h:
         for dx in range(-radius, radius + 1):
            px = cx + dx
            if 0 <= px < w and (dx * dx + dy * dy) <= r2:
               img[py, px] = color


def save_nav_debug_png(
   filepath,
   nav_grid,
   trajectory_grid_pts,
   heading_deg,
   frontiers=None,
   goal=None,
   path=None,
   scale=3,
):
   """Save a PNG of nav_grid with obstacles, frontiers, goal, path, trajectory, and heading.

   Colors:
     - Unknown (0):       mid-gray   (120, 124, 130)
     - Free (1):          white      (245, 245, 245)
     - Raw occupied (2):  black      (15, 15, 20)
     - Inflated (3):      orange     (245, 160, 30)
     - Frontiers:         cyan       (0, 215, 235)
     - Planned A* path:   magenta    (210, 40, 220)
     - Current goal:      yellow     (255, 225, 0)
     - Trajectory:        blue       (30, 110, 255)
     - Start position:    green      (30, 200, 70)
     - Current position:  red        (235, 35, 55) + heading arrow
   """
   grid_h, grid_w = nav_grid.shape
   palette = np.array(
      [
         [120, 124, 130],  # 0: NAV_UNKNOWN
         [245, 245, 245],  # 1: NAV_FREE
         [15, 15, 20],     # 2: NAV_OCCUPIED (raw wall)
         [245, 160, 30],   # 3: NAV_INFLATED (C-space inflation)
      ],
      dtype=np.uint8,
   )
   clipped = np.clip(nav_grid, 0, len(palette) - 1)
   # Flip vertically so +Y (North / 90 deg) points UP in image space
   base_rgb = palette[clipped[::-1, :]]
   if scale > 1:
      img = np.repeat(np.repeat(base_rgb, scale, axis=0), scale, axis=1)
   else:
      img = base_rgb.copy()

   def _to_img_xy(gx, gy):
      ix = int(gx * scale + scale // 2)
      iy = int((grid_h - 1 - gy) * scale + scale // 2)
      return ix, iy

   # Draw frontier cells (cyan)
   if frontiers:
      for fgx, fgy in frontiers:
         if 0 <= fgx < grid_w and 0 <= fgy < grid_h:
            y0 = (grid_h - 1 - fgy) * scale
            x0 = fgx * scale
            img[y0 : y0 + scale, x0 : x0 + scale] = (0, 215, 235)

   if trajectory_grid_pts:
      pts = [_to_img_xy(gx, gy) for gx, gy in trajectory_grid_pts]
      for i in range(1, len(pts)):
         if pts[i] != pts[i - 1]:
            _draw_line(img, pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1], (30, 110, 255), thickness=max(1, scale // 2))

   # Draw planned A* path (magenta)
   if path and len(path) >= 2:
      p_pts = [_to_img_xy(gx, gy) for gx, gy in path]
      for i in range(1, len(p_pts)):
         _draw_line(img, p_pts[i - 1][0], p_pts[i - 1][1], p_pts[i][0], p_pts[i][1], (210, 40, 220), thickness=max(1, scale // 2))

   # Draw current goal (yellow disc with dark outline)
   if goal is not None:
      gx_g, gy_g = goal
      if 0 <= gx_g < grid_w and 0 <= gy_g < grid_h:
         ix_g, iy_g = _to_img_xy(gx_g, gy_g)
         _draw_disc(img, ix_g, iy_g, max(3, scale + 1), (20, 20, 20))
         _draw_disc(img, ix_g, iy_g, max(2, scale), (255, 225, 0))

   if trajectory_grid_pts:
      pts = [_to_img_xy(gx, gy) for gx, gy in trajectory_grid_pts]
      # Start marker (green)
      sx, sy = pts[0]
      _draw_disc(img, sx, sy, max(2, scale), (30, 200, 70))

      # Final/current position marker (red) + heading arrow
      ex, ey = pts[-1]
      _draw_disc(img, ex, ey, max(2, scale), (235, 35, 55))

      rad = math.radians(heading_deg)
      arrow_len = max(8, scale * 5)
      ax = int(round(ex + math.cos(rad) * arrow_len))
      ay = int(round(ey - math.sin(rad) * arrow_len))  # minus because image Y is flipped
      _draw_line(img, ex, ey, ax, ay, (235, 35, 55), thickness=max(1, scale // 2))

      # Arrowhead wings
      wing_len = max(4, scale * 2)
      for delta_deg in (150.0, -150.0):
         wrad = math.radians(heading_deg + delta_deg)
         wx = int(round(ax + math.cos(wrad) * wing_len))
         wy = int(round(ay - math.sin(wrad) * wing_len))
         _draw_line(img, ax, ay, wx, wy, (235, 35, 55), thickness=1)

   _write_png_rgb(filepath, img)


def classify_episode_outcome(game, episode_timeout, stopped_by_max_steps=False, interrupted=False):
   """Classify how an episode ended: exit, death, timeout, max_steps, or interrupted."""
   if interrupted:
      return "interrupted"
   if game.is_player_dead():
      return "death"
   if stopped_by_max_steps and not game.is_episode_finished():
      return "max_steps"
   if episode_timeout > 0 and game.get_episode_time() >= episode_timeout:
      return "timeout"
   if game.is_episode_finished():
      return "exit"
   return "timeout"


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
):
   if frame_skip < 1:
      raise ValueError("frame_skip must be >= 1")

   if exit_goal is not None:
      agent_logic.set_exit_goal(float(exit_goal[0]), float(exit_goal[1]))
   else:
      agent_logic.clear_exit_goal()

   if watch:
      window_visible = True
      resolution = "800x600"
      frame_skip = 1

   game = create_agent_game(
      wad_path=wad_path,
      map_name=map_name,
      skill=skill,
      resolution=resolution,
      window_visible=window_visible,
      episode_timeout=episode_timeout,
   )
   try:
      for ep in range(episodes):
         print(
            f"Agent episode {ep + 1}/{episodes} — Map: {map_name}, Skill: {skill}, "
            f"Res: {resolution}, Visible: {window_visible}, FrameSkip: {frame_skip}, Watch: {watch}"
         )
         game.new_episode()
         step = 0
         total_reward = 0.0
         map_reset = False
         trajectory = []
         last_angle = 0.0
         stopped_by_max_steps = False

         while not game.is_episode_finished():
            if max_steps > 0 and step >= max_steps:
               stopped_by_max_steps = True
               break

            state = game.get_state()
            if state is None:
               break

            screen_buf = state.screen_buffer
            depth_buf = state.depth_buffer
            labels_buf = state.labels_buffer
            game_vars = np.asarray(state.game_variables, dtype=np.float64)

            if screen_buf is None or depth_buf is None or labels_buf is None:
               raise RuntimeError("Expected screen, depth, and labels buffers to be populated")

            if not map_reset:
               agent_logic.reset_occupancy_map(float(game_vars[2]), float(game_vars[3]))
               map_reset = True

            agent_logic.update_occupancy_map(
               np.ascontiguousarray(depth_buf),
               np.ascontiguousarray(labels_buf),
               state.labels,
               game_vars,
            )

            gx, gy = agent_logic.world_to_grid(float(game_vars[2]), float(game_vars[3]))
            trajectory.append((gx, gy))
            last_angle = float(game_vars[4])

            if step == 0:
               print(
                  f"  Initial obs — screen: {screen_buf.shape} {screen_buf.dtype}, "
                  f"depth: {depth_buf.shape} {depth_buf.dtype}, "
                  f"labels: {labels_buf.shape} {labels_buf.dtype}, "
                  f"game_vars: {game_vars.tolist()}"
               )

            action = agent_logic.decide_action(
               screen_buf, depth_buf, labels_buf, game_vars, step, state.labels
            )
            if len(action) != len(AGENT_BUTTONS):
               raise ValueError(
                  f"Action length mismatch: got {len(action)}, expected {len(AGENT_BUTTONS)}"
               )

            total_reward += game.make_action(action, frame_skip)
            if watch:
               time.sleep(1.0 / 35.0)
            step += 1

         stats = agent_logic.get_occupancy_stats()
         outcome = classify_episode_outcome(
            game, episode_timeout, stopped_by_max_steps=stopped_by_max_steps
         )
         print(
            f"Episode {ep + 1} finished after {step} steps ({game.get_episode_time()} tics, outcome: {outcome}). "
            f"Total reward: {total_reward:.2f} (engine total: {game.get_total_reward():.2f}) | "
            f"Map coverage — free: {stats['free_cells']}, raw_occ: {stats['raw_occupied_cells']}, "
            f"inflated: {stats['inflated_cells']}, unknown: {stats['unknown_cells']}"
         )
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
            )
            print(f"  Saved nav debug PNG to: {save_map}")
   except KeyboardInterrupt:
      print("\nStopped agent run.")
   finally:
      game.close()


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
):
   """Run N seeded episodes and report completion rate, tics, deaths, explored cells, and latency."""
   if n_episodes < 1:
      raise ValueError("--benchmark N must be >= 1")
   if frame_skip < 1:
      raise ValueError("frame_skip must be >= 1")

   if exit_goal is not None:
      agent_logic.set_exit_goal(float(exit_goal[0]), float(exit_goal[1]))
   else:
      agent_logic.clear_exit_goal()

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

   try:
      print(
         f"Benchmark: {n_episodes} seeded episodes (seeds {base_seed}..{base_seed + n_episodes - 1}) "
         f"— Map: {map_name}, Skill: {skill}, Res: {resolution}, FrameSkip: {frame_skip}, "
         f"MaxSteps: {max_steps}, Timeout: {episode_timeout}"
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

         while not game.is_episode_finished():
            if max_steps > 0 and step >= max_steps:
               stopped_by_max_steps = True
               break

            state = game.get_state()
            if state is None:
               break

            screen_buf = state.screen_buffer
            depth_buf = state.depth_buffer
            labels_buf = state.labels_buffer
            game_vars = np.asarray(state.game_variables, dtype=np.float64)

            if not map_reset:
               agent_logic.reset_occupancy_map(float(game_vars[2]), float(game_vars[3]))
               map_reset = True

            t0 = time.perf_counter()
            agent_logic.update_occupancy_map(
               np.ascontiguousarray(depth_buf),
               np.ascontiguousarray(labels_buf),
               state.labels,
               game_vars,
            )
            action = agent_logic.decide_action(
               screen_buf, depth_buf, labels_buf, game_vars, step, state.labels
            )
            t1 = time.perf_counter()
            ep_latencies_ms.append((t1 - t0) * 1000.0)

            gx, gy = agent_logic.world_to_grid(float(game_vars[2]), float(game_vars[3]))
            trajectory.append((gx, gy))
            last_angle = float(game_vars[4])

            game.make_action(action, frame_skip)
            step += 1

         tics = int(game.get_episode_time())
         outcome = classify_episode_outcome(
            game, episode_timeout, stopped_by_max_steps=stopped_by_max_steps
         )
         stats = agent_logic.get_occupancy_stats()
         explored = stats["free_cells"] + stats["occupied_cells"]
         mean_lat = float(np.mean(ep_latencies_ms)) if ep_latencies_ms else 0.0
         all_latencies_ms.extend(ep_latencies_ms)
         last_trajectory = trajectory

         results.append(
            {
               "seed": seed,
               "outcome": outcome,
               "tics": tics,
               "steps": step,
               "free_cells": stats["free_cells"],
               "raw_occupied_cells": stats["raw_occupied_cells"],
               "inflated_cells": stats["inflated_cells"],
               "explored_cells": explored,
               "mean_latency_ms": mean_lat,
            }
         )
         print(
            f"  Ep {ep + 1:2d}/{n_episodes} (seed={seed}): outcome={outcome:9s} | "
            f"tics={tics:5d} | explored={explored:4d} (free={stats['free_cells']:4d}, "
            f"raw_occ={stats['raw_occupied_cells']:3d}, inf={stats['inflated_cells']:3d}) | "
            f"latency={mean_lat:.3f} ms/step"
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
         )
         print(f"  Saved last episode nav debug PNG to: {save_map}")

   except KeyboardInterrupt:
      print("\nBenchmark interrupted.")
   finally:
      game.close()

   if not results:
      return

   n = len(results)
   exits = [r for r in results if r["outcome"] == "exit"]
   deaths = [r for r in results if r["outcome"] == "death"]
   timeouts = [r for r in results if r["outcome"] in ("timeout", "max_steps")]
   all_tics = [r["tics"] for r in results]
   all_explored = [r["explored_cells"] for r in results]
   all_free = [r["free_cells"] for r in results]

   print("\n=== Benchmark Summary ===")
   print(f"  Episodes:        {n} (seeds {base_seed}..{base_seed + n - 1})")
   print(f"  Completion rate: {len(exits)}/{n} ({100.0 * len(exits) / n:.1f}%)")
   print(f"  Deaths:          {len(deaths)}/{n} ({100.0 * len(deaths) / n:.1f}%)")
   print(f"  Timeouts/Cap:    {len(timeouts)}/{n} ({100.0 * len(timeouts) / n:.1f}%)")
   if exits:
      exit_tics = [r["tics"] for r in exits]
      print(
         f"  Tics to finish:  mean={np.mean(exit_tics):.1f}, median={np.median(exit_tics):.1f} "
         f"(all episodes: mean={np.mean(all_tics):.1f}, median={np.median(all_tics):.1f})"
      )
   else:
      print(
         f"  Tics to finish:  N/A (0 completions; all episodes: "
         f"mean={np.mean(all_tics):.1f}, median={np.median(all_tics):.1f})"
      )
   print(
      f"  Explored cells:  mean={np.mean(all_explored):.1f} (min={min(all_explored)}, max={max(all_explored)}) | "
      f"free mean={np.mean(all_free):.1f} (min={min(all_free)}, max={max(all_free)})"
   )
   if all_latencies_ms:
      lat_arr = np.asarray(all_latencies_ms, dtype=np.float64)
      print(
         f"  Step latency:    mean={lat_arr.mean():.3f} ms, median={np.median(lat_arr):.3f} ms, "
         f"p95={np.percentile(lat_arr, 95):.3f} ms ({len(lat_arr)} steps)"
      )


def create_manual_game(
   wad_path="freedoom2.wad",
   map_name="map01",
   skill=2,
   resolution="800x600",
   episode_timeout=10500,
):
   if not (1 <= skill <= 5):
      raise ValueError("skill must be between 1 and 5")
   if resolution not in RESOLUTIONS:
      raise ValueError(f"Unsupported resolution '{resolution}'. Choose from: {list(RESOLUTIONS)}")

   game = vzd.DoomGame()
   try:
      game.set_doom_game_path(resolve_wad_path(wad_path))
      game.set_doom_map(map_name)
      game.set_doom_skill(skill)

      # Real-time human play mode (ASYNC_PLAYER ignores keyboard/mouse input)
      game.set_mode(vzd.Mode.ASYNC_SPECTATOR)
      game.add_game_args("+use_mouse 1 +freelook 1")

      # Keyboard + mouse buttons
      game.set_available_buttons(
         AGENT_BUTTONS
         + [
            vzd.Button.TURN_LEFT_RIGHT_DELTA,  # Horizontal mouse turning
            vzd.Button.LOOK_UP_DOWN_DELTA,     # Vertical mouse look (ZDoom/Freedoom)
            vzd.Button.JUMP,
         ]
      )
      game.set_available_game_variables(GAME_VARIABLES)

      game.set_screen_format(vzd.ScreenFormat.RGB24)
      game.set_screen_resolution(RESOLUTIONS[resolution])
      game.set_episode_timeout(episode_timeout)  # ~5 minutes at 35 tics/sec
      game.set_window_visible(True)
      game.set_render_hud(True)
      game.set_render_minimal_hud(False)
      game.init()
      return game
   except Exception:
      game.close()
      raise


def run_manual(
   wad_path="freedoom2.wad",
   map_name="map01",
   skill=2,
   episodes=1,
   resolution="800x600",
   episode_timeout=10500,
   log_csv=None,
):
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
         print(f"Manual episode {ep + 1}/{episodes} — Map: {map_name}, Skill: {skill}")
         game.new_episode()
         ep_rows = []
         last_logged_tic = -1
         interrupted = False

         try:
            while not game.is_episode_finished():
               # Advances simulation while capturing your keyboard & mouse input
               game.advance_action()
               if csv_writer is not None:
                  state = game.get_state()
                  if state is not None and state.tic != last_logged_tic:
                     gv = state.game_variables
                     last_act = game.get_last_action()
                     use_pressed = (
                        1 if (last_act is not None and len(last_act) > USE_BUTTON_INDEX and last_act[USE_BUTTON_INDEX])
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
         if csv_writer is not None:
            if ep_rows:
               for row in ep_rows:
                  csv_writer.writerow(row + [outcome])
            else:
               csv_writer.writerow([ep + 1, int(game.get_episode_time()), "", "", "", 0, outcome])
            csv_file.flush()

         print(
            f"Episode {ep + 1} finished (outcome: {outcome}, tics: {game.get_episode_time()}). "
            f"Total reward: {game.get_total_reward()}"
         )
         if interrupted:
            break
   finally:
      if csv_file is not None:
         csv_file.close()
         print(f"Saved manual telemetry CSV to: {log_csv}")
      game.close()


def parse_args():
   parser = argparse.ArgumentParser(description="ViZDoom Freedoom2 AI Agent & Manual Runner")
   parser.add_argument("--manual", action="store_true", help="Run in manual human-play mode")
   parser.add_argument(
      "--log-csv",
      default=None,
      help="In --manual mode, log position, angle, tic, USE presses, and outcome to CSV",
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
      default=1000,
      help="Base seed for --benchmark mode (default: 1000)",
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
   parser.add_argument("--wad", default="freedoom2.wad", help="Path to IWAD file")
   parser.add_argument("--map", dest="map_name", default="map01", help="Map name (e.g., map01)")
   parser.add_argument("--skill", type=int, default=2, help="Doom skill level (1-5)")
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
      help="Real-time watch mode (800x600 visible, frame_skip=1, ~35 FPS)",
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
   return parser.parse_args()


if __name__ == "__main__":
   args = parse_args()
   if args.manual:
      run_manual(
         wad_path=args.wad,
         map_name=args.map_name,
         skill=args.skill,
         episodes=args.episodes,
         resolution=args.res or "800x600",
         episode_timeout=args.episode_timeout,
         log_csv=args.log_csv,
      )
   elif args.benchmark > 0:
      run_benchmark(
         n_episodes=args.benchmark,
         base_seed=args.seed,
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
      )
   else:
      run_agent(
         wad_path=args.wad,
         map_name=args.map_name,
         skill=args.skill,
         episodes=args.episodes,
         resolution="800x600" if args.watch else (args.res or "160x120"),
         window_visible=True if args.watch else args.visible,
         frame_skip=1 if args.watch else args.frame_skip,
         max_steps=args.max_steps,
         episode_timeout=args.episode_timeout,
         watch=args.watch,
         save_map=args.save_map,
         exit_goal=args.exit_goal,
      )
