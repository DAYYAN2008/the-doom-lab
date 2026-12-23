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
ROUTE_WP_MOVE = 0
ROUTE_WP_DOOR = 1
ROUTE_WP_EXIT = 2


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
   vzd.Button.TURN_LEFT_RIGHT_DELTA,  # Precise continuous horizontal turning (deg; +right, -left)
]

GAME_VARIABLES = [
   vzd.GameVariable.HEALTH,
   vzd.GameVariable.AMMO2,
   vzd.GameVariable.POSITION_X,
   vzd.GameVariable.POSITION_Y,
   vzd.GameVariable.ANGLE,
   vzd.GameVariable.KILLCOUNT,
   vzd.GameVariable.DAMAGE_TAKEN,
]

SKILL_NAMES = {
   1: "I'm Too Young To Die",
   2: "Hey, Not Too Rough",
   3: "Hurt Me Plenty",
   4: "Ultra-Violence",
   5: "Nightmare!",
}

RESULTS_CSV_HEADER = [
   "mode",
   "skill",
   "seed",
   "outcome",
   "tics",
   "hp",
   "kills",
   "damage_taken",
]

RESOLUTIONS = {
   "160x120": vzd.ScreenResolution.RES_160X120,
   "320x240": vzd.ScreenResolution.RES_320X240,
   "640x480": vzd.ScreenResolution.RES_640X480,
   "800x600": vzd.ScreenResolution.RES_800X600,
}

LOGIC_WIDTH = 160
LOGIC_HEIGHT = 120
DOOM_TIC_FPS = 35.0


class _ScaledLabel:
   """Lightweight proxy scaling label bounding boxes from render res to agent logic res."""

   __slots__ = (
      "value",
      "x",
      "y",
      "width",
      "height",
      "object_id",
      "object_name",
      "object_position_x",
      "object_position_y",
   )

   def __init__(self, lbl, scale_x, scale_y):
      self.value = lbl.value
      self.x = int(round(lbl.x * scale_x))
      self.y = int(round(lbl.y * scale_y))
      self.width = max(1, int(round(lbl.width * scale_x))) if lbl.width > 0 else 0
      self.height = max(1, int(round(lbl.height * scale_y))) if lbl.height > 0 else 0
      self.object_id = lbl.object_id
      self.object_name = lbl.object_name
      self.object_position_x = lbl.object_position_x
      self.object_position_y = lbl.object_position_y


def downscale_buffers_for_logic(
   screen_buf,
   depth_buf,
   labels_buf,
   labels_meta,
   logic_w=LOGIC_WIDTH,
   logic_h=LOGIC_HEIGHT,
):
   """Downscale rendered buffers and label bboxes to (logic_h, logic_w) for agent logic.

   Uses center-pixel integer striding for exact multiples (e.g. 800x600 -> 160x120 is 5x)
   so depth edges and integer label IDs are never corrupted by interpolation.
   """
   h, w = depth_buf.shape[:2]
   if h == logic_h and w == logic_w:
      return (
         np.ascontiguousarray(screen_buf),
         np.ascontiguousarray(depth_buf),
         np.ascontiguousarray(labels_buf),
         labels_meta,
      )

   if h % logic_h == 0 and w % logic_w == 0:
      sy = h // logic_h
      sx = w // logic_w
      oy = sy // 2
      ox = sx // 2
      screen_ds = np.ascontiguousarray(screen_buf[oy::sy, ox::sx])
      depth_ds = np.ascontiguousarray(depth_buf[oy::sy, ox::sx])
      labels_ds = np.ascontiguousarray(labels_buf[oy::sy, ox::sx])
   else:
      ys = np.linspace(0, h - 1, logic_h).astype(np.intp)
      xs = np.linspace(0, w - 1, logic_w).astype(np.intp)
      grid_idx = np.ix_(ys, xs)
      screen_ds = np.ascontiguousarray(screen_buf[grid_idx])
      depth_ds = np.ascontiguousarray(depth_buf[grid_idx])
      labels_ds = np.ascontiguousarray(labels_buf[grid_idx])

   if labels_meta:
      scale_x = float(logic_w) / float(w)
      scale_y = float(logic_h) / float(h)
      scaled_labels = [_ScaledLabel(lbl, scale_x, scale_y) for lbl in labels_meta]
   else:
      scaled_labels = labels_meta

   return screen_ds, depth_ds, labels_ds, scaled_labels


class _FramePacer:
   """Drift-free monotonic frame pacer targeting steady 35 FPS (28.571 ms/frame)."""

   def __init__(self, fps=DOOM_TIC_FPS):
      self.period = 1.0 / float(fps)
      self.next_deadline = None

   def reset(self):
      self.next_deadline = None

   def wait(self):
      now = time.perf_counter()
      if self.next_deadline is None:
         self.next_deadline = now + self.period
         return
      rem = self.next_deadline - now
      if rem > 0.0025:
         time.sleep(rem - 0.0018)
      while time.perf_counter() < self.next_deadline:
         pass
      now = time.perf_counter()
      # If stalled (e.g. window drag), resync rather than bursting catch-up frames
      if now - self.next_deadline > self.period * 2.0:
         self.next_deadline = now + self.period
      else:
         self.next_deadline += self.period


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


def _rdp_simplify(pts, eps):
   """Ramer-Douglas-Peucker simplification keeping all segments within eps units of trail."""
   if len(pts) <= 2:
      return list(pts)
   x0, y0 = pts[0]
   x1, y1 = pts[-1]
   dx = x1 - x0
   dy = y1 - y0
   l2 = dx * dx + dy * dy
   max_d = -1.0
   split_idx = 0
   for i in range(1, len(pts) - 1):
      px, py = pts[i]
      if l2 < 1e-9:
         d = math.hypot(px - x0, py - y0)
      else:
         t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
         d = math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))
      if d > max_d:
         max_d = d
         split_idx = i
   if max_d > eps:
      left = _rdp_simplify(pts[: split_idx + 1], eps)
      right = _rdp_simplify(pts[split_idx:], eps)
      return left[:-1] + right
   return [pts[0], pts[-1]]


def _shortcut_self_loops(pts, tol):
   """Remove backtracking self-loops where the trail returns within tol units of itself."""
   if len(pts) <= 2:
      return list(pts)
   out = [pts[0]]
   i = 0
   n = len(pts)
   while i < n - 1:
      best_j = i + 1
      xi, yi = pts[i]
      for j in range(n - 1, i + 1, -1):
         if math.hypot(pts[j][0] - xi, pts[j][1] - yi) <= tol:
            best_j = j
            break
      i = best_j
      out.append(pts[i])
   return out


def load_route_from_csv(csv_path, use_merge_dist=96.0, loop_tol=16.0, rdp_eps=8.0):
   """Extract simplified waypoints and merged USE actions (pos, angle) from a manual telemetry CSV.

   Returns (waypoints, meta) where each waypoint is (x, y, action_type, use_angle):
     - action_type 0 (ROUTE_WP_MOVE): normal waypoint
     - action_type 1 (ROUTE_WP_DOOR): required door USE action
     - action_type 2 (ROUTE_WP_EXIT): exit switch USE action
   """
   by_ep = {}
   ep_outcome = {}
   with open(csv_path, "r", newline="", encoding="utf-8") as f:
      for row in csv.DictReader(f):
         if not row.get("pos_x") or not row.get("pos_y"):
            continue
         ep = int(row.get("episode", 1))
         by_ep.setdefault(ep, []).append(
            (
               int(row["tic"]),
               float(row["pos_x"]),
               float(row["pos_y"]),
               float(row["angle"]),
               int(row.get("use_pressed", 0)),
            )
         )
         ep_outcome[ep] = (row.get("outcome") or "").strip().lower()

   if not by_ep:
      raise ValueError(f"No valid trajectory rows found in {csv_path}")

   chosen_ep = next((ep for ep, out in ep_outcome.items() if out == "exit"), sorted(by_ep)[0])
   rows = by_ep[chosen_ep]
   outcome = ep_outcome.get(chosen_ep, "")

   # Compute cumulative trail distance for clustering USE presses safely
   cum_dist = [0.0] * len(rows)
   for i in range(1, len(rows)):
      cum_dist[i] = cum_dist[i - 1] + math.hypot(
         rows[i][1] - rows[i - 1][1], rows[i][2] - rows[i - 1][2]
      )

   # Merge repeated USE presses at the same door (keeping the final press where the door opened)
   use_rows = [i for i, r in enumerate(rows) if r[4] == 1]
   use_clusters = []
   for idx in use_rows:
      if not use_clusters:
         use_clusters.append([idx])
      else:
         prev_idx = use_clusters[-1][-1]
         euclid_d = math.hypot(rows[idx][1] - rows[prev_idx][1], rows[idx][2] - rows[prev_idx][2])
         trail_d = cum_dist[idx] - cum_dist[prev_idx]
         if euclid_d <= use_merge_dist and trail_d <= 160.0:
            use_clusters[-1].append(idx)
         else:
            use_clusters.append([idx])

   use_anchors = []
   for c_idx, cluster in enumerate(use_clusters):
      a_idx = cluster[-1]
      is_last = c_idx == len(use_clusters) - 1
      dist_to_end = math.hypot(rows[-1][1] - rows[a_idx][1], rows[-1][2] - rows[a_idx][2])
      is_exit = is_last and outcome == "exit" and (len(rows) - 1 - a_idx <= 5 or dist_to_end <= 48.0)
      act_type = ROUTE_WP_EXIT if is_exit else ROUTE_WP_DOOR
      use_anchors.append((a_idx, act_type, rows[a_idx][3]))

   anchor_indices = [0] + [a[0] for a in use_anchors]
   anchor_meta = {a[0]: (a[1], a[2]) for a in use_anchors}
   if anchor_indices[-1] != len(rows) - 1:
      anchor_indices.append(len(rows) - 1)

   waypoints = []
   for seg_i in range(len(anchor_indices) - 1):
      a = anchor_indices[seg_i]
      b = anchor_indices[seg_i + 1]
      if b < a:
         continue
      seg_pts = [(rows[i][1], rows[i][2]) for i in range(a, b + 1)]
      seg_pts = _shortcut_self_loops(seg_pts, loop_tol)
      seg_pts = _rdp_simplify(seg_pts, rdp_eps)
      start_k = 0 if seg_i == 0 else 1
      for k in range(start_k, len(seg_pts)):
         x, y = seg_pts[k]
         if k == len(seg_pts) - 1 and b in anchor_meta:
            act_type, use_ang = anchor_meta[b]
            waypoints.append((x, y, act_type, use_ang))
         else:
            waypoints.append((x, y, ROUTE_WP_MOVE, 0.0))

   simp_len = 0.0
   for i in range(1, len(waypoints)):
      simp_len += math.hypot(waypoints[i][0] - waypoints[i - 1][0], waypoints[i][1] - waypoints[i - 1][1])

   ref_tics = rows[-1][0] - rows[0][0]
   meta = {
      "csv_path": csv_path,
      "episode": chosen_ep,
      "outcome": outcome,
      "raw_rows": len(rows),
      "raw_length": cum_dist[-1],
      "simplified_length": simp_len,
      "reference_tics": ref_tics,
      "num_waypoints": len(waypoints),
      "doors": [
         (i, wp[0], wp[1], wp[3])
         for i, wp in enumerate(waypoints)
         if wp[2] == ROUTE_WP_DOOR
      ],
      "exit": next(
         ((i, wp[0], wp[1], wp[3]) for i, wp in enumerate(waypoints) if wp[2] == ROUTE_WP_EXIT),
         None,
      ),
   }
   return waypoints, meta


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


def format_skill_label(skill):
   """Format active Doom skill (1-5) with its standard difficulty name."""
   return f"{skill} ({SKILL_NAMES.get(int(skill), 'Unknown')})"


def collect_episode_metrics(game, outcome, last_tic, last_hp, last_kills, last_damage_taken):
   """Extract unified episode metrics (tics, hp, kills, damage_taken) for agent and manual runs."""
   ep_tics = int(game.get_episode_time())
   if ep_tics <= 0 and last_tic > 0:
      ep_tics = int(last_tic)

   try:
      end_hp = float(game.get_game_variable(vzd.GameVariable.HEALTH))
   except Exception:
      end_hp = float(last_hp)
   final_hp = 0.0 if outcome == "death" else max(0.0, end_hp)

   try:
      kills = int(round(float(game.get_game_variable(vzd.GameVariable.KILLCOUNT))))
   except Exception:
      kills = int(last_kills)

   try:
      damage_taken = float(game.get_game_variable(vzd.GameVariable.DAMAGE_TAKEN))
   except Exception:
      damage_taken = float(last_damage_taken)
   if damage_taken < float(last_damage_taken):
      damage_taken = float(last_damage_taken)

   return ep_tics, final_hp, kills, damage_taken


def append_result_csv(csv_path, mode, skill, seed, outcome, tics, hp, kills, damage_taken):
   """Append a single episode's unified metrics row to a results CSV file."""
   if not csv_path:
      return
   abs_path = os.path.abspath(csv_path)
   parent = os.path.dirname(abs_path)
   if parent:
      os.makedirs(parent, exist_ok=True)
   need_header = (not os.path.exists(abs_path)) or (os.path.getsize(abs_path) == 0)
   with open(abs_path, "a", newline="", encoding="utf-8") as f:
      writer = csv.writer(f)
      if need_header:
         writer.writerow(RESULTS_CSV_HEADER)
      writer.writerow(
         [
            mode,
            int(skill),
            "" if seed is None else int(seed),
            outcome,
            int(tics),
            f"{float(hp):.1f}",
            int(kills),
            f"{float(damage_taken):.1f}",
         ]
      )


def _create_watch_display(display_size=(800, 600), title="THE DOOM LAB — Watch"):
   """Initialize a pygame window for --watch / --replay mode with steady 35 FPS pacing."""
   os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
   import pygame

   pygame.init()
   screen = pygame.display.set_mode(display_size)
   pygame.display.set_caption(title)
   pacer = _FramePacer(DOOM_TIC_FPS)
   return pygame, screen, pacer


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
):
   if frame_skip < 1:
      raise ValueError("frame_skip must be >= 1")

   print(f"Active skill: {format_skill_label(skill)}")
   agent_logic.set_smooth_mode(bool(smooth), float(max_turn_deg))

   route_meta = None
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

   res_w, res_h = (int(x) for x in resolution.split("x"))
   watch_display_size = (max(800, res_w), max(600, res_h))
   pg = None
   pg_screen = None
   pacer = None
   if watch:
      # Render ViZDoom at native high resolution (e.g. 800x600) for crisp display,
      # and downscale buffers to 160x120 for agent logic.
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
         watch_str = f"True (render {resolution}, display {watch_display_size[0]}x{watch_display_size[1]}, 35 FPS)" if watch else "False"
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

   res_w, res_h = (int(x) for x in resolution.split("x"))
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
   if n_episodes < 1:
      raise ValueError("--benchmark N must be >= 1")
   if frame_skip < 1:
      raise ValueError("frame_skip must be >= 1")

   print(f"Active skill: {format_skill_label(skill)}")
   agent_logic.set_smooth_mode(bool(smooth), float(max_turn_deg))

   route_meta = None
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
      for d_idx, dx, dy, dang in route_meta["doors"]:
         print(f"  Door wp[{d_idx:2d}]: ({dx:7.1f}, {dy:7.1f}) ang={dang:5.1f} deg")
      if route_meta["exit"]:
         e_idx, ex, ey, eang = route_meta["exit"]
         print(f"  Exit wp[{e_idx:2d}]: ({ex:7.1f}, {ey:7.1f}) ang={eang:5.1f} deg")
   else:
      agent_logic.clear_route()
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
   all_hps = [r["hp"] for r in results]
   all_kills = [r["kills"] for r in results]
   all_dmg = [r["damage_taken"] for r in results]
   all_explored = [r["explored_cells"] for r in results]
   all_free = [r["free_cells"] for r in results]

   print("\n=== Benchmark Summary ===")
   print(f"  Skill:           {format_skill_label(skill)}")
   print(f"  Episodes:        {n} (seeds {base_seed}..{base_seed + n - 1})")
   print(f"  Completion rate: {len(exits)}/{n} ({100.0 * len(exits) / n:.1f}%)")
   print(f"  Deaths:          {len(deaths)}/{n} ({100.0 * len(deaths) / n:.1f}%)")
   print(f"  Timeouts/Cap:    {len(timeouts)}/{n} ({100.0 * len(timeouts) / n:.1f}%)")
   if exits:
      exit_tics = [r["tics"] for r in exits]
      ref_str = ""
      if route_meta and route_meta.get("reference_tics"):
         ref_t = route_meta["reference_tics"]
         ref_str = f" vs ref {ref_t} ({np.mean(exit_tics) - ref_t:+.1f} tics)"
      print(
         f"  Tics to finish:  mean={np.mean(exit_tics):.1f}, median={np.median(exit_tics):.1f}{ref_str} "
         f"(all episodes: mean={np.mean(all_tics):.1f}, median={np.median(all_tics):.1f})"
      )
   else:
      print(
         f"  Tics to finish:  N/A (0 completions; all episodes: "
         f"mean={np.mean(all_tics):.1f}, median={np.median(all_tics):.1f})"
      )
   print(
      f"  Final HP:        mean={np.mean(all_hps):.1f} (min={min(all_hps):.1f}, max={max(all_hps):.1f})"
   )
   print(
      f"  Kills:           mean={np.mean(all_kills):.1f} (min={min(all_kills)}, max={max(all_kills)})"
   )
   print(
      f"  Damage taken:    mean={np.mean(all_dmg):.1f} (min={min(all_dmg):.1f}, max={max(all_dmg):.1f})"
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
   if route_path:
      total_fails = sum(len(r["failures"]) for r in results)
      print(f"  Failure points:  {total_fails} logged across {n} episodes")
   if results_csv:
      print(f"  Results CSV:     {results_csv}")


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
               # Advances simulation while capturing your keyboard & mouse input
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


def parse_args():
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
   return parser.parse_args()


if __name__ == "__main__":
   args = parse_args()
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
      )
