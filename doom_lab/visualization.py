"""Pure-Python PNG occupancy-map renderer and pygame live watch-mode display utilities."""

import math
import os
import struct
import zlib
from typing import Iterable, List, Optional, Tuple
import numpy as np

from .config import DOOM_TIC_FPS, ROUTE_WP_DOOR, ROUTE_WP_EXIT
from .environment import _FramePacer

NAV_PALETTE = np.array(
    [
        [120, 124, 130],  # 0: NAV_UNKNOWN
        [245, 245, 245],  # 1: NAV_FREE
        [15, 15, 20],     # 2: NAV_OCCUPIED (raw wall)
        [245, 160, 30],   # 3: NAV_INFLATED (C-space inflation)
    ],
    dtype=np.uint8,
)


def _write_png_rgb(filepath: str, rgb_array: np.ndarray) -> None:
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

    def _chunk(tag: bytes, data: bytes) -> bytes:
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


def _draw_line(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: Tuple[int, int, int],
    thickness: int = 1,
) -> None:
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


def _draw_disc(
    img: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    color: Tuple[int, int, int],
) -> None:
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
    filepath: str,
    nav_grid: np.ndarray,
    trajectory_grid_pts: List[Tuple[int, int]],
    heading_deg: float,
    frontiers: Optional[Iterable[Tuple[int, int]]] = None,
    goal: Optional[Tuple[int, int]] = None,
    path: Optional[List[Tuple[int, int]]] = None,
    route_grid_pts: Optional[List[Tuple[int, int, int]]] = None,
    scale: int = 3,
) -> None:
    """Save a PNG of nav_grid with obstacles, frontiers, route, goal, path, trajectory, and heading.

    Colors:
      - Unknown (0):       mid-gray   (120, 124, 130)
      - Free (1):          white      (245, 245, 245)
      - Raw occupied (2):  black      (15, 15, 20)
      - Inflated (3):      orange     (245, 160, 30)
      - Frontiers:         cyan       (0, 215, 235)
      - Route waypoints:   teal       (20, 170, 155) + door/exit markers
      - Planned A* path:   magenta    (210, 40, 220)
      - Current goal:      yellow     (255, 225, 0)
      - Trajectory:        blue       (30, 110, 255)
      - Start position:    green      (30, 200, 70)
      - Current position:  red        (235, 35, 55) + heading arrow
    """
    grid_h, grid_w = nav_grid.shape
    clipped = np.clip(nav_grid, 0, len(NAV_PALETTE) - 1)
    # Flip vertically so +Y (North / 90 deg) points UP in image space
    base_rgb = NAV_PALETTE[clipped[::-1, :]]
    if scale > 1:
        img = np.repeat(np.repeat(base_rgb, scale, axis=0), scale, axis=1)
    else:
        img = base_rgb.copy()

    def _to_img_xy(gx: int, gy: int) -> Tuple[int, int]:
        ix = int(gx * scale + scale // 2)
        iy = int((grid_h - 1 - gy) * scale + scale // 2)
        return ix, iy

    if frontiers:
        for fgx, fgy in frontiers:
            if 0 <= fgx < grid_w and 0 <= fgy < grid_h:
                y0 = (grid_h - 1 - fgy) * scale
                x0 = fgx * scale
                img[y0 : y0 + scale, x0 : x0 + scale] = (0, 215, 235)

    # Optional route overlay: (gx, gy, action_type)
    if route_grid_pts:
        r_pts = [_to_img_xy(gx, gy) for gx, gy, _ in route_grid_pts]
        for i in range(1, len(r_pts)):
            if r_pts[i] != r_pts[i - 1]:
                _draw_line(
                    img, r_pts[i - 1][0], r_pts[i - 1][1], r_pts[i][0], r_pts[i][1], (20, 170, 155), thickness=1
                )
        for (ix, iy), (_, _, act_type) in zip(r_pts, route_grid_pts):
            if act_type == ROUTE_WP_DOOR:
                _draw_disc(img, ix, iy, max(2, scale), (255, 110, 40))
            elif act_type == ROUTE_WP_EXIT:
                _draw_disc(img, ix, iy, max(3, scale + 1), (220, 40, 220))

    if trajectory_grid_pts:
        pts = [_to_img_xy(gx, gy) for gx, gy in trajectory_grid_pts]
        for i in range(1, len(pts)):
            if pts[i] != pts[i - 1]:
                _draw_line(
                    img,
                    pts[i - 1][0],
                    pts[i - 1][1],
                    pts[i][0],
                    pts[i][1],
                    (30, 110, 255),
                    thickness=max(1, scale // 2),
                )

    if path and len(path) >= 2:
        p_pts = [_to_img_xy(gx, gy) for gx, gy in path]
        for i in range(1, len(p_pts)):
            _draw_line(
                img,
                p_pts[i - 1][0],
                p_pts[i - 1][1],
                p_pts[i][0],
                p_pts[i][1],
                (210, 40, 220),
                thickness=max(1, scale // 2),
            )

    if goal is not None:
        gx_g, gy_g = goal
        if 0 <= gx_g < grid_w and 0 <= gy_g < grid_h:
            ix_g, iy_g = _to_img_xy(gx_g, gy_g)
            _draw_disc(img, ix_g, iy_g, max(3, scale + 1), (20, 20, 20))
            _draw_disc(img, ix_g, iy_g, max(2, scale), (255, 225, 0))

    if trajectory_grid_pts:
        pts = [_to_img_xy(gx, gy) for gx, gy in trajectory_grid_pts]
        sx, sy = pts[0]
        _draw_disc(img, sx, sy, max(2, scale), (30, 200, 70))

        ex, ey = pts[-1]
        _draw_disc(img, ex, ey, max(2, scale), (235, 35, 55))

        rad = math.radians(heading_deg)
        arrow_len = max(8, scale * 5)
        ax = int(round(ex + math.cos(rad) * arrow_len))
        ay = int(round(ey - math.sin(rad) * arrow_len))
        _draw_line(img, ex, ey, ax, ay, (235, 35, 55), thickness=max(1, scale // 2))

        wing_len = max(4, scale * 2)
        for delta_deg in (150.0, -150.0):
            wrad = math.radians(heading_deg + delta_deg)
            wx = int(round(ax + math.cos(wrad) * wing_len))
            wy = int(round(ay - math.sin(wrad) * wing_len))
            _draw_line(img, ax, ay, wx, wy, (235, 35, 55), thickness=1)

    _write_png_rgb(filepath, img)


def _create_watch_display(display_size=(800, 600), title="THE DOOM LAB — Watch"):
    """Initialize a pygame window for --watch / --replay mode with steady 35 FPS pacing."""
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    pygame.init()
    screen = pygame.display.set_mode(display_size)
    pygame.display.set_caption(title)
    pacer = _FramePacer(DOOM_TIC_FPS)
    return pygame, screen, pacer


def render_watch_overlay(
    pg,
    screen,
    nav_grid: np.ndarray,
    gx: int,
    gy: int,
    angle_deg: float,
    diag: dict,
    game_vars: np.ndarray,
    skill: int,
    tic: int,
    step_ms: float,
    font=None,
    path=None,
    goal=None,
    minimap_px: int = 160,
    minimap_radius_cells: int = 40,
):
    """Draw a compact translucent telemetry strip (top-left) and live occupancy mini-map (top-right)."""
    sw, sh = screen.get_size()
    if font is None:
        font = pg.font.SysFont("consolas", 14)

    # Top-left translucent telemetry panel
    mode = diag.get("mode", "explore").upper()
    goal_kind = diag.get("goal_kind", "none")
    if mode == "ROUTE":
        wp_i = diag.get("route_wp_index", 0)
        wp_n = diag.get("route_num_waypoints", 0)
        rejoin_tag = " [REJOIN]" if diag.get("route_rejoining") else ""
        door_tag = " [DOOR]" if diag.get("route_door_state", 0) > 0 else ""
        nav_line = f"WP {wp_i}/{wp_n}{rejoin_tag}{door_tag}"
    else:
        nav_line = f"Goal: {goal_kind} | Frontiers: {diag.get('frontier_count', 0)}"

    smooth_tag = " SMOOTH" if diag.get("smooth_mode") else ""
    hp = int(round(float(game_vars[0]))) if len(game_vars) > 0 else 0
    ammo = int(round(float(game_vars[1]))) if len(game_vars) > 1 else 0
    kills = int(round(float(game_vars[5]))) if len(game_vars) > 5 else 0
    lines = [
        f"THE DOOM LAB  [{mode}{smooth_tag}]  Skill {skill}",
        f"Tic {tic} ({tic / DOOM_TIC_FPS:.1f}s)  |  CPU {step_ms:.2f} ms/step",
        f"HP {hp}  |  Ammo {ammo}  |  Kills {kills}",
        f"{nav_line}  (Tab: toggle HUD)",
    ]
    pad = 8
    line_h = font.get_linesize()
    panel_w = max(font.size(ln)[0] for ln in lines) + pad * 2
    panel_h = len(lines) * line_h + pad * 2
    panel = pg.Surface((panel_w, panel_h), pg.SRCALPHA)
    panel.fill((16, 18, 24, 185))
    pg.draw.rect(panel, (255, 77, 46, 210), panel.get_rect(), width=1)
    for i, ln in enumerate(lines):
        color = (244, 246, 250) if i > 0 else (255, 110, 72)
        surf = font.render(ln, True, color)
        panel.blit(surf, (pad, pad + i * line_h))
    screen.blit(panel, (10, 10))

    # Top-right cropped live occupancy mini-map
    gh, gw = nav_grid.shape
    r = minimap_radius_cells
    x0 = max(0, min(gw - 2 * r, gx - r))
    y0 = max(0, min(gh - 2 * r, gy - r))
    x1 = min(gw, x0 + 2 * r)
    y1 = min(gh, y0 + 2 * r)
    sub = nav_grid[y0:y1, x0:x1]
    clipped = np.clip(sub, 0, len(NAV_PALETTE) - 1)
    rgb = NAV_PALETTE[clipped[::-1, :]]
    sub_h, sub_w = rgb.shape[:2]
    mm_surf = pg.image.frombuffer(np.ascontiguousarray(rgb), (sub_w, sub_h), "RGB")
    mm_surf = pg.transform.scale(mm_surf, (minimap_px, minimap_px))

    def _to_mm(cgx, cgy):
        mx = int(round((cgx - x0) * (minimap_px / float(max(1, sub_w)))))
        my = int(round(((sub_h - 1) - (cgy - y0)) * (minimap_px / float(max(1, sub_h)))))
        return mx, my

    if path and len(path) >= 2:
        pts = [_to_mm(px, py) for px, py in path if x0 <= px < x1 and y0 <= py < y1]
        if len(pts) >= 2:
            pg.draw.lines(mm_surf, (210, 40, 220), False, pts, 2)
    if goal is not None and x0 <= goal[0] < x1 and y0 <= goal[1] < y1:
        pg.draw.circle(mm_surf, (255, 225, 0), _to_mm(goal[0], goal[1]), 3)

    pmx, pmy = _to_mm(gx, gy)
    pg.draw.circle(mm_surf, (235, 35, 55), (pmx, pmy), 4)
    rad = math.radians(angle_deg)
    ax = int(round(pmx + math.cos(rad) * 10))
    ay = int(round(pmy - math.sin(rad) * 10))
    pg.draw.line(mm_surf, (235, 35, 55), (pmx, pmy), (ax, ay), 2)

    mm_x = sw - minimap_px - 10
    mm_y = 10
    pg.draw.rect(screen, (255, 77, 46), (mm_x - 2, mm_y - 2, minimap_px + 4, minimap_px + 4), width=1)
    screen.blit(mm_surf, (mm_x, mm_y))
    return font
