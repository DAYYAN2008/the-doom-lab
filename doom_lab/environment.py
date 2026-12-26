"""ViZDoom environment factory, button/variable mapping, buffer downscaling, and frame pacer."""

import os
import time
import numpy as np

from .config import (
    DOOM_TIC_FPS,
    LOGIC_HEIGHT,
    LOGIC_WIDTH,
    RESOLUTIONS,
    USE_BUTTON_INDEX,
    validate_resolution,
    validate_skill,
    vzd,
)

if vzd is not None:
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
else:
    AGENT_BUTTONS = []
    GAME_VARIABLES = []


def _require_vizdoom():
    if vzd is None:
        raise RuntimeError(
            "vizdoom is not installed. Install it (e.g., `pip install vizdoom`) to launch Doom sessions."
        )
    return vzd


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

    def __init__(self, lbl, scale_x: float, scale_y: float):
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
    logic_w: int = LOGIC_WIDTH,
    logic_h: int = LOGIC_HEIGHT,
):
    """Downscale rendered buffers and label bboxes to (logic_h, logic_w) for agent logic.

    Uses center-pixel integer striding for exact multiples (e.g. 800x600 -> 160x120 is 5x)
    so depth edges and integer label IDs are never corrupted by interpolation.
    """
    if screen_buf is None or depth_buf is None or labels_buf is None:
        raise ValueError("screen_buf, depth_buf, and labels_buf must not be None")
    if depth_buf.ndim != 2 or labels_buf.ndim != 2 or screen_buf.ndim != 3:
        raise ValueError("Expected screen_buf (H,W,3), depth_buf (H,W), and labels_buf (H,W)")
    h, w = depth_buf.shape[:2]
    if labels_buf.shape[:2] != (h, w) or screen_buf.shape[:2] != (h, w):
        raise ValueError("screen_buf, depth_buf, and labels_buf must share the same (H, W)")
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

    def __init__(self, fps: float = DOOM_TIC_FPS):
        self.period = 1.0 / float(fps)
        self.next_deadline = None

    def reset(self) -> None:
        self.next_deadline = None

    def wait(self) -> None:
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


def resolve_wad_path(wad_path: str = "freedoom2.wad") -> str:
    """Locate an IWAD file directly, relative to CWD, or bundled inside ViZDoom."""
    if not wad_path or not isinstance(wad_path, str):
        raise ValueError(f"Invalid WAD path: {wad_path!r}")
    if os.path.isabs(wad_path) and os.path.exists(wad_path):
        return wad_path
    if os.path.exists(wad_path):
        return os.path.abspath(wad_path)
    if vzd is not None:
        bundled = os.path.join(os.path.dirname(vzd.__file__), wad_path)
        if os.path.exists(bundled):
            return bundled
    raise FileNotFoundError(
        f"Could not find WAD file: {wad_path!r} (checked path, CWD, and ViZDoom bundled directory)"
    )


def create_agent_game(
    wad_path: str = "freedoom2.wad",
    map_name: str = "map01",
    skill: int = 2,
    resolution: str = "160x120",
    window_visible: bool = False,
    episode_timeout: int = 10500,
):
    """Initialize a ViZDoom DoomGame configured for autonomous agent control."""
    zd = _require_vizdoom()
    skill = validate_skill(skill)
    resolution = validate_resolution(resolution)

    game = zd.DoomGame()
    try:
        game.set_doom_game_path(resolve_wad_path(wad_path))
        game.set_doom_map(map_name)
        game.set_doom_skill(skill)

        game.set_mode(zd.Mode.PLAYER)
        game.set_available_buttons(AGENT_BUTTONS)
        game.set_available_game_variables(GAME_VARIABLES)

        game.set_screen_format(zd.ScreenFormat.RGB24)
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


def create_manual_game(
    wad_path: str = "freedoom2.wad",
    map_name: str = "map01",
    skill: int = 2,
    resolution: str = "800x600",
    episode_timeout: int = 10500,
):
    """Initialize a ViZDoom DoomGame configured for interactive human play."""
    zd = _require_vizdoom()
    skill = validate_skill(skill)
    resolution = validate_resolution(resolution)

    game = zd.DoomGame()
    try:
        game.set_doom_game_path(resolve_wad_path(wad_path))
        game.set_doom_map(map_name)
        game.set_doom_skill(skill)

        # Real-time human play mode (ASYNC_PLAYER ignores keyboard/mouse input)
        game.set_mode(zd.Mode.ASYNC_SPECTATOR)
        game.add_game_args("+use_mouse 1 +freelook 1")

        # Keyboard + mouse buttons
        game.set_available_buttons(
            AGENT_BUTTONS
            + [
                zd.Button.LOOK_UP_DOWN_DELTA,  # Vertical mouse look (ZDoom/Freedoom)
                zd.Button.JUMP,
            ]
        )
        game.set_available_game_variables(GAME_VARIABLES)

        game.set_screen_format(zd.ScreenFormat.RGB24)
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


__all__ = [
    "AGENT_BUTTONS",
    "GAME_VARIABLES",
    "USE_BUTTON_INDEX",
    "_ScaledLabel",
    "downscale_buffers_for_logic",
    "_FramePacer",
    "resolve_wad_path",
    "create_agent_game",
    "create_manual_game",
]
