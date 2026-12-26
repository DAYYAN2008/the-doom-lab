"""Centralized configuration constants, dataclasses, and validators for THE DOOM LAB."""

from dataclasses import dataclass
from typing import Optional, Tuple

try:
    import vizdoom as vzd
except ImportError:  # pragma: no cover - allows non-ViZDoom unit tests & packaging
    vzd = None

USE_BUTTON_INDEX = 7
ROUTE_WP_MOVE = 0
ROUTE_WP_DOOR = 1
ROUTE_WP_EXIT = 2

LOGIC_WIDTH = 160
LOGIC_HEIGHT = 120
DOOM_TIC_FPS = 35.0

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

RESOLUTION_DIMS = {
    "160x120": (160, 120),
    "320x240": (320, 240),
    "640x480": (640, 480),
    "800x600": (800, 600),
}

if vzd is not None:
    RESOLUTIONS = {
        "160x120": vzd.ScreenResolution.RES_160X120,
        "320x240": vzd.ScreenResolution.RES_320X240,
        "640x480": vzd.ScreenResolution.RES_640X480,
        "800x600": vzd.ScreenResolution.RES_800X600,
    }
else:
    RESOLUTIONS = dict(RESOLUTION_DIMS)


def validate_skill(skill: int) -> int:
    """Validate Doom difficulty level (1..5)."""
    try:
        val = int(skill)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"skill must be an integer between 1 and 5, got {skill!r}") from exc
    if not (1 <= val <= 5):
        raise ValueError(f"skill must be between 1 and 5, got {val}")
    return val


def validate_resolution(resolution: str) -> str:
    """Validate supported 4:3 screen resolution string."""
    if resolution not in RESOLUTION_DIMS:
        raise ValueError(
            f"Unsupported resolution '{resolution}'. Choose from: {list(RESOLUTION_DIMS)}"
        )
    return resolution


def validate_positive_int(value: int, name: str, minimum: int = 1) -> int:
    """Validate an integer parameter against a minimum bound."""
    try:
        val = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}") from exc
    if val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val}")
    return val


def format_skill_label(skill: int) -> str:
    """Format active Doom skill (1-5) with its standard difficulty name."""
    return f"{skill} ({SKILL_NAMES.get(int(skill), 'Unknown')})"


def parse_resolution(resolution: str) -> Tuple[int, int]:
    """Return (width, height) for a supported resolution label."""
    validate_resolution(resolution)
    return RESOLUTION_DIMS[resolution]


@dataclass(frozen=True)
class AgentRuntimeConfig:
    """Centralized, validated runtime configuration for agent/benchmark/watch sessions."""

    wad_path: str = "freedoom2.wad"
    map_name: str = "map01"
    skill: int = 2
    episodes: int = 1
    resolution: str = "160x120"
    window_visible: bool = False
    frame_skip: int = 1
    max_steps: int = 0
    episode_timeout: int = 10500
    watch: bool = False
    no_overlay: bool = False
    save_map: Optional[str] = None
    exit_goal: Optional[Tuple[float, float]] = None
    route_path: Optional[str] = None
    seed: Optional[int] = None
    smooth: bool = False
    max_turn_deg: float = 12.0
    record_path: Optional[str] = None
    results_csv: Optional[str] = None

    def __post_init__(self) -> None:
        validate_skill(self.skill)
        validate_resolution(self.resolution)
        validate_positive_int(self.episodes, "episodes", minimum=1)
        validate_positive_int(self.frame_skip, "frame_skip", minimum=1)
        validate_positive_int(self.max_steps, "max_steps", minimum=0)
        validate_positive_int(self.episode_timeout, "episode_timeout", minimum=0)
        if self.max_turn_deg <= 0.0:
            raise ValueError(f"max_turn_deg must be > 0, got {self.max_turn_deg!r}")
