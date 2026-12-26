"""THE DOOM LAB — Classical robotics & algorithmic planning package for ViZDoom."""

__version__ = "1.0.0"

from .config import (
    AgentRuntimeConfig,
    DOOM_TIC_FPS,
    LOGIC_HEIGHT,
    LOGIC_WIDTH,
    RESOLUTIONS,
    RESULTS_CSV_HEADER,
    ROUTE_WP_DOOR,
    ROUTE_WP_EXIT,
    ROUTE_WP_MOVE,
    SKILL_NAMES,
    USE_BUTTON_INDEX,
    format_skill_label,
    validate_positive_int,
    validate_resolution,
    validate_skill,
)
from .route import _rdp_simplify, _shortcut_self_loops, load_route_from_csv
from .evaluation import (
    append_result_csv,
    classify_episode_outcome,
    collect_episode_metrics,
    summarize_benchmark_results,
)
from .visualization import save_nav_debug_png

__all__ = [
    "__version__",
    "AgentRuntimeConfig",
    "DOOM_TIC_FPS",
    "LOGIC_HEIGHT",
    "LOGIC_WIDTH",
    "RESOLUTIONS",
    "RESULTS_CSV_HEADER",
    "ROUTE_WP_DOOR",
    "ROUTE_WP_EXIT",
    "ROUTE_WP_MOVE",
    "SKILL_NAMES",
    "USE_BUTTON_INDEX",
    "format_skill_label",
    "validate_positive_int",
    "validate_resolution",
    "validate_skill",
    "_rdp_simplify",
    "_shortcut_self_loops",
    "load_route_from_csv",
    "append_result_csv",
    "classify_episode_outcome",
    "collect_episode_metrics",
    "summarize_benchmark_results",
    "save_nav_debug_png",
]
