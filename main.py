"""Backward-compatible CLI entry point and facade for the `doom_lab` package."""

from doom_lab.cli import (
    main,
    parse_args,
    run_agent,
    run_benchmark,
    run_manual,
    run_replay,
    _resolve_episode_record_path,
)
from doom_lab.config import (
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
)
from doom_lab.environment import (
    AGENT_BUTTONS,
    GAME_VARIABLES,
    _FramePacer,
    _ScaledLabel,
    create_agent_game,
    create_manual_game,
    downscale_buffers_for_logic,
    resolve_wad_path,
)
from doom_lab.evaluation import (
    append_result_csv,
    classify_episode_outcome,
    collect_episode_metrics,
    summarize_benchmark_results,
)
from doom_lab.route import (
    _rdp_simplify,
    _shortcut_self_loops,
    load_route_from_csv,
)
from doom_lab.visualization import (
    _create_watch_display,
    _draw_disc,
    _draw_line,
    _write_png_rgb,
    save_nav_debug_png,
)

__all__ = [
    "AGENT_BUTTONS",
    "AgentRuntimeConfig",
    "DOOM_TIC_FPS",
    "GAME_VARIABLES",
    "LOGIC_HEIGHT",
    "LOGIC_WIDTH",
    "RESOLUTIONS",
    "RESULTS_CSV_HEADER",
    "ROUTE_WP_DOOR",
    "ROUTE_WP_EXIT",
    "ROUTE_WP_MOVE",
    "SKILL_NAMES",
    "USE_BUTTON_INDEX",
    "_FramePacer",
    "_ScaledLabel",
    "_create_watch_display",
    "_draw_disc",
    "_draw_line",
    "_rdp_simplify",
    "_resolve_episode_record_path",
    "_shortcut_self_loops",
    "_write_png_rgb",
    "append_result_csv",
    "classify_episode_outcome",
    "collect_episode_metrics",
    "create_agent_game",
    "create_manual_game",
    "downscale_buffers_for_logic",
    "format_skill_label",
    "load_route_from_csv",
    "main",
    "parse_args",
    "resolve_wad_path",
    "run_agent",
    "run_benchmark",
    "run_manual",
    "run_replay",
    "save_nav_debug_png",
    "summarize_benchmark_results",
]

if __name__ == "__main__":
    main()
