# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
cimport numpy as cnp
import numpy as np
from libc.math cimport sin, cos, tan, floor, sqrt, atan2, fabs, M_PI

cnp.import_array()

# Empirically calibrated sensor constants for ViZDoom 1.3.3 (freedoom2.wad, 4:3)
DEF DEPTH_SCALE_DEFAULT = 7.125       # Doom map units per uint8 depth tick
DEF DEPTH_OFFSET_DEFAULT = 1.0        # Near-plane quantization offset: z_c = (d + 1.0) * DEPTH_SCALE
DEF FOV_X_DEG_DEFAULT = 90.0          # Horizontal FOV at 4:3 (RES_160X120 / RES_800X600)
DEF HORIZON_TOP_FRAC_DEFAULT = 0.42   # Upper eye-level band (clears ascending stair risers)
DEF HORIZON_BOT_FRAC_DEFAULT = 0.52   # Lower eye-level band (avoids floor/weapon)
DEF DEPTH_MAX_RAW = 255               # Saturated / max-range uint8 depth value

# Occupancy grid constants (320x320 @ 16.0 units/cell = 5120x5120 Doom units)
DEF GRID_SIZE_VAL = 320
DEF GRID_CELLS_VAL = 102400
DEF HEAP_CAP_VAL = 204800
DEF GRID_CENTER_VAL = 160
DEF CELL_SIZE_VAL = 16.0
DEF L_FREE_VAL = -1
DEF L_OCC_VAL = 3
DEF LOG_ODDS_MIN_VAL = -12
DEF LOG_ODDS_MAX_VAL = 12
DEF NAV_THRES_FREE = -2
DEF NAV_THRES_OCC = 2

DEF NAV_UNKNOWN_VAL = 0
DEF NAV_FREE_VAL = 1
DEF NAV_OCCUPIED_VAL = 2
DEF NAV_INFLATED_VAL = 3

DEF INFLATED_COST_MULT = 3.5
DEF SQRT2_VAL = 1.4142135623730951
DEF POS_HIST_LEN = 28

DEF REC_NONE = 0
DEF REC_USE_PRESS = 1
DEF REC_USE_WAIT = 2
DEF REC_BACKUP = 3
DEF REC_DOOR_FACE = 4
DEF REC_DOOR_USE = 5
DEF REC_DOOR_WAIT = 6
DEF REC_EXIT_USE = 7

# Route waypoint action types and door/exit state machine constants
DEF ROUTE_WP_MOVE = 0
DEF ROUTE_WP_DOOR = 1
DEF ROUTE_WP_EXIT = 2

DEF RDOOR_NONE = 0
DEF RDOOR_FACE = 1
DEF RDOOR_USE = 2
DEF RDOOR_WAIT = 3
DEF RDOOR_NUDGE = 4
DEF RDOOR_EXIT_FACE = 5
DEF RDOOR_EXIT_USE = 6
DEF RDOOR_EXIT_WAIT = 7

# Actor classification sets for Freedoom2 / Doom2 state.labels
LIVING_MONSTER_NAMES = frozenset({
    "Zombieman", "ShotgunGuy", "ChaingunGuy", "DoomImp", "Demon", "Spectre",
    "LostSoul", "Cacodemon", "HellKnight", "BaronOfHell", "Arachnotron",
    "PainElemental", "Revenant", "Fatso", "Archvile", "SpiderMastermind",
    "Cyberdemon", "WolfensteinSS",
})
HITSCAN_MONSTER_NAMES = frozenset({
    "Zombieman", "ShotgunGuy", "ChaingunGuy", "WolfensteinSS",
})
HIGH_THREAT_HITSCAN_NAMES = frozenset({
    "ShotgunGuy", "ChaingunGuy",
})
HEALTH_PICKUP_NAMES = frozenset({
    "Medikit", "Stimpack", "HealthBonus", "Soulsphere", "Megasphere",
    "GreenArmor", "BlueArmor", "ArmorBonus",
})
MAJOR_HEALTH_PICKUP_NAMES = frozenset({
    "Medikit", "Stimpack", "Soulsphere", "Megasphere",
})
ARMOR_PICKUP_NAMES = frozenset({
    "GreenArmor", "BlueArmor", "Megasphere",
})
WEAPON_PICKUP_NAMES = frozenset({
    "Shotgun", "SuperShotgun", "Chaingun", "PlasmaRifle", "RocketLauncher", "BFG9000",
})
AMMO_PICKUP_NAMES = frozenset({
    "Clip", "ClipBox", "Shell", "ShellBox", "RocketAmmo", "RocketBox",
    "Cell", "CellPack", "Shotgun", "Chaingun", "SuperShotgun", "Backpack",
})

# GameVariable indices matching main.py GAME_VARIABLES
DEF GV_HEALTH = 0
DEF GV_AMMO2 = 1
DEF GV_POSITION_X = 2
DEF GV_POSITION_Y = 3
DEF GV_ANGLE = 4
DEF GV_KILLCOUNT = 5
DEF GV_DAMAGE_TAKEN = 6

DEPTH_SCALE = DEPTH_SCALE_DEFAULT
DEPTH_OFFSET = DEPTH_OFFSET_DEFAULT
DEFAULT_FOV_DEG = FOV_X_DEG_DEFAULT
HORIZON_TOP_FRAC = HORIZON_TOP_FRAC_DEFAULT
HORIZON_BOT_FRAC = HORIZON_BOT_FRAC_DEFAULT

GRID_SIZE = GRID_SIZE_VAL
CELL_SIZE = CELL_SIZE_VAL
NAV_UNKNOWN = NAV_UNKNOWN_VAL
NAV_FREE = NAV_FREE_VAL
NAV_OCCUPIED = NAV_OCCUPIED_VAL
NAV_INFLATED = NAV_INFLATED_VAL

# Persistent 2D occupancy map state
cdef cnp.ndarray _log_odds_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.int8)
cdef cnp.ndarray _nav_grid_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.uint8)
cdef cnp.ndarray _visited_grid_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.uint8)
cdef cnp.ndarray _free_stamp_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.uint32)
cdef cnp.ndarray _occ_stamp_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.uint32)
cdef cnp.ndarray _sill_hits_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.uint8)
cdef signed char[:, ::1] _log_odds_view = _log_odds_arr
cdef unsigned char[:, ::1] _nav_grid_view = _nav_grid_arr
cdef unsigned char[:, ::1] _visited_grid_view = _visited_grid_arr
cdef unsigned int[:, ::1] _free_stamp_view = _free_stamp_arr
cdef unsigned int[:, ::1] _occ_stamp_view = _occ_stamp_arr
cdef unsigned char[:, ::1] _sill_hits_view = _sill_hits_arr
cdef unsigned int _update_tick = 0
cdef double _map_origin_x = 0.0
cdef double _map_origin_y = 0.0
cdef bint _map_initialized = False

# Active explored grid bounds (updated in O(1) as cells are visited or raycast)
cdef int _active_min_gx = GRID_CENTER_VAL
cdef int _active_max_gx = GRID_CENTER_VAL
cdef int _active_min_gy = GRID_CENTER_VAL
cdef int _active_max_gy = GRID_CENTER_VAL

# Pre-allocated reusable 1D ray-projection working buffers (zero per-tic allocation for w <= 1024)
DEF PROJ_BUF_CAP = 1024
cdef cnp.ndarray _work_dyn_mask_arr = np.zeros(256, dtype=np.uint8)
cdef cnp.ndarray _work_wx_arr = np.empty(PROJ_BUF_CAP, dtype=np.float64)
cdef cnp.ndarray _work_wy_arr = np.empty(PROJ_BUF_CAP, dtype=np.float64)
cdef cnp.ndarray _work_hit_arr = np.empty(PROJ_BUF_CAP, dtype=np.uint8)
cdef cnp.ndarray _work_valid_arr = np.empty(PROJ_BUF_CAP, dtype=np.uint8)
cdef unsigned char[::1] _work_dyn_mask_view = _work_dyn_mask_arr
cdef double[::1] _work_wx_view = _work_wx_arr
cdef double[::1] _work_wy_view = _work_wy_arr
cdef unsigned char[::1] _work_hit_view = _work_hit_arr
cdef unsigned char[::1] _work_valid_view = _work_valid_arr


cdef inline void _expand_active_bounds(int gx, int gy) noexcept nogil:
    global _active_min_gx, _active_max_gx, _active_min_gy, _active_max_gy
    if gx < 0:
        gx = 0
    elif gx >= GRID_SIZE_VAL:
        gx = GRID_SIZE_VAL - 1
    if gy < 0:
        gy = 0
    elif gy >= GRID_SIZE_VAL:
        gy = GRID_SIZE_VAL - 1
    if gx < _active_min_gx:
        _active_min_gx = gx
    if gx > _active_max_gx:
        _active_max_gx = gx
    if gy < _active_min_gy:
        _active_min_gy = gy
    if gy > _active_max_gy:
        _active_max_gy = gy

# Pre-allocated Cython buffers for frontier detection, clustering, and binary-heap A*
cdef cnp.ndarray _frontier_mask_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.uint8)
cdef cnp.ndarray _cluster_vis_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.uint8)
cdef cnp.ndarray _bfs_queue_arr = np.zeros(GRID_CELLS_VAL, dtype=np.int32)
cdef unsigned char[:, ::1] _frontier_mask_view = _frontier_mask_arr
cdef unsigned char[:, ::1] _cluster_vis_view = _cluster_vis_arr
cdef int[::1] _bfs_queue_view = _bfs_queue_arr

cdef cnp.ndarray _astar_g_arr = np.zeros(GRID_CELLS_VAL, dtype=np.float64)
cdef cnp.ndarray _astar_parent_arr = np.zeros(GRID_CELLS_VAL, dtype=np.int32)
cdef cnp.ndarray _astar_seen_arr = np.zeros(GRID_CELLS_VAL, dtype=np.uint32)
cdef cnp.ndarray _astar_closed_arr = np.zeros(GRID_CELLS_VAL, dtype=np.uint32)
cdef cnp.ndarray _heap_f_arr = np.zeros(HEAP_CAP_VAL, dtype=np.float64)
cdef cnp.ndarray _heap_node_arr = np.zeros(HEAP_CAP_VAL, dtype=np.int32)
cdef cnp.ndarray _astar_path_arr = np.zeros(GRID_CELLS_VAL, dtype=np.int32)
cdef double[::1] _astar_g_view = _astar_g_arr
cdef int[::1] _astar_parent_view = _astar_parent_arr
cdef unsigned int[::1] _astar_seen_view = _astar_seen_arr
cdef unsigned int[::1] _astar_closed_view = _astar_closed_arr
cdef double[::1] _heap_f_view = _heap_f_arr
cdef int[::1] _heap_node_view = _heap_node_arr
cdef int[::1] _astar_path_view = _astar_path_arr
cdef unsigned int _astar_stamp = 0

# Exploration planner, blacklist, door-probe, and stuck-detector state
cdef cnp.ndarray _blacklist_until_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.int32)
cdef cnp.ndarray _door_tried_until_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.int32)
cdef cnp.ndarray _temp_block_until_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.int32)
cdef cnp.ndarray _perm_block_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.uint8)
cdef cnp.ndarray _perm_blacklist_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.uint8)
cdef int[:, ::1] _blacklist_until_view = _blacklist_until_arr
cdef int[:, ::1] _door_tried_until_view = _door_tried_until_arr
cdef int[:, ::1] _temp_block_until_view = _temp_block_until_arr
cdef unsigned char[:, ::1] _perm_block_view = _perm_block_arr
cdef unsigned char[:, ::1] _perm_blacklist_view = _perm_blacklist_arr
cdef int _current_step_num = 0

cdef bint _has_goal = False
cdef bint _goal_is_door = False
cdef int _goal_gx = GRID_CENTER_VAL
cdef int _goal_gy = GRID_CENTER_VAL
cdef int _door_face_gx = GRID_CENTER_VAL
cdef int _door_face_gy = GRID_CENTER_VAL
cdef int _last_plan_step = -100
cdef int _goal_stuck_count = 0
cdef int _goal_progress_step = 0
cdef double _goal_best_dist = 1e18
cdef list _current_path = []
cdef list _last_frontiers = []

cdef double[POS_HIST_LEN] _pos_hist_x
cdef double[POS_HIST_LEN] _pos_hist_y
cdef int _pos_hist_count = 0
cdef int _pos_hist_head = 0
cdef int _recovery_mode = REC_NONE
cdef int _recovery_timer = 0
cdef int _recovery_turn_dir = 1
cdef int _stuck_cooldown = 0
cdef bint _use_tried_for_stuck = False

# Combat, pickup memory, and optional exit-goal state
cdef set _dead_object_ids = set()
cdef set _blacklisted_pickup_ids = set()
cdef dict _seen_health_pickups = {}   # object_id -> (wx, wy, name)
cdef dict _seen_ammo_pickups = {}     # object_id -> (wx, wy, name)
cdef dict _seen_armor_pickups = {}    # object_id -> (wx, wy, name)
cdef dict _seen_weapon_pickups = {}   # object_id -> (wx, wy, name)
cdef bint _collected_armor = False
cdef bint _collected_weapon = False
cdef int _pickup_target_kind = 0      # 0=health, 1=ammo, 2=armor, 3=weapon
cdef int _pickup_start_step = 0
cdef list _latest_labels = []
cdef int _last_killcount = 0
cdef int _combat_target_id = -1
cdef int _combat_strafe_dir = 1
cdef int _combat_strafe_timer = 0
cdef double _prev_damage_taken = 0.0
cdef double _prev_health = 100.0
cdef int _damage_scan_tics = 0
cdef int _damage_scan_cooldown = 0
cdef bint _goal_is_pickup = False
cdef bint _goal_is_exit = False
cdef int _pickup_target_id = -1
cdef bint _pickup_target_is_health = True
cdef bint _has_exit_goal = False
cdef double _exit_world_x = 0.0
cdef double _exit_world_y = 0.0
cdef int _exit_check_step = -100

# Route-following mode state (configured via set_route / clear_route)
cdef bint _route_mode = False
cdef list _route_waypoints = []      # list of (wx, wy, action_type, use_angle)
cdef int _route_idx = 0
cdef int _route_last_door_done = -1
cdef bint _route_need_rejoin = False
cdef int _route_rejoin_target_idx = -1
cdef list _route_rejoin_path = []
cdef int _route_rejoin_plan_step = -100
cdef int _route_door_state = RDOOR_NONE
cdef int _route_door_timer = 0
cdef int _route_door_retries = 0
cdef int _route_door_depth_before = 0
cdef int _route_wp_stuck_count = 0
cdef int _route_last_stuck_wp = -1
cdef list _route_failures = []       # list of dicts: {step, wp_idx, x, y, action_type, reason}

# Smooth viewing mode state (configured via set_smooth_mode)
cdef bint _smooth_mode = False
cdef double _smooth_max_turn_deg = 12.0


cpdef cnp.ndarray[cnp.uint8_t, ndim=1] build_dynamic_label_mask(object labels):
    """Build a 256-entry uint8 lookup mask (1 = dynamic object, 0 = static geometry)."""
    cdef cnp.ndarray[cnp.uint8_t, ndim=1] mask = np.zeros(256, dtype=np.uint8)
    cdef unsigned char[:] mask_view = mask
    cdef int val
    if labels is None:
        return mask
    for lbl in labels:
        val = <int>lbl.value
        if 0 <= val < 256:
            mask_view[val] = 1
    return mask


cdef void _project_depth_c(
    const unsigned char[:, ::1] depth_buf,
    const unsigned char[:, ::1] labels_buf,
    double player_x,
    double player_y,
    double angle_deg,
    const unsigned char[::1] dynamic_label_mask,
    bint has_mask,
    double depth_scale,
    double fov_deg,
    double slice_top_frac,
    double slice_bot_frac,
    double[::1] world_x,
    double[::1] world_y,
    unsigned char[::1] is_hit,
    unsigned char[::1] is_valid,
) noexcept nogil:
    """Zero-allocation nogil pinhole horizon projection into caller-provided 1D buffers."""
    cdef int h = depth_buf.shape[0]
    cdef int w = depth_buf.shape[1]
    cdef int y_start = <int>(slice_top_frac * h)
    cdef int y_end = <int>(slice_bot_frac * h)
    if y_start < 0:
        y_start = 0
    if y_end > h:
        y_end = h
    if y_end <= y_start:
        y_end = y_start + 1 if y_start + 1 <= h else h

    cdef double theta = angle_deg * (M_PI / 180.0)
    cdef double fwd_x = cos(theta)
    cdef double fwd_y = sin(theta)
    cdef double right_x = sin(theta)
    cdef double right_y = -cos(theta)
    cdef double half_w = 0.5 * w
    cdef double tan_half_fov = tan(0.5 * fov_deg * (M_PI / 180.0))
    # ViZDoom software renderer saturates wall depth at 63 (w<=160), 127 (w<=320), 255 (w>=640)
    cdef int wall_sat = 63 if w <= 160 else (127 if w <= 320 else DEPTH_MAX_RAW)
    cdef double max_range = (<double>wall_sat) * depth_scale

    cdef int u, y
    cdef unsigned char d, lbl_val, max_d
    cdef bint saw_max_range, found_hit
    cdef double x_ndc, z_c, x_c

    for u in range(w):
        max_d = 0
        saw_max_range = False
        found_hit = False
        for y in range(y_start, y_end):
            if has_mask:
                lbl_val = labels_buf[y, u]
                if dynamic_label_mask[lbl_val] != 0:
                    continue
            d = depth_buf[y, u]
            if d == 0:
                continue
            if d >= wall_sat:
                saw_max_range = True
                continue
            found_hit = True
            if d > max_d:
                max_d = d

        x_ndc = ((<double>u + 0.5) - half_w) / half_w
        if saw_max_range:
            is_hit[u] = 0
            is_valid[u] = 1
            z_c = max_range
        elif found_hit:
            is_hit[u] = 1
            is_valid[u] = 1
            z_c = (<double>max_d + DEPTH_OFFSET_DEFAULT) * depth_scale
        else:
            is_hit[u] = 0
            is_valid[u] = 0
            z_c = 0.0

        x_c = z_c * x_ndc * tan_half_fov
        world_x[u] = player_x + z_c * fwd_x + x_c * right_x
        world_y[u] = player_y + z_c * fwd_y + x_c * right_y


cpdef dict project_depth_to_world(
    const unsigned char[:, ::1] depth_buf,
    const unsigned char[:, ::1] labels_buf,
    double player_x,
    double player_y,
    double angle_deg,
    const unsigned char[::1] dynamic_label_mask=None,
    double depth_scale=DEPTH_SCALE_DEFAULT,
    double fov_deg=FOV_X_DEG_DEFAULT,
    double slice_top_frac=HORIZON_TOP_FRAC_DEFAULT,
    double slice_bot_frac=HORIZON_BOT_FRAC_DEFAULT,
):
    """Project a horizon slice of depth_buf into Doom world coordinates (X_w, Y_w).

    Filters out dynamic actor pixels via labels_buf and dynamic_label_mask, takes
    the per-column maximum valid static depth below wall_sat (63 at w<=160, 127 at
    w<=320, 255 at w>=640) so ascending stair risers clear cleanly, treats saturated
    wall readings as max-range free rays, and back-projects through the calibrated
    pinhole model z_c = (max_d + DEPTH_OFFSET) * DEPTH_SCALE into Doom world space.

    Returns a dict with:
      - world_x: float64[W] world X hit (or max-range endpoint when is_wall_hit == 0)
      - world_y: float64[W] world Y hit (or max-range endpoint when is_wall_hit == 0)
      - is_wall_hit: uint8[W] (1 = valid wall hit, 0 = non-wall / max-range or invalid)
      - is_valid_ray: uint8[W] (1 = valid hit or genuine max-range ray, 0 = invalid/occluded)
      - player_x: float
      - player_y: float
      - angle_deg: float
    """
    cdef int h = depth_buf.shape[0]
    cdef int w = depth_buf.shape[1]
    if h <= 0 or w <= 0:
        raise ValueError("depth_buf must have positive dimensions")
    if labels_buf.shape[0] != h or labels_buf.shape[1] != w:
        raise ValueError("labels_buf shape must match depth_buf")

    cdef bint has_mask = dynamic_label_mask is not None
    if has_mask and dynamic_label_mask.shape[0] < 256:
        raise ValueError("dynamic_label_mask must have length >= 256")

    cdef cnp.ndarray[cnp.float64_t, ndim=1] world_x_arr = np.empty(w, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] world_y_arr = np.empty(w, dtype=np.float64)
    cdef cnp.ndarray[cnp.uint8_t, ndim=1] is_hit_arr = np.empty(w, dtype=np.uint8)
    cdef cnp.ndarray[cnp.uint8_t, ndim=1] is_valid_arr = np.empty(w, dtype=np.uint8)
    cdef double[::1] world_x_v = world_x_arr
    cdef double[::1] world_y_v = world_y_arr
    cdef unsigned char[::1] is_hit_v = is_hit_arr
    cdef unsigned char[::1] is_valid_v = is_valid_arr
    cdef const unsigned char[::1] mask_in = dynamic_label_mask if has_mask else _work_dyn_mask_view

    with nogil:
        _project_depth_c(
            depth_buf,
            labels_buf,
            player_x,
            player_y,
            angle_deg,
            mask_in,
            has_mask,
            depth_scale,
            fov_deg,
            slice_top_frac,
            slice_bot_frac,
            world_x_v,
            world_y_v,
            is_hit_v,
            is_valid_v,
        )

    return {
        "world_x": world_x_arr,
        "world_y": world_y_arr,
        "is_wall_hit": is_hit_arr,
        "is_valid_ray": is_valid_arr,
        "player_x": player_x,
        "player_y": player_y,
        "angle_deg": angle_deg,
    }


cdef inline int _world_to_grid_coord(double val, double origin) noexcept nogil:
    return <int>floor((val - origin) / CELL_SIZE_VAL + 0.5) + GRID_CENTER_VAL


cpdef tuple world_to_grid(double wx, double wy):
    """Convert Doom world (wx, wy) to integer grid indices (gx, gy)."""
    return (
        _world_to_grid_coord(wx, _map_origin_x),
        _world_to_grid_coord(wy, _map_origin_y),
    )


cpdef tuple grid_to_world(int gx, int gy):
    """Convert integer grid indices (gx, gy) to cell-center Doom world (wx, wy)."""
    return (
        _map_origin_x + (<double>(gx - GRID_CENTER_VAL)) * CELL_SIZE_VAL,
        _map_origin_y + (<double>(gy - GRID_CENTER_VAL)) * CELL_SIZE_VAL,
    )


cdef void bresenham_ray(
    signed char[:, ::1] grid,
    unsigned int[:, ::1] free_stamp,
    unsigned int[:, ::1] occ_stamp,
    unsigned int tick,
    int x0,
    int y0,
    int x1,
    int y1,
    bint mark_occupied,
) noexcept nogil:
    """Trace an integer Bresenham ray from (x0, y0) to (x1, y1), updating log-odds in [-12, 12].

    Deduplicates updates per cell per frame using (free_stamp, occ_stamp) and never marks
    the player's own origin cell (x0, y0) as occupied.
    """
    cdef int dx = x1 - x0 if x1 >= x0 else x0 - x1
    cdef int dy = -(y1 - y0 if y1 >= y0 else y0 - y1)
    cdef int sx = 1 if x0 < x1 else -1
    cdef int sy = 1 if y0 < y1 else -1
    cdef int err = dx + dy
    cdef int e2
    cdef int cx = x0
    cdef int cy = y0
    cdef int val

    while True:
        if cx == x1 and cy == y1:
            if (
                mark_occupied
                and not (cx == x0 and cy == y0)
                and 0 <= cx < GRID_SIZE_VAL
                and 0 <= cy < GRID_SIZE_VAL
            ):
                if occ_stamp[cy, cx] != tick:
                    occ_stamp[cy, cx] = tick
                    val = <int>grid[cy, cx] + L_OCC_VAL
                    if val > LOG_ODDS_MAX_VAL:
                        val = LOG_ODDS_MAX_VAL
                    grid[cy, cx] = <signed char>val
                    _expand_active_bounds(cx, cy)
            break

        if 0 <= cx < GRID_SIZE_VAL and 0 <= cy < GRID_SIZE_VAL:
            if free_stamp[cy, cx] != tick:
                free_stamp[cy, cx] = tick
                val = <int>grid[cy, cx] + L_FREE_VAL
                if val < LOG_ODDS_MIN_VAL:
                    val = LOG_ODDS_MIN_VAL
                grid[cy, cx] = <signed char>val
                _expand_active_bounds(cx, cy)

        e2 = 2 * err
        if e2 >= dy:
            err += dy
            cx += sx
        if e2 <= dx:
            err += dx
            cy += sy


cpdef void reset_episode_state(double start_x=0.0, double start_y=0.0, bint clear_persistent_goals=False):
    """Explicitly reset all per-episode occupancy, planner, combat, pickup, and route state.

    When clear_persistent_goals=True, also clears configured --exit goal and --route waypoints.
    """
    global _map_origin_x, _map_origin_y, _map_initialized, _update_tick
    global _active_min_gx, _active_max_gx, _active_min_gy, _active_max_gy
    global _has_goal, _goal_is_door, _goal_gx, _goal_gy, _door_face_gx, _door_face_gy
    global _last_plan_step, _goal_stuck_count, _goal_progress_step, _goal_best_dist
    global _current_path, _last_frontiers, _current_step_num
    global _pos_hist_count, _pos_hist_head, _recovery_mode, _recovery_timer
    global _recovery_turn_dir, _stuck_cooldown, _use_tried_for_stuck
    global _dead_object_ids, _blacklisted_pickup_ids, _seen_health_pickups, _seen_ammo_pickups, _latest_labels
    global _seen_armor_pickups, _seen_weapon_pickups, _collected_armor, _collected_weapon, _pickup_target_kind, _pickup_start_step
    global _last_killcount, _combat_target_id, _combat_strafe_dir, _combat_strafe_timer
    global _prev_damage_taken, _prev_health, _damage_scan_tics, _damage_scan_cooldown
    global _goal_is_pickup, _goal_is_exit, _pickup_target_id, _pickup_target_is_health, _exit_check_step
    global _route_idx, _route_last_door_done, _route_need_rejoin, _route_rejoin_target_idx
    global _route_rejoin_path, _route_rejoin_plan_step, _route_door_state, _route_door_timer
    global _route_door_retries, _route_door_depth_before, _route_wp_stuck_count
    global _route_last_stuck_wp, _route_failures
    global _has_exit_goal, _route_mode, _route_waypoints
    cdef int y, x
    for y in range(GRID_SIZE_VAL):
        for x in range(GRID_SIZE_VAL):
            _log_odds_view[y, x] = 0
            _nav_grid_view[y, x] = NAV_UNKNOWN_VAL
            _visited_grid_view[y, x] = 0
            _free_stamp_view[y, x] = 0
            _occ_stamp_view[y, x] = 0
            _sill_hits_view[y, x] = 0
            _blacklist_until_view[y, x] = 0
            _door_tried_until_view[y, x] = 0
            _temp_block_until_view[y, x] = 0
            _perm_block_view[y, x] = 0
            _perm_blacklist_view[y, x] = 0
    _update_tick = 0
    _current_step_num = 0
    _map_origin_x = start_x
    _map_origin_y = start_y
    _map_initialized = True
    _active_min_gx = GRID_CENTER_VAL
    _active_max_gx = GRID_CENTER_VAL
    _active_min_gy = GRID_CENTER_VAL
    _active_max_gy = GRID_CENTER_VAL

    _has_goal = False
    _goal_is_door = False
    _goal_is_pickup = False
    _goal_is_exit = False
    _goal_gx = GRID_CENTER_VAL
    _goal_gy = GRID_CENTER_VAL
    _door_face_gx = GRID_CENTER_VAL
    _door_face_gy = GRID_CENTER_VAL
    _last_plan_step = -100
    _goal_stuck_count = 0
    _goal_progress_step = 0
    _goal_best_dist = 1e18
    _current_path = []
    _last_frontiers = []
    _pos_hist_count = 0
    _pos_hist_head = 0
    _recovery_mode = REC_NONE
    _recovery_timer = 0
    _recovery_turn_dir = 1
    _stuck_cooldown = 0
    _use_tried_for_stuck = False
    _dead_object_ids = set()
    _blacklisted_pickup_ids = set()
    _seen_health_pickups = {}
    _seen_ammo_pickups = {}
    _seen_armor_pickups = {}
    _seen_weapon_pickups = {}
    _collected_armor = False
    _collected_weapon = False
    _pickup_target_kind = 0
    _pickup_start_step = 0
    _latest_labels = []
    _last_killcount = 0
    _combat_target_id = -1
    _combat_strafe_dir = 1
    _combat_strafe_timer = 0
    _prev_damage_taken = 0.0
    _prev_health = 100.0
    _damage_scan_tics = 0
    _damage_scan_cooldown = 0
    _pickup_target_id = -1
    _pickup_target_is_health = True
    _exit_check_step = -100
    _route_idx = 0
    _route_last_door_done = -1
    _route_need_rejoin = False
    _route_rejoin_target_idx = -1
    _route_rejoin_path = []
    _route_rejoin_plan_step = -100
    _route_door_state = RDOOR_NONE
    _route_door_timer = 0
    _route_door_retries = 0
    _route_door_depth_before = 0
    _route_wp_stuck_count = 0
    _route_last_stuck_wp = -1
    _route_failures = []
    if clear_persistent_goals:
        _has_exit_goal = False
        _route_mode = False
        _route_waypoints = []


cpdef void reset_occupancy_map(double start_x, double start_y):
    """Reset log-odds, visited, navigation grids, and exploration/route episode state."""
    reset_episode_state(start_x, start_y, False)


cpdef void set_route(list waypoints):
    """Enable route-following mode with waypoints [(wx, wy, action_type, use_angle), ...]."""
    global _route_mode, _route_waypoints
    _route_waypoints = [
        (float(wp[0]), float(wp[1]), int(wp[2]), float(wp[3]))
        for wp in waypoints
    ]
    _route_mode = len(_route_waypoints) > 0


cpdef void clear_route():
    """Disable route-following mode and return to default exploration mode."""
    global _route_mode, _route_waypoints
    _route_mode = False
    _route_waypoints = []


cpdef void set_smooth_mode(bint enabled, double max_turn_deg=12.0):
    """Enable/disable --smooth mode: cap per-tic turn rate and disable SR40 strafe-running."""
    global _smooth_mode, _smooth_max_turn_deg
    _smooth_mode = enabled
    if max_turn_deg > 0.0:
        _smooth_max_turn_deg = max_turn_deg


cpdef dict get_smooth_mode():
    """Return current smooth mode settings."""
    return {
        "enabled": bool(_smooth_mode),
        "max_turn_deg": _smooth_max_turn_deg,
    }


cpdef dict get_route_debug_state():
    """Return current route progress and logged failure points."""
    return {
        "route_mode": bool(_route_mode),
        "wp_index": _route_idx,
        "num_waypoints": len(_route_waypoints),
        "door_state": _route_door_state,
        "rejoining": bool(_route_need_rejoin),
        "failures": list(_route_failures),
    }


cpdef void set_exit_goal(double wx, double wy):
    """Set an optional world (X, Y) exit switch goal (persists across episodes)."""
    global _has_exit_goal, _exit_world_x, _exit_world_y
    _has_exit_goal = True
    _exit_world_x = wx
    _exit_world_y = wy


cpdef void clear_exit_goal():
    """Clear any configured exit goal."""
    global _has_exit_goal
    _has_exit_goal = False


cdef void _rebuild_nav_grid_c() noexcept nogil:
    """In-place C rebuild of _nav_grid_view restricted to the active explored bounding box (+/-2 margin)."""
    cdef int y, x, ny, nx
    cdef int y_lo, y_hi, x_lo, x_hi
    cdef int ay0 = _active_min_gy - 2 if _active_min_gy - 2 > 0 else 0
    cdef int ay1 = _active_max_gy + 2 if _active_max_gy + 2 < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
    cdef int ax0 = _active_min_gx - 2 if _active_min_gx - 2 > 0 else 0
    cdef int ax1 = _active_max_gx + 2 if _active_max_gx + 2 < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
    cdef signed char lo_val

    # Pass 1: base classification with visited-cell traversability safeguard
    for y in range(ay0, ay1 + 1):
        for x in range(ax0, ax1 + 1):
            lo_val = _log_odds_view[y, x]
            if lo_val <= NAV_THRES_FREE:
                _nav_grid_view[y, x] = NAV_FREE_VAL
            elif lo_val >= NAV_THRES_OCC:
                if _visited_grid_view[y, x] != 0:
                    _nav_grid_view[y, x] = NAV_FREE_VAL
                else:
                    _nav_grid_view[y, x] = NAV_OCCUPIED_VAL
            else:
                if _visited_grid_view[y, x] != 0:
                    _nav_grid_view[y, x] = NAV_FREE_VAL
                else:
                    _nav_grid_view[y, x] = NAV_UNKNOWN_VAL

    # Pass 2: 1-cell C-space inflation around unvisited raw occupied cells (only inflate FREE cells, never UNKNOWN!)
    for y in range(ay0, ay1 + 1):
        for x in range(ax0, ax1 + 1):
            if _nav_grid_view[y, x] == NAV_OCCUPIED_VAL:
                y_lo = y - 1 if y > 0 else 0
                y_hi = y + 1 if y + 1 < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
                x_lo = x - 1 if x > 0 else 0
                x_hi = x + 1 if x + 1 < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
                for ny in range(y_lo, y_hi + 1):
                    for nx in range(x_lo, x_hi + 1):
                        if _nav_grid_view[ny, nx] == NAV_FREE_VAL:
                            _nav_grid_view[ny, nx] = NAV_INFLATED_VAL


cpdef cnp.ndarray[cnp.uint8_t, ndim=2] build_nav_grid():
    """Classify log_odds_grid into UNKNOWN(0)/FREE(1)/RAW_OCC(2)/INFLATED(3) with 1-cell inflation.

    Safeguard: cells the player has physically stood in (_visited_grid_view == 1) are treated
    as traversable (never left as NAV_OCCUPIED). Raw log-odds conflicts are still tracked
    separately in get_occupancy_stats()['visited_raw_occ_conflicts'] without the override.
    """
    with nogil:
        _rebuild_nav_grid_c()
    return _nav_grid_arr.copy()


cpdef cnp.ndarray[cnp.uint8_t, ndim=2] get_nav_grid():
    """Return a copy of the current 320x320 nav grid (0=Unknown, 1=Free, 2=RawOcc, 3=Inflated)."""
    return _nav_grid_arr.copy()


cpdef cnp.ndarray[cnp.uint8_t, ndim=2] get_visited_grid():
    """Return a copy of the 320x320 uint8 visited-cell mask (1 = player stood in cell)."""
    return _visited_grid_arr.copy()


cpdef cnp.ndarray[cnp.int8_t, ndim=2] get_log_odds_grid():
    """Return a copy of the raw 320x320 int8 log-odds grid in [-12, +12]."""
    return _log_odds_arr.copy()


cpdef dict get_occupancy_stats():
    """Return exact cell counts from nav_grid (bounded scan over active region + arithmetic unknown)."""
    cdef int y, x
    cdef int ay0 = _active_min_gy - 2 if _active_min_gy - 2 > 0 else 0
    cdef int ay1 = _active_max_gy + 2 if _active_max_gy + 2 < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
    cdef int ax0 = _active_min_gx - 2 if _active_min_gx - 2 > 0 else 0
    cdef int ax1 = _active_max_gx + 2 if _active_max_gx + 2 < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
    cdef int scanned = (ay1 - ay0 + 1) * (ax1 - ax0 + 1)
    cdef int free_cnt = 0
    cdef int raw_occ_cnt = 0
    cdef int inf_cnt = 0
    cdef int unk_cnt = GRID_CELLS_VAL - scanned
    cdef int visited_cnt = 0
    cdef int conflict_cnt = 0
    cdef unsigned char v
    for y in range(ay0, ay1 + 1):
        for x in range(ax0, ax1 + 1):
            v = _nav_grid_view[y, x]
            if v == NAV_FREE_VAL:
                free_cnt += 1
            elif v == NAV_OCCUPIED_VAL:
                raw_occ_cnt += 1
            elif v == NAV_INFLATED_VAL:
                inf_cnt += 1
            else:
                unk_cnt += 1
            if _visited_grid_view[y, x] != 0:
                visited_cnt += 1
                if _log_odds_view[y, x] >= NAV_THRES_OCC:
                    conflict_cnt += 1
    return {
        "free_cells": free_cnt,
        "raw_occupied_cells": raw_occ_cnt,
        "inflated_cells": inf_cnt,
        "occupied_cells": raw_occ_cnt + inf_cnt,
        "unknown_cells": unk_cnt,
        "visited_cells": visited_cnt,
        "visited_raw_occ_conflicts": conflict_cnt,
    }


cpdef list detect_window_sills(
    const unsigned char[:, ::1] depth_buf,
    const unsigned char[:, ::1] labels_buf,
    double player_x,
    double player_y,
    double angle_deg,
    const unsigned char[::1] dynamic_label_mask=None,
    double depth_scale=DEPTH_SCALE_DEFAULT,
    double fov_deg=FOV_X_DEG_DEFAULT,
):
    """Detect waist-high impassable window sills from vertical depth steps below the horizon.

    In Freedoom2/Doom, static walls have labels_buf == 0 (floor flats == 1). A waist-high
    window sill shows a far eye-level wall/opening (band [0.42, 0.52]) directly above a much
    closer vertical static wall strip (band [0.53, 0.75], >= 6 px tall, rising above row 0.58*H)
    with depth step (d_eye - d_sill) >= 12 ticks (~85 Doom units, far larger than climbable stairs).

    Returns a list of (sill_world_x, sill_world_y, grid_x, grid_y) detections.
    """
    cdef int h = depth_buf.shape[0]
    cdef int w = depth_buf.shape[1]
    if h <= 0 or w <= 0 or labels_buf.shape[0] != h or labels_buf.shape[1] != w:
        return []
    cdef bint has_mask = dynamic_label_mask is not None and dynamic_label_mask.shape[0] >= 256
    cdef int y_eye0 = <int>(HORIZON_TOP_FRAC_DEFAULT * h)
    cdef int y_eye1 = <int>(HORIZON_BOT_FRAC_DEFAULT * h)
    cdef int y_low0 = y_eye1
    cdef int y_low1 = <int>(0.75 * h)
    cdef int y_top_limit = <int>(0.55 * h)
    cdef int min_wall_run = 10 if h >= 100 else 5
    if y_low1 > h:
        y_low1 = h
    cdef int wall_sat = 63 if w <= 160 else (127 if w <= 320 else DEPTH_MAX_RAW)

    cdef double theta = angle_deg * (M_PI / 180.0)
    cdef double fwd_x = cos(theta)
    cdef double fwd_y = sin(theta)
    cdef double right_x = sin(theta)
    cdef double right_y = -cos(theta)
    cdef double half_w = 0.5 * w
    cdef double tan_half_fov = tan(0.5 * fov_deg * (M_PI / 180.0))

    cdef int u, y, min_d, min_y, run_len, eye_d
    cdef int gx_s, gy_s
    cdef unsigned char d, lbl_val
    cdef double x_ndc, z_c, x_c, swx, swy
    cdef list detections = []

    for u in range(w):
        eye_d = 0
        for y in range(y_eye0, y_eye1):
            lbl_val = labels_buf[y, u]
            if lbl_val != 0:
                continue
            if has_mask and dynamic_label_mask[lbl_val] != 0:
                continue
            d = depth_buf[y, u]
            if d > 0 and d > eye_d:
                eye_d = d
        if eye_d < 36:
            continue

        min_d = 256
        min_y = y_low1
        for y in range(y_low0, y_low1):
            lbl_val = labels_buf[y, u]
            if lbl_val != 0:
                continue
            if has_mask and dynamic_label_mask[lbl_val] != 0:
                continue
            d = depth_buf[y, u]
            if 4 <= d <= 24 and d < min_d:
                min_d = d
                min_y = y

        if min_d == 256 or min_y > y_top_limit:
            continue
        if (eye_d if eye_d <= wall_sat else wall_sat) - min_d < 16:
            continue

        run_len = 0
        for y in range(y_low0, y_low1):
            if labels_buf[y, u] == 0:
                d = depth_buf[y, u]
                if d >= min_d - 1 and d <= min_d + 1:
                    run_len += 1
        if run_len < min_wall_run:
            continue

        z_c = (<double>min_d + DEPTH_OFFSET_DEFAULT) * depth_scale
        x_ndc = ((<double>u + 0.5) - half_w) / half_w
        x_c = z_c * x_ndc * tan_half_fov
        swx = player_x + z_c * fwd_x + x_c * right_x
        swy = player_y + z_c * fwd_y + x_c * right_y
        gx_s = _world_to_grid_coord(swx, _map_origin_x)
        gy_s = _world_to_grid_coord(swy, _map_origin_y)
        detections.append((swx, swy, gx_s, gy_s))

    return detections


cdef void _mark_window_sills_explore(
    const unsigned char[:, ::1] depth_buf,
    const unsigned char[:, ::1] labels_buf,
    double px,
    double py,
    double angle_deg,
    const unsigned char[::1] dyn_mask,
):
    """Temporarily discourage persistently detected waist-high window sills in exploration mode."""
    cdef list sills = detect_window_sills(depth_buf, labels_buf, px, py, angle_deg, dyn_mask)
    cdef int gx_s, gy_s, hits
    for _, _, gx_s, gy_s in sills:
        if 0 <= gx_s < GRID_SIZE_VAL and 0 <= gy_s < GRID_SIZE_VAL:
            if _visited_grid_view[gy_s, gx_s] != 0:
                continue
            if _door_tried_until_view[gy_s, gx_s] > _current_step_num:
                continue
            hits = <int>_sill_hits_view[gy_s, gx_s] + 1
            if hits > 250:
                hits = 250
            _sill_hits_view[gy_s, gx_s] = <unsigned char>hits
            if hits >= 4:
                _temp_block_until_view[gy_s, gx_s] = _current_step_num + 400


cpdef dict update_occupancy_map(
    const unsigned char[:, ::1] depth_buf,
    const unsigned char[:, ::1] labels_buf,
    object labels_meta,
    cnp.ndarray[cnp.float64_t, ndim=1] game_vars,
):
    """Project depth_buf to world space, raycast into log_odds_grid, and refresh nav_grid."""
    global _update_tick, _latest_labels
    if game_vars is None or game_vars.shape[0] <= GV_ANGLE:
        raise ValueError("game_vars must contain at least 5 elements (up to ANGLE)")

    cdef double px = game_vars[GV_POSITION_X]
    cdef double py = game_vars[GV_POSITION_Y]
    cdef double angle_deg = game_vars[GV_ANGLE]

    if not _map_initialized:
        reset_occupancy_map(px, py)

    # Cache visible labels and remember seen health/ammo pickups
    _latest_labels = list(labels_meta) if labels_meta is not None else []
    cdef object lbl
    cdef str lname
    cdef int oid
    cdef double ox, oy
    for lbl in _latest_labels:
        lname = lbl.object_name
        oid = <int>lbl.object_id
        ox = <double>lbl.object_position_x
        oy = <double>lbl.object_position_y
        if oid not in _blacklisted_pickup_ids:
            if lname in HEALTH_PICKUP_NAMES:
                _seen_health_pickups[oid] = (ox, oy, lname)
            if lname in AMMO_PICKUP_NAMES:
                _seen_ammo_pickups[oid] = (ox, oy, lname)
            if lname in ARMOR_PICKUP_NAMES:
                _seen_armor_pickups[oid] = (ox, oy, lname)
            if lname in WEAPON_PICKUP_NAMES:
                _seen_weapon_pickups[oid] = (ox, oy, lname)

    cdef int w_in = depth_buf.shape[1]
    cdef int i, lval
    cdef double[::1] wx_view
    cdef double[::1] wy_view
    cdef unsigned char[::1] hit_view
    cdef unsigned char[::1] valid_view
    cdef bint use_work = (w_in <= PROJ_BUF_CAP)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out_wx_arr
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out_wy_arr
    cdef cnp.ndarray[cnp.uint8_t, ndim=1] out_hit_arr
    cdef cnp.ndarray[cnp.uint8_t, ndim=1] out_valid_arr

    # Reuse module-level 256-entry dynamic label lookup mask (zero per-tic allocation)
    for i in range(256):
        _work_dyn_mask_view[i] = 0
    if labels_meta is not None:
        for lbl in _latest_labels:
            lval = <int>lbl.value
            if 0 <= lval < 256:
                _work_dyn_mask_view[lval] = 1

    if use_work:
        wx_view = _work_wx_view
        wy_view = _work_wy_view
        hit_view = _work_hit_view
        valid_view = _work_valid_view
    else:
        out_wx_arr = np.empty(w_in, dtype=np.float64)
        out_wy_arr = np.empty(w_in, dtype=np.float64)
        out_hit_arr = np.empty(w_in, dtype=np.uint8)
        out_valid_arr = np.empty(w_in, dtype=np.uint8)
        wx_view = out_wx_arr
        wy_view = out_wy_arr
        hit_view = out_hit_arr
        valid_view = out_valid_arr

    cdef int gx_p = _world_to_grid_coord(px, _map_origin_x)
    cdef int gy_p = _world_to_grid_coord(py, _map_origin_y)
    cdef int u, gx_h, gy_h
    cdef bint is_hit
    cdef unsigned int tick

    if 0 <= gx_p < GRID_SIZE_VAL and 0 <= gy_p < GRID_SIZE_VAL:
        _visited_grid_view[gy_p, gx_p] = 1
        _expand_active_bounds(gx_p, gy_p)

    _update_tick += 1
    if _update_tick == 0:
        _free_stamp_arr.fill(0)
        _occ_stamp_arr.fill(0)
        _update_tick = 1
    tick = _update_tick

    with nogil:
        _project_depth_c(
            depth_buf,
            labels_buf,
            px,
            py,
            angle_deg,
            _work_dyn_mask_view,
            True,
            DEPTH_SCALE_DEFAULT,
            FOV_X_DEG_DEFAULT,
            HORIZON_TOP_FRAC_DEFAULT,
            HORIZON_BOT_FRAC_DEFAULT,
            wx_view,
            wy_view,
            hit_view,
            valid_view,
        )
        for u in range(w_in):
            if valid_view[u] == 0:
                continue
            gx_h = _world_to_grid_coord(wx_view[u], _map_origin_x)
            gy_h = _world_to_grid_coord(wy_view[u], _map_origin_y)
            is_hit = hit_view[u] != 0
            bresenham_ray(
                _log_odds_view,
                _free_stamp_view,
                _occ_stamp_view,
                tick,
                gx_p,
                gy_p,
                gx_h,
                gy_h,
                is_hit,
            )
        _rebuild_nav_grid_c()
    if not _route_mode:
        _mark_window_sills_explore(depth_buf, labels_buf, px, py, angle_deg, _work_dyn_mask_view)
    return {}


cdef inline bint _is_passable(int x, int y) noexcept nogil:
    cdef unsigned char v
    if x < 0 or x >= GRID_SIZE_VAL or y < 0 or y >= GRID_SIZE_VAL:
        return False
    if _perm_block_view[y, x] != 0 and _visited_grid_view[y, x] == 0:
        return False
    if _temp_block_until_view[y, x] > _current_step_num and _visited_grid_view[y, x] == 0:
        return False
    v = _nav_grid_view[y, x]
    return v == NAV_FREE_VAL or v == NAV_INFLATED_VAL


cdef inline double _octile_h(int x0, int y0, int x1, int y1) noexcept nogil:
    cdef int dx = x1 - x0 if x1 >= x0 else x0 - x1
    cdef int dy = y1 - y0 if y1 >= y0 else y0 - y1
    cdef int mn = dx if dx < dy else dy
    return <double>(dx + dy) + (SQRT2_VAL - 2.0) * <double>mn


cdef inline void _heap_push(
    double[::1] hf,
    int[::1] hn,
    int* hsize_ptr,
    double f_val,
    int node,
) noexcept nogil:
    cdef int idx = hsize_ptr[0] + 1
    cdef int parent
    if idx >= HEAP_CAP_VAL:
        return
    hsize_ptr[0] = idx
    hf[idx] = f_val
    hn[idx] = node
    while idx > 1:
        parent = idx >> 1
        if hf[idx] < hf[parent]:
            hf[idx] = hf[parent]
            hn[idx] = hn[parent]
            hf[parent] = f_val
            hn[parent] = node
            idx = parent
        else:
            break


cdef inline int _heap_pop(
    double[::1] hf,
    int[::1] hn,
    int* hsize_ptr,
) noexcept nogil:
    cdef int sz = hsize_ptr[0]
    cdef int top_node = hn[1]
    cdef double last_f = hf[sz]
    cdef int last_n = hn[sz]
    cdef int idx = 1
    cdef int left, right, smallest
    sz -= 1
    hsize_ptr[0] = sz
    if sz > 0:
        while True:
            left = idx << 1
            if left > sz:
                break
            right = left + 1
            smallest = left
            if right <= sz and hf[right] < hf[left]:
                smallest = right
            if hf[smallest] < last_f:
                hf[idx] = hf[smallest]
                hn[idx] = hn[smallest]
                idx = smallest
            else:
                break
        hf[idx] = last_f
        hn[idx] = last_n
    return top_node


cdef int _astar_search_c(
    int sx,
    int sy,
    int gx,
    int gy,
    double* out_cost,
) noexcept nogil:
    """8-connected A* with binary min-heap and strict no-corner-cutting.

    Returns path length stored in reverse inside _astar_path_view[0..path_len-1],
    or 0 if unreachable.
    """
    global _astar_stamp
    cdef int i, k, cur, cx, cy, nx, ny, nidx, ddx, ddy
    cdef int start_idx = sy * GRID_SIZE_VAL + sx
    cdef int goal_idx = gy * GRID_SIZE_VAL + gx
    cdef int heap_size = 0
    cdef unsigned int stamp
    cdef double cur_g, step_cost, tent_g, f_val
    cdef int[8] dx_arr
    cdef int[8] dy_arr
    cdef double[8] base_cost

    out_cost[0] = -1.0
    if not _is_passable(sx, sy) or not _is_passable(gx, gy):
        return 0
    if start_idx == goal_idx:
        _astar_path_view[0] = start_idx
        out_cost[0] = 0.0
        return 1

    dx_arr[0] = 1;  dy_arr[0] = 0;  base_cost[0] = 1.0
    dx_arr[1] = -1; dy_arr[1] = 0;  base_cost[1] = 1.0
    dx_arr[2] = 0;  dy_arr[2] = 1;  base_cost[2] = 1.0
    dx_arr[3] = 0;  dy_arr[3] = -1; base_cost[3] = 1.0
    dx_arr[4] = 1;  dy_arr[4] = 1;  base_cost[4] = SQRT2_VAL
    dx_arr[5] = 1;  dy_arr[5] = -1; base_cost[5] = SQRT2_VAL
    dx_arr[6] = -1; dy_arr[6] = 1;  base_cost[6] = SQRT2_VAL
    dx_arr[7] = -1; dy_arr[7] = -1; base_cost[7] = SQRT2_VAL

    _astar_stamp += 1
    if _astar_stamp == 0:
        for i in range(GRID_CELLS_VAL):
            _astar_seen_view[i] = 0
            _astar_closed_view[i] = 0
        _astar_stamp = 1
    stamp = _astar_stamp

    _astar_seen_view[start_idx] = stamp
    _astar_g_view[start_idx] = 0.0
    _astar_parent_view[start_idx] = -1
    _heap_push(_heap_f_view, _heap_node_view, &heap_size, _octile_h(sx, sy, gx, gy), start_idx)

    while heap_size > 0:
        cur = _heap_pop(_heap_f_view, _heap_node_view, &heap_size)
        if _astar_closed_view[cur] == stamp:
            continue
        _astar_closed_view[cur] = stamp

        if cur == goal_idx:
            out_cost[0] = _astar_g_view[cur]
            i = 0
            while cur != -1 and i < GRID_CELLS_VAL:
                _astar_path_view[i] = cur
                i += 1
                cur = _astar_parent_view[cur]
            return i

        cy = cur // GRID_SIZE_VAL
        cx = cur - cy * GRID_SIZE_VAL
        cur_g = _astar_g_view[cur]

        for k in range(8):
            ddx = dx_arr[k]
            ddy = dy_arr[k]
            nx = cx + ddx
            ny = cy + ddy
            if not _is_passable(nx, ny):
                continue
            # Strict no-corner-cutting on diagonal moves
            if k >= 4:
                if not _is_passable(cx + ddx, cy) or not _is_passable(cx, cy + ddy):
                    continue
            nidx = ny * GRID_SIZE_VAL + nx
            if _astar_closed_view[nidx] == stamp:
                continue
            step_cost = base_cost[k]
            if _nav_grid_view[ny, nx] == NAV_INFLATED_VAL:
                step_cost *= INFLATED_COST_MULT
            tent_g = cur_g + step_cost
            if _astar_seen_view[nidx] != stamp or tent_g < _astar_g_view[nidx]:
                _astar_seen_view[nidx] = stamp
                _astar_g_view[nidx] = tent_g
                _astar_parent_view[nidx] = cur
                f_val = tent_g + _octile_h(nx, ny, gx, gy)
                _heap_push(_heap_f_view, _heap_node_view, &heap_size, f_val, nidx)

    return 0


cpdef tuple astar_path(int sx, int sy, int gx, int gy):
    """Run 8-connected A* with binary heap and no corner cutting. Returns (path_list, cost)."""
    cdef double cost = -1.0
    cdef int plen
    cdef int i, idx, px, py
    with nogil:
        plen = _astar_search_c(sx, sy, gx, gy, &cost)
    if plen <= 0:
        return ([], -1.0)
    cdef list path = []
    for i in range(plen - 1, -1, -1):
        idx = _astar_path_view[i]
        py = idx // GRID_SIZE_VAL
        px = idx - py * GRID_SIZE_VAL
        path.append((px, py))
    return (path, cost)


cpdef tuple detect_frontiers(int min_cluster_size=2):
    """Detect frontier cells and cluster them via 8-connected BFS in Cython.

    Returns (clusters, all_frontiers) where:
      - clusters: list of (goal_gx, goal_gy, cluster_size)
      - all_frontiers: list of (gx, gy) for visualization
    """
    cdef int y, x, ny, nx, qhead, qtail, cur, cx, cy, i
    cdef unsigned char v
    cdef bint is_front
    cdef double sum_x, sum_y, mean_x, mean_y, dist2, best_dist2
    cdef int best_x, best_y, csize
    cdef int ay0 = _active_min_gy - 2 if _active_min_gy - 2 > 1 else 1
    cdef int ay1 = _active_max_gy + 2 if _active_max_gy + 2 < GRID_SIZE_VAL - 1 else GRID_SIZE_VAL - 2
    cdef int ax0 = _active_min_gx - 2 if _active_min_gx - 2 > 1 else 1
    cdef int ax1 = _active_max_gx + 2 if _active_max_gx + 2 < GRID_SIZE_VAL - 1 else GRID_SIZE_VAL - 2
    cdef list all_frontiers = []
    cdef list raw_clusters = []
    cdef list filtered_clusters = []

    with nogil:
        for y in range(ay0, ay1 + 1):
            for x in range(ax0, ax1 + 1):
                _frontier_mask_view[y, x] = 0
                _cluster_vis_view[y, x] = 0
        for y in range(ay0, ay1 + 1):
            for x in range(ax0, ax1 + 1):
                v = _nav_grid_view[y, x]
                if v == NAV_FREE_VAL or v == NAV_INFLATED_VAL:
                    if (
                        _nav_grid_view[y - 1, x] == NAV_UNKNOWN_VAL
                        or _nav_grid_view[y + 1, x] == NAV_UNKNOWN_VAL
                        or _nav_grid_view[y, x - 1] == NAV_UNKNOWN_VAL
                        or _nav_grid_view[y, x + 1] == NAV_UNKNOWN_VAL
                    ):
                        _frontier_mask_view[y, x] = 1

    for y in range(ay0, ay1 + 1):
        for x in range(ax0, ax1 + 1):
            if _frontier_mask_view[y, x] == 0:
                continue
            all_frontiers.append((x, y))
            if _cluster_vis_view[y, x] != 0:
                continue

            qhead = 0
            qtail = 0
            _bfs_queue_view[qtail] = y * GRID_SIZE_VAL + x
            qtail += 1
            _cluster_vis_view[y, x] = 1
            sum_x = 0.0
            sum_y = 0.0

            while qhead < qtail:
                cur = _bfs_queue_view[qhead]
                qhead += 1
                cy = cur // GRID_SIZE_VAL
                cx = cur - cy * GRID_SIZE_VAL
                sum_x += <double>cx
                sum_y += <double>cy
                for ny in range(cy - 1, cy + 2):
                    if ny <= 0 or ny >= GRID_SIZE_VAL - 1:
                        continue
                    for nx in range(cx - 1, cx + 2):
                        if nx <= 0 or nx >= GRID_SIZE_VAL - 1:
                            continue
                        if _frontier_mask_view[ny, nx] != 0 and _cluster_vis_view[ny, nx] == 0:
                            _cluster_vis_view[ny, nx] = 1
                            _bfs_queue_view[qtail] = ny * GRID_SIZE_VAL + nx
                            qtail += 1

            csize = qtail
            mean_x = sum_x / <double>csize
            mean_y = sum_y / <double>csize
            best_x = x
            best_y = y
            best_dist2 = 1e18
            # Snap centroid to closest member cell, preferring NAV_FREE over NAV_INFLATED
            for i in range(csize):
                cur = _bfs_queue_view[i]
                cy = cur // GRID_SIZE_VAL
                cx = cur - cy * GRID_SIZE_VAL
                dist2 = (<double>cx - mean_x) * (<double>cx - mean_x) + (<double>cy - mean_y) * (<double>cy - mean_y)
                if _nav_grid_view[cy, cx] == NAV_INFLATED_VAL:
                    dist2 += 4.0
                if dist2 < best_dist2:
                    best_dist2 = dist2
                    best_x = cx
                    best_y = cy
            raw_clusters.append((best_x, best_y, csize))
            if csize >= min_cluster_size:
                filtered_clusters.append((best_x, best_y, csize))

    if filtered_clusters:
        return (filtered_clusters, all_frontiers)
    return (raw_clusters, all_frontiers)


cdef void _blacklist_area(int gx, int gy, int radius, int until_step) noexcept nogil:
    cdef int y, x
    cdef int y_lo = gy - radius if gy - radius >= 0 else 0
    cdef int y_hi = gy + radius if gy + radius < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
    cdef int x_lo = gx - radius if gx - radius >= 0 else 0
    cdef int x_hi = gx + radius if gx + radius < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
    for y in range(y_lo, y_hi + 1):
        for x in range(x_lo, x_hi + 1):
            if _blacklist_until_view[y, x] < until_step:
                _blacklist_until_view[y, x] = until_step


cdef void _perm_blacklist_area(int gx, int gy, int radius) noexcept nogil:
    cdef int y, x
    cdef int y_lo = gy - radius if gy - radius >= 0 else 0
    cdef int y_hi = gy + radius if gy + radius < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
    cdef int x_lo = gx - radius if gx - radius >= 0 else 0
    cdef int x_hi = gx + radius if gx + radius < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
    for y in range(y_lo, y_hi + 1):
        for x in range(x_lo, x_hi + 1):
            _perm_blacklist_view[y, x] = 1


cdef void _mark_door_tried(int gx, int gy, int radius, int until_step) noexcept nogil:
    cdef int y, x
    cdef int y_lo = gy - radius if gy - radius >= 0 else 0
    cdef int y_hi = gy + radius if gy + radius < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
    cdef int x_lo = gx - radius if gx - radius >= 0 else 0
    cdef int x_hi = gx + radius if gx + radius < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
    for y in range(y_lo, y_hi + 1):
        for x in range(x_lo, x_hi + 1):
            if _door_tried_until_view[y, x] < until_step:
                _door_tried_until_view[y, x] = until_step


cdef bint _frontier_still_has_unknown(int gx, int gy) noexcept nogil:
    cdef int y, x
    cdef int y_lo = gy - 2 if gy - 2 >= 0 else 0
    cdef int y_hi = gy + 2 if gy + 2 < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
    cdef int x_lo = gx - 2 if gx - 2 >= 0 else 0
    cdef int x_hi = gx + 2 if gx + 2 < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
    for y in range(y_lo, y_hi + 1):
        for x in range(x_lo, x_hi + 1):
            if _nav_grid_view[y, x] == NAV_UNKNOWN_VAL:
                return True
    return False


cdef inline double _wrap_angle_deg(double deg) noexcept nogil:
    while deg > 180.0:
        deg -= 360.0
    while deg <= -180.0:
        deg += 360.0
    return deg


cdef tuple _select_door_candidate(int gx_p, int gy_p, int step):
    """Find a door-like raw-occupied obstacle adjacent to passable space when no frontiers remain.

    Returns (stand_gx, stand_gy, door_gx, door_gy, path) or None.
    """
    cdef int y, x, k, ax, ay, bx, by, bx2, by2, side_walls, tdx, tdy, sx1, sy1, sx2, sy2
    cdef int[4] ddx
    cdef int[4] ddy
    cdef double h_dist, score, best_score, p_cost
    cdef bint has_unk_behind, is_recessed
    cdef list candidates = []
    cdef list path, best_path = []
    cdef tuple best_cand = None

    ddx[0] = 1;  ddy[0] = 0
    ddx[1] = -1; ddy[1] = 0
    ddx[2] = 0;  ddy[2] = 1
    ddx[3] = 0;  ddy[3] = -1

    for y in range(4, GRID_SIZE_VAL - 4):
        for x in range(4, GRID_SIZE_VAL - 4):
            if _nav_grid_view[y, x] != NAV_OCCUPIED_VAL:
                continue
            if _door_tried_until_view[y, x] > step:
                continue
            for k in range(4):
                ax = x + ddx[k]
                ay = y + ddy[k]
                if not _is_passable(ax, ay):
                    continue
                # Opposite side of wall (door leads into unknown space)
                bx = x - ddx[k]
                by = y - ddy[k]
                bx2 = x - 2 * ddx[k]
                by2 = y - 2 * ddy[k]
                has_unk_behind = (
                    _nav_grid_view[by, bx] == NAV_UNKNOWN_VAL
                    and _nav_grid_view[by2, bx2] == NAV_UNKNOWN_VAL
                )
                # Check if flanked by side walls in front (recessed doorway / alcove)
                tdx = -ddy[k]
                tdy = ddx[k]
                side_walls = 0
                for dist_s in range(2, 5):
                    sx1 = ax + dist_s * tdx
                    sy1 = ay + dist_s * tdy
                    if 0 <= sx1 < GRID_SIZE_VAL and 0 <= sy1 < GRID_SIZE_VAL and _nav_grid_view[sy1, sx1] == NAV_OCCUPIED_VAL:
                        side_walls += 1
                        break
                for dist_s in range(2, 5):
                    sx2 = ax - dist_s * tdx
                    sy2 = ay - dist_s * tdy
                    if 0 <= sx2 < GRID_SIZE_VAL and 0 <= sy2 < GRID_SIZE_VAL and _nav_grid_view[sy2, sx2] == NAV_OCCUPIED_VAL:
                        side_walls += 1
                        break
                is_recessed = (side_walls == 2)
                h_dist = _octile_h(gx_p, gy_p, ax, ay)
                # Strongly prefer recessed doorway alcoves with unknown space behind them
                score = h_dist - (35.0 if is_recessed else 0.0) - (15.0 if has_unk_behind else 0.0)
                candidates.append((score, ax, ay, x, y, has_unk_behind, is_recessed))
                break

    if not candidates:
        return None

    candidates.sort()
    # Deduplicate spatially so we test distinct wall/door faces (at least 5 cells apart)
    cdef list distinct = []
    cdef bint too_close
    for cand in candidates:
        too_close = False
        for d_item in distinct:
            if abs(cand[3] - d_item[3]) <= 5 and abs(cand[4] - d_item[4]) <= 5:
                too_close = True
                break
        if not too_close:
            distinct.append(cand)
            if len(distinct) >= 12:
                break

    best_score = 1e18
    for cand in distinct:
        ax = cand[1]
        ay = cand[2]
        x = cand[3]
        y = cand[4]
        has_unk_behind = cand[5]
        is_recessed = cand[6]
        path, p_cost = astar_path(gx_p, gy_p, ax, ay)
        if p_cost < 0.0:
            _mark_door_tried(x, y, 3, step + 300)
            continue
        score = p_cost * (0.45 if is_recessed else 1.0) * (0.75 if has_unk_behind else 1.0)
        if score < best_score:
            best_score = score
            best_path = path
            best_cand = (ax, ay, x, y, best_path)

    return best_cand


cdef tuple _find_nearest_passable(int gx, int gy, int max_r):
    """Find the closest passable cell to (gx, gy) within Chebyshev radius max_r."""
    cdef int r, dy, dx, nx, ny
    cdef double best_d2 = 1e18
    cdef double d2
    cdef int bx = -1, by = -1
    if _is_passable(gx, gy):
        return (gx, gy)
    for r in range(1, max_r + 1):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if abs(dx) != r and abs(dy) != r:
                    continue
                nx = gx + dx
                ny = gy + dy
                if _is_passable(nx, ny):
                    d2 = <double>(dx * dx + dy * dy)
                    if _nav_grid_view[ny, nx] == NAV_INFLATED_VAL:
                        d2 += 0.5
                    if d2 < best_d2:
                        best_d2 = d2
                        bx = nx
                        by = ny
        if bx >= 0:
            return (bx, by)
    return None


cdef tuple _select_pickup_from_pool(
    int gx_p,
    int gy_p,
    dict pool,
    object allowed_names=None,
    int max_path_len=16,
):
    """Find the closest reachable seen pickup from pool within max_path_len A* steps."""
    if not pool:
        return None
    cdef list cands = []
    cdef int oid, pgx, pgy
    cdef double ox, oy, best_cost = 1e18, cand_cost
    cdef tuple near, best_res = None
    cdef list path
    for oid, val in pool.items():
        if allowed_names is not None and val[2] not in allowed_names:
            continue
        ox, oy = val[0], val[1]
        pgx = _world_to_grid_coord(ox, _map_origin_x)
        pgy = _world_to_grid_coord(oy, _map_origin_y)
        near = _find_nearest_passable(pgx, pgy, 2)
        if near is None:
            continue
        cands.append((_octile_h(gx_p, gy_p, near[0], near[1]), near[0], near[1], oid))
    if not cands:
        return None
    cands.sort()
    for _, pgx, pgy, oid in cands[:8]:
        path, cand_cost = astar_path(gx_p, gy_p, pgx, pgy)
        if cand_cost >= 0.0 and len(path) <= max_path_len and cand_cost < best_cost:
            best_cost = cand_cost
            best_res = (pgx, pgy, oid, path)
    return best_res


cdef tuple _select_pickup_goal(int gx_p, int gy_p, bint want_health):
    """Find the closest reachable seen pickup of the requested type.

    Returns (pgx, pgy, oid, path) or None.
    """
    cdef dict pool = _seen_health_pickups if want_health else _seen_ammo_pickups
    if not pool:
        return None
    cdef list cands = []
    cdef int oid, pgx, pgy
    cdef double ox, oy, best_cost = 1e18, cand_cost
    cdef tuple near, best_res = None
    cdef list path
    for oid, val in pool.items():
        ox, oy = val[0], val[1]
        pgx = _world_to_grid_coord(ox, _map_origin_x)
        pgy = _world_to_grid_coord(oy, _map_origin_y)
        near = _find_nearest_passable(pgx, pgy, 2)
        if near is None:
            continue
        cands.append((_octile_h(gx_p, gy_p, near[0], near[1]), near[0], near[1], oid))
    if not cands:
        return None
    cands.sort()
    for _, pgx, pgy, oid in cands[:8]:
        path, cand_cost = astar_path(gx_p, gy_p, pgx, pgy)
        if cand_cost >= 0.0 and cand_cost < best_cost:
            best_cost = cand_cost
            best_res = (pgx, pgy, oid, path)
    return best_res


cdef tuple _select_exit_path(int gx_p, int gy_p):
    """Check if a known A* path exists to the configured --exit world (X, Y) goal.

    Returns (egx, egy, path) or None.
    """
    if not _has_exit_goal:
        return None
    cdef int egx = _world_to_grid_coord(_exit_world_x, _map_origin_x)
    cdef int egy = _world_to_grid_coord(_exit_world_y, _map_origin_y)
    cdef tuple near = _find_nearest_passable(egx, egy, 2)
    if near is None:
        return None
    cdef list path
    cdef double cost
    path, cost = astar_path(gx_p, gy_p, near[0], near[1])
    if cost < 0.0 or not path:
        return None
    return (near[0], near[1], path)


cpdef dict get_planner_debug_state():
    """Return current frontiers, goal, and A* path for debug PNG visualization."""
    return {
        "frontiers": list(_last_frontiers),
        "goal": (_goal_gx, _goal_gy) if _has_goal else None,
        "goal_is_door": bool(_goal_is_door),
        "goal_is_pickup": bool(_goal_is_pickup),
        "goal_is_exit": bool(_goal_is_exit),
        "path": list(_current_path),
    }


cpdef dict get_agent_diagnostics():
    """Return a structured snapshot of internal agent state for live watch overlays and tests."""
    cdef str goal_kind = "none"
    if _has_goal:
        if _goal_is_exit:
            goal_kind = "exit"
        elif _goal_is_door:
            goal_kind = "door"
        elif _goal_is_pickup:
            goal_kind = "pickup"
        elif _route_mode:
            goal_kind = "waypoint"
        else:
            goal_kind = "frontier"
    return {
        "mode": "route" if _route_mode else "explore",
        "step": _current_step_num,
        "goal_kind": goal_kind,
        "goal": (_goal_gx, _goal_gy) if _has_goal else None,
        "path_len": len(_current_path),
        "frontier_count": len(_last_frontiers),
        "recovery_mode": _recovery_mode,
        "route_wp_index": _route_idx if _route_mode else None,
        "route_num_waypoints": len(_route_waypoints) if _route_mode else 0,
        "route_door_state": _route_door_state if _route_mode else 0,
        "route_rejoining": bool(_route_need_rejoin) if _route_mode else False,
        "route_failures": len(_route_failures) if _route_mode else 0,
        "seen_pickups": {
            "health": len(_seen_health_pickups),
            "ammo": len(_seen_ammo_pickups),
            "armor": len(_seen_armor_pickups),
            "weapon": len(_seen_weapon_pickups),
        },
        "active_bounds": (_active_min_gx, _active_max_gx, _active_min_gy, _active_max_gy),
        "smooth_mode": bool(_smooth_mode),
    }


cdef int _measure_center_depth(const unsigned char[:, ::1] depth_buf) noexcept nogil:
    """Return max depth in the center 16% horizon band (used to verify door opening)."""
    cdef int h = depth_buf.shape[0]
    cdef int w = depth_buf.shape[1]
    cdef int y0 = <int>(HORIZON_TOP_FRAC_DEFAULT * h)
    cdef int y1 = <int>(HORIZON_BOT_FRAC_DEFAULT * h)
    cdef int u0 = <int>(0.42 * w)
    cdef int u1 = <int>(0.58 * w)
    cdef int y, u
    cdef unsigned char d, max_d = 0
    if y1 <= y0:
        y1 = y0 + 1
    if u1 <= u0:
        u1 = u0 + 1
    for y in range(y0, y1):
        for u in range(u0, u1):
            d = depth_buf[y, u]
            if d > max_d:
                max_d = d
    return <int>max_d


cdef int _route_next_required_idx(int start_idx):
    """Return index of next required DOOR or EXIT waypoint at or after start_idx."""
    cdef int n = len(_route_waypoints)
    cdef int i
    for i in range(start_idx, n):
        if _route_waypoints[i][2] != ROUTE_WP_MOVE:
            return i
    return n - 1


cdef inline double _clamp_turn_delta(double err_deg, double max_deg) noexcept nogil:
    """Convert desired CCW angle error (deg) into ViZDoom TURN_LEFT_RIGHT_DELTA (+right, -left)."""
    cdef double limit = max_deg
    if _smooth_mode and limit > _smooth_max_turn_deg:
        limit = _smooth_max_turn_deg
    cdef double td = -err_deg
    if td > limit:
        td = limit
    elif td < -limit:
        td = -limit
    return td


cdef list _route_steer_to_point(
    double px,
    double py,
    double angle_deg,
    double tx,
    double ty,
    bint run_speed,
    bint allow_strafe_run=False,
):
    """Steer smoothly and precisely toward world (tx, ty) using TURN_LEFT_RIGHT_DELTA,
    optionally using SR40 strafe-running (forward + strafe + SPEED at +/-38.66 deg) on clear straights.
    """
    cdef double desired_deg = atan2(ty - py, tx - px) * (180.0 / M_PI)
    cdef double err_deg, err_l, err_r, face_deg, turn_delta
    cdef int fwd, strafe_l = 0, strafe_r = 0
    cdef int spd = 1 if run_speed else 0

    if allow_strafe_run and run_speed and not _smooth_mode:
        # SR40: forward + MOVE_LEFT moves at angle + 38.66 deg -> face desired_deg - 38.66
        #       forward + MOVE_RIGHT moves at angle - 38.66 deg -> face desired_deg + 38.66
        err_l = _wrap_angle_deg((desired_deg - 38.66) - angle_deg)
        err_r = _wrap_angle_deg((desired_deg + 38.66) - angle_deg)
        if fabs(err_l) <= fabs(err_r):
            face_deg = desired_deg - 38.66
            err_deg = err_l
            strafe_l = 1
        else:
            face_deg = desired_deg + 38.66
            err_deg = err_r
            strafe_r = 1
        turn_delta = _clamp_turn_delta(err_deg, 60.0)
        if fabs(err_deg) <= 22.0:
            return [1, 0, 0, 0, strafe_l, strafe_r, 0, 0, 1, turn_delta]
        # Still snapping into strafe angle: keep moving forward while turning
        fwd = 1 if fabs(_wrap_angle_deg(desired_deg - angle_deg)) <= 85.0 else 0
        return [fwd, 0, 0, 0, 0, 0, 0, 0, 1, turn_delta]

    err_deg = _wrap_angle_deg(desired_deg - angle_deg)
    turn_delta = _clamp_turn_delta(err_deg, 60.0)
    fwd = 1 if fabs(err_deg) <= (60.0 if _smooth_mode else 85.0) else 0
    return [fwd, 0, 0, 0, 0, 0, 0, 0, spd, turn_delta]


cdef list _follow_grid_path(list path, double px, double py, double angle_deg, double lookahead_dist):
    """Follow an A* grid path smoothly with SPEED held and lookahead."""
    cdef int n_pts = len(path)
    if n_pts == 0:
        return [0, 0, 0, 0, 0, 0, 0, 0, 0, _clamp_turn_delta(15.0, 15.0)]
    cdef int best_i = 0, p_idx, p_gx, p_gy
    cdef double min_d2 = 1e18, wx_i, wy_i, d2
    for p_idx in range(n_pts):
        p_gx, p_gy = path[p_idx]
        wx_i = _map_origin_x + (<double>(p_gx - GRID_CENTER_VAL)) * CELL_SIZE_VAL
        wy_i = _map_origin_y + (<double>(p_gy - GRID_CENTER_VAL)) * CELL_SIZE_VAL
        d2 = (wx_i - px) * (wx_i - px) + (wy_i - py) * (wy_i - py)
        if d2 < min_d2:
            min_d2 = d2
            best_i = p_idx

    cdef double look_wx = _map_origin_x + (<double>(path[n_pts - 1][0] - GRID_CENTER_VAL)) * CELL_SIZE_VAL
    cdef double look_wy = _map_origin_y + (<double>(path[n_pts - 1][1] - GRID_CENTER_VAL)) * CELL_SIZE_VAL
    cdef double la2 = lookahead_dist * lookahead_dist
    for p_idx in range(best_i, n_pts):
        p_gx, p_gy = path[p_idx]
        wx_i = _map_origin_x + (<double>(p_gx - GRID_CENTER_VAL)) * CELL_SIZE_VAL
        wy_i = _map_origin_y + (<double>(p_gy - GRID_CENTER_VAL)) * CELL_SIZE_VAL
        if (wx_i - px) * (wx_i - px) + (wy_i - py) * (wy_i - py) >= la2:
            look_wx = wx_i
            look_wy = wy_i
            break
    return _route_steer_to_point(px, py, angle_deg, look_wx, look_wy, True)


cdef bint _route_plan_rejoin_path(int gx_p, int gy_p, double px, double py, int step):
    """Plan an A* path from current grid cell back to the best route waypoint (never skipping a door)."""
    global _route_rejoin_target_idx, _route_rejoin_path, _route_rejoin_plan_step
    cdef int n_wps = len(_route_waypoints)
    if _route_idx >= n_wps:
        return False
    cdef int cap_idx = _route_next_required_idx(_route_idx)
    cdef list cands = []
    cdef int i, wgx, wgy
    cdef double wx, wy, d
    cdef tuple near
    for i in range(_route_idx, cap_idx + 1):
        wx, wy = _route_waypoints[i][0], _route_waypoints[i][1]
        d = sqrt((wx - px) * (wx - px) + (wy - py) * (wy - py))
        # Mild preference for forward progress without jumping across distant rooms/barriers
        cands.append((d - 4.0 * <double>(i - _route_idx), d, i, wx, wy))
    cands.sort()

    cdef list path
    cdef double cost
    for _, d, i, wx, wy in cands[:12]:
        wgx = _world_to_grid_coord(wx, _map_origin_x)
        wgy = _world_to_grid_coord(wy, _map_origin_y)
        near = _find_nearest_passable(wgx, wgy, 2)
        if near is None:
            continue
        path, cost = astar_path(gx_p, gy_p, near[0], near[1])
        if cost >= 0.0 and path:
            _route_rejoin_target_idx = i
            _route_rejoin_path = path
            _route_rejoin_plan_step = step
            return True
    return False


cdef int _route_advance_forward(double px, double py, int cur_idx):
    """Advance cur_idx only past MOVE waypoints the player is physically on/past (never jumping across walls)."""
    cdef int n_wps = len(_route_waypoints)
    if cur_idx >= n_wps - 1:
        return cur_idx
    cdef int cap_idx = _route_next_required_idx(cur_idx)
    cdef int i
    cdef double wx, wy, d

    # 1. If physically right on a later waypoint j <= cap_idx (within 56 u), jump straight to/past it
    for i in range(cap_idx, cur_idx, -1):
        wx, wy = _route_waypoints[i][0], _route_waypoints[i][1]
        d = sqrt((wx - px) * (wx - px) + (wy - py) * (wy - py))
        if d <= 56.0:
            if _route_waypoints[i][2] == ROUTE_WP_MOVE and i < cap_idx:
                return i + 1
            return i

    # 2. Standard sequential advance for passed MOVE waypoints
    while cur_idx < cap_idx and _route_waypoints[cur_idx][2] == ROUTE_WP_MOVE:
        wx, wy = _route_waypoints[cur_idx][0], _route_waypoints[cur_idx][1]
        if sqrt((wx - px) * (wx - px) + (wy - py) * (wy - py)) <= 48.0:
            cur_idx += 1
        else:
            break
    return cur_idx


cdef list _route_step(
    const unsigned char[:, ::1] depth_buf,
    double px,
    double py,
    double angle_deg,
    double health,
    double ammo,
    int gx_p,
    int gy_p,
    int step,
):
    """Execute one step of --route mode: smooth lookahead following, doors, pickups, A* rejoin, stuck recovery."""
    global _route_idx, _route_last_door_done, _route_need_rejoin, _route_rejoin_target_idx
    global _route_rejoin_path, _route_rejoin_plan_step, _route_door_state, _route_door_timer
    global _route_door_retries, _route_door_depth_before, _route_wp_stuck_count
    global _route_last_stuck_wp, _route_failures
    global _pos_hist_count, _pos_hist_head, _recovery_mode, _recovery_timer
    global _recovery_turn_dir, _stuck_cooldown
    global _has_goal, _goal_is_pickup, _goal_gx, _goal_gy, _pickup_target_id
    global _pickup_target_is_health, _pickup_target_kind, _pickup_start_step, _collected_armor, _collected_weapon
    global _current_path, _last_plan_step

    cdef int n_wps = len(_route_waypoints)
    if n_wps == 0:
        return [0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]
    if _route_idx >= n_wps:
        _route_idx = n_wps - 1

    # Update rolling position history for stuck detection
    cdef int oldest_idx
    cdef double disp = 999.0
    if _pos_hist_count >= POS_HIST_LEN:
        oldest_idx = _pos_hist_head
        disp = sqrt(
            (px - _pos_hist_x[oldest_idx]) * (px - _pos_hist_x[oldest_idx])
            + (py - _pos_hist_y[oldest_idx]) * (py - _pos_hist_y[oldest_idx])
        )
    _pos_hist_x[_pos_hist_head] = px
    _pos_hist_y[_pos_hist_head] = py
    _pos_hist_head = (_pos_hist_head + 1) % POS_HIST_LEN
    if _pos_hist_count < POS_HIST_LEN:
        _pos_hist_count += 1
    if _stuck_cooldown > 0:
        _stuck_cooldown -= 1

    # 1. Active backup recovery
    if _recovery_mode == REC_BACKUP:
        _recovery_timer -= 1
        if _recovery_timer <= 0:
            _recovery_mode = REC_NONE
            _recovery_turn_dir = -_recovery_turn_dir
            _stuck_cooldown = 20
            _pos_hist_count = 0
            _route_need_rejoin = True
            _route_rejoin_path = []
        return [
            0, 1,
            0, 0,
            1 if _recovery_turn_dir > 0 else 0,
            0 if _recovery_turn_dir > 0 else 1,
            0, 0, 1,
            -8.0 if _recovery_turn_dir > 0 else 8.0,
        ]

    cdef double wp_x = _route_waypoints[_route_idx][0]
    cdef double wp_y = _route_waypoints[_route_idx][1]
    cdef int wp_type = _route_waypoints[_route_idx][2]
    cdef double wp_ang = _route_waypoints[_route_idx][3]
    cdef double err_deg, d_to_wp, blk_rad
    cdef int d_now, turn_l, turn_r, use_btn, bk, bgx, bgy
    cdef double door_rad, fwd_proj, d_next

    # 1b. If current waypoint is a DOOR and we already crossed past it (e.g. during combat), advance!
    if wp_type == ROUTE_WP_DOOR and _route_idx + 1 < n_wps:
        door_rad = wp_ang * (M_PI / 180.0)
        fwd_proj = (px - wp_x) * cos(door_rad) + (py - wp_y) * sin(door_rad)
        if fwd_proj > 48.0:
            d_next = sqrt(
                (_route_waypoints[_route_idx + 1][0] - px) * (_route_waypoints[_route_idx + 1][0] - px)
                + (_route_waypoints[_route_idx + 1][1] - py) * (_route_waypoints[_route_idx + 1][1] - py)
            )
            if d_next < sqrt((wp_x - px) * (wp_x - px) + (wp_y - py) * (wp_y - py)) + 80.0:
                _route_door_state = RDOOR_NONE
                _route_door_retries = 0
                _route_last_door_done = _route_idx
                _route_idx += 1
                _route_wp_stuck_count = 0
                _route_need_rejoin = True
                _route_rejoin_path = []
                wp_x = _route_waypoints[_route_idx][0]
                wp_y = _route_waypoints[_route_idx][1]
                wp_type = _route_waypoints[_route_idx][2]
                wp_ang = _route_waypoints[_route_idx][3]

    # 2. Active door / exit USE state machine

    if _route_door_state == RDOOR_FACE:
        err_deg = _wrap_angle_deg(wp_ang - angle_deg)
        _route_door_timer -= 1
        if fabs(err_deg) <= 10.0 or _route_door_timer <= 0:
            _route_door_depth_before = _measure_center_depth(depth_buf)
            _route_door_state = RDOOR_USE
            _route_door_timer = 1
            return [0, 0, 0, 0, 0, 0, 0, 1, 0, _clamp_turn_delta(err_deg, 90.0)]
        return [0, 0, 0, 0, 0, 0, 0, 0, 0, _clamp_turn_delta(err_deg, 90.0)]

    elif _route_door_state == RDOOR_USE:
        _route_door_timer -= 1
        if _route_door_timer <= 0:
            _route_door_state = RDOOR_WAIT
            _route_door_timer = 24
        return [0, 0, 0, 0, 0, 0, 0, 1, 0, 0.0]

    elif _route_door_state == RDOOR_WAIT:
        _route_door_timer -= 1
        d_now = _measure_center_depth(depth_buf)
        # Wait at least 6 tics after USE, then proceed once center depth opens up
        if _route_door_timer <= 18 and (d_now >= _route_door_depth_before + 6 or d_now >= 22):
            _route_door_state = RDOOR_NONE
            _route_door_retries = 0
            _route_last_door_done = _route_idx
            if _route_idx + 1 < n_wps:
                _route_idx += 1
            _route_wp_stuck_count = 0
            _pos_hist_count = 0
            _stuck_cooldown = 18
            _route_need_rejoin = False
            _route_rejoin_path = []
            return [1, 0, 0, 0, 0, 0, 0, 0, 1, 0.0]
        if _route_door_timer <= 0:
            _route_door_retries += 1
            if _route_door_retries <= 3:
                _route_door_state = RDOOR_NUDGE
                _route_door_timer = 6
                return [1, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]
            else:
                _route_failures.append({
                    "step": step,
                    "wp_idx": _route_idx,
                    "x": round(wp_x, 1),
                    "y": round(wp_y, 1),
                    "action_type": wp_type,
                    "reason": "door_failed_to_open",
                })
                _route_door_state = RDOOR_NONE
                _route_door_retries = 0
                _recovery_mode = REC_BACKUP
                _recovery_timer = 10
                return [0, 1, 0, 0, 0, 0, 0, 0, 1, -8.0 if _recovery_turn_dir > 0 else 8.0]
        return [0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]

    elif _route_door_state == RDOOR_NUDGE:
        _route_door_timer -= 1
        err_deg = _wrap_angle_deg(wp_ang - angle_deg)
        if _route_door_timer <= 0:
            _route_door_state = RDOOR_FACE
            _route_door_timer = 22 if _smooth_mode else 10
        return [1, 0, 0, 0, 0, 0, 0, 0, 0, _clamp_turn_delta(err_deg, 45.0)]

    elif _route_door_state == RDOOR_EXIT_FACE:
        d_to_wp = sqrt((wp_x - px) * (wp_x - px) + (wp_y - py) * (wp_y - py))
        if d_to_wp > 64.0:
            _route_door_state = RDOOR_NONE
            _route_door_retries = 0
            return _route_steer_to_point(px, py, angle_deg, wp_x, wp_y, True)
        err_deg = _wrap_angle_deg(wp_ang - angle_deg)
        _route_door_timer -= 1
        if fabs(err_deg) <= 10.0 or _route_door_timer <= 0:
            _route_door_state = RDOOR_EXIT_USE
            _route_door_timer = 1
            return [0, 0, 0, 0, 0, 0, 0, 1, 0, _clamp_turn_delta(err_deg, 90.0)]
        return [0, 0, 0, 0, 0, 0, 0, 0, 0, _clamp_turn_delta(err_deg, 90.0)]

    elif _route_door_state == RDOOR_EXIT_USE:
        _route_door_timer -= 1
        if _route_door_timer <= 0:
            _route_door_state = RDOOR_EXIT_WAIT
            _route_door_timer = 5
        return [0, 0, 0, 0, 0, 0, 0, 1, 0, 0.0]

    elif _route_door_state == RDOOR_EXIT_WAIT:
        _route_door_timer -= 1
        if _route_door_timer <= 0:
            _route_door_retries += 1
            if _route_door_retries <= 4:
                _route_door_state = RDOOR_EXIT_FACE
                _route_door_timer = 22 if _smooth_mode else 8
                return [1, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]
            else:
                _route_failures.append({
                    "step": step,
                    "wp_idx": _route_idx,
                    "x": round(wp_x, 1),
                    "y": round(wp_y, 1),
                    "action_type": wp_type,
                    "reason": "exit_switch_retry",
                })
                _route_door_retries = 0
                _route_door_state = RDOOR_NONE
                _recovery_mode = REC_BACKUP
                _recovery_timer = 10
                return [0, 1, 0, 0, 0, 0, 0, 0, 1, 0.0]
        return [0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]

    # 3. Stuck detection (triggers backup + A* replan + logs failure waypoint)
    cdef int next_req = _route_next_required_idx(_route_idx)
    if _stuck_cooldown <= 0 and _pos_hist_count >= POS_HIST_LEN and disp < 32.0:
        if _goal_is_pickup:
            _blacklisted_pickup_ids.add(_pickup_target_id)
            _seen_health_pickups.pop(_pickup_target_id, None)
            _seen_ammo_pickups.pop(_pickup_target_id, None)
            _seen_armor_pickups.pop(_pickup_target_id, None)
            _seen_weapon_pickups.pop(_pickup_target_id, None)
            _goal_is_pickup = False
            _has_goal = False
            _current_path = []
            _route_need_rejoin = True
        else:
            # If we stalled right next to a door/exit, trigger door/exit USE instead of backing up
            d_to_wp = sqrt((wp_x - px) * (wp_x - px) + (wp_y - py) * (wp_y - py))
            if wp_type == ROUTE_WP_DOOR and d_to_wp <= 64.0:
                _route_door_state = RDOOR_FACE
                _route_door_timer = 22 if _smooth_mode else 10
                _route_door_retries = 0
                _pos_hist_count = 0
                return [0, 0, 0, 0, 0, 0, 0, 0, 0, _clamp_turn_delta(_wrap_angle_deg(wp_ang - angle_deg), 90.0)]
            elif wp_type == ROUTE_WP_EXIT and d_to_wp <= 64.0:
                _route_door_state = RDOOR_EXIT_FACE
                _route_door_timer = 22 if _smooth_mode else 10
                _route_door_retries = 0
                _pos_hist_count = 0
                return [0, 0, 0, 0, 0, 0, 0, 0, 0, _clamp_turn_delta(_wrap_angle_deg(wp_ang - angle_deg), 90.0)]

            _route_failures.append({
                "step": step,
                "wp_idx": _route_idx,
                "x": round(wp_x, 1),
                "y": round(wp_y, 1),
                "action_type": wp_type,
                "reason": "stuck",
            })
            if _route_last_stuck_wp == _route_idx:
                _route_wp_stuck_count += 1
            else:
                _route_last_stuck_wp = _route_idx
                _route_wp_stuck_count = 1
            # Temporarily block unvisited cells directly in front of player (e.g. waist-high ledges/pits),
            # along the waypoint vector, and along the start of _route_rejoin_path so A* routes around them
            # even when combat spins angle_deg away from the obstacle.
            blk_rad = angle_deg * (M_PI / 180.0)
            for bk in range(1, 3):
                bgx = _world_to_grid_coord(px + (<double>bk) * 16.0 * cos(blk_rad), _map_origin_x)
                bgy = _world_to_grid_coord(py + (<double>bk) * 16.0 * sin(blk_rad), _map_origin_y)
                for d_now in range(-1, 2):
                    for turn_l in range(-1, 2):
                        if 0 <= bgx + turn_l < GRID_SIZE_VAL and 0 <= bgy + d_now < GRID_SIZE_VAL:
                            if _visited_grid_view[bgy + d_now, bgx + turn_l] == 0:
                                _temp_block_until_view[bgy + d_now, bgx + turn_l] = step + 350
                                if _route_wp_stuck_count >= 2:
                                    _perm_block_view[bgy + d_now, bgx + turn_l] = 1

            blk_rad = atan2(wp_y - py, wp_x - px)
            for bk in range(1, 4):
                bgx = _world_to_grid_coord(px + (<double>bk) * 16.0 * cos(blk_rad), _map_origin_x)
                bgy = _world_to_grid_coord(py + (<double>bk) * 16.0 * sin(blk_rad), _map_origin_y)
                for d_now in range(-1, 2):
                    for turn_l in range(-1, 2):
                        if 0 <= bgx + turn_l < GRID_SIZE_VAL and 0 <= bgy + d_now < GRID_SIZE_VAL:
                            if _visited_grid_view[bgy + d_now, bgx + turn_l] == 0:
                                _temp_block_until_view[bgy + d_now, bgx + turn_l] = step + 350
                                if _route_wp_stuck_count >= 2:
                                    _perm_block_view[bgy + d_now, bgx + turn_l] = 1

            if _route_rejoin_path:
                for bk in range(min(4, len(_route_rejoin_path))):
                    bgx, bgy = _route_rejoin_path[bk]
                    if (bgx - gx_p) * (bgx - gx_p) + (bgy - gy_p) * (bgy - gy_p) <= 16:
                        for d_now in range(-1, 2):
                            for turn_l in range(-1, 2):
                                if 0 <= bgx + turn_l < GRID_SIZE_VAL and 0 <= bgy + d_now < GRID_SIZE_VAL:
                                    if _visited_grid_view[bgy + d_now, bgx + turn_l] == 0:
                                        _temp_block_until_view[bgy + d_now, bgx + turn_l] = step + 350
                                        if _route_wp_stuck_count >= 2:
                                            _perm_block_view[bgy + d_now, bgx + turn_l] = 1

            # Never skip a required door/exit; advance a stalled MOVE waypoint onto the next waypoint
            # (up to next_req inclusive) after repeated stalls so pit/ledge loops cannot pin _route_idx.
            if _route_wp_stuck_count >= 2 and wp_type == ROUTE_WP_MOVE and _route_idx + 1 <= next_req:
                d_next = sqrt(
                    (_route_waypoints[_route_idx + 1][0] - px) * (_route_waypoints[_route_idx + 1][0] - px)
                    + (_route_waypoints[_route_idx + 1][1] - py) * (_route_waypoints[_route_idx + 1][1] - py)
                )
                if (
                    _route_waypoints[_route_idx + 1][2] == ROUTE_WP_MOVE
                    or d_next <= 280.0
                    or _route_wp_stuck_count >= 3
                ):
                    _route_idx += 1
                    _route_wp_stuck_count = 0

        _recovery_mode = REC_BACKUP
        _recovery_timer = 10
        _route_need_rejoin = True
        _route_rejoin_path = []
        return [0, 1, 0, 0, 0, 0, 0, 0, 1, -8.0 if _recovery_turn_dir > 0 else 8.0]

    # 4. Opportunistic armor/weapon and survival health/ammo pickup detours in --route mode
    cdef bint need_armor = (not _collected_armor) and (len(_seen_armor_pickups) > 0)
    cdef bint need_weapon = (not _collected_weapon) and (len(_seen_weapon_pickups) > 0)
    cdef bint need_health = (health < 85.0)
    cdef bint need_ammo = (ammo < 6.0)
    cdef tuple pick_res = None
    cdef double goal_wx, goal_wy, dist_to_goal
    if (need_armor or need_weapon or need_health or need_ammo) and not _goal_is_pickup and (step - _last_plan_step >= 3):
        if need_armor:
            pick_res = _select_pickup_from_pool(gx_p, gy_p, _seen_armor_pickups, None, 14)
            if pick_res is not None:
                _has_goal = True
                _goal_is_pickup = True
                _goal_gx = pick_res[0]
                _goal_gy = pick_res[1]
                _pickup_target_id = pick_res[2]
                _pickup_target_is_health = True
                _pickup_target_kind = 2
                _pickup_start_step = step
                _current_path = pick_res[3]
                _last_plan_step = step
                _route_need_rejoin = True
        if pick_res is None and need_weapon:
            pick_res = _select_pickup_from_pool(gx_p, gy_p, _seen_weapon_pickups, None, 16)
            if pick_res is not None:
                _has_goal = True
                _goal_is_pickup = True
                _goal_gx = pick_res[0]
                _goal_gy = pick_res[1]
                _pickup_target_id = pick_res[2]
                _pickup_target_is_health = False
                _pickup_target_kind = 3
                _pickup_start_step = step
                _current_path = pick_res[3]
                _last_plan_step = step
                _route_need_rejoin = True
        if pick_res is None and need_health:
            pick_res = _select_pickup_from_pool(gx_p, gy_p, _seen_health_pickups, MAJOR_HEALTH_PICKUP_NAMES, 14)
            if pick_res is not None:
                _has_goal = True
                _goal_is_pickup = True
                _goal_gx = pick_res[0]
                _goal_gy = pick_res[1]
                _pickup_target_id = pick_res[2]
                _pickup_target_is_health = True
                _pickup_target_kind = 0
                _pickup_start_step = step
                _current_path = pick_res[3]
                _last_plan_step = step
                _route_need_rejoin = True
        if pick_res is None and need_ammo:
            pick_res = _select_pickup_from_pool(gx_p, gy_p, _seen_ammo_pickups, None, 10)
            if pick_res is not None:
                _has_goal = True
                _goal_is_pickup = True
                _goal_gx = pick_res[0]
                _goal_gy = pick_res[1]
                _pickup_target_id = pick_res[2]
                _pickup_target_is_health = False
                _pickup_target_kind = 1
                _pickup_start_step = step
                _current_path = pick_res[3]
                _last_plan_step = step
                _route_need_rejoin = True

    if _goal_is_pickup:
        goal_wx = _map_origin_x + (<double>(_goal_gx - GRID_CENTER_VAL)) * CELL_SIZE_VAL
        goal_wy = _map_origin_y + (<double>(_goal_gy - GRID_CENTER_VAL)) * CELL_SIZE_VAL
        dist_to_goal = sqrt((goal_wx - px) * (goal_wx - px) + (goal_wy - py) * (goal_wy - py))
        if (
            dist_to_goal <= 28.0
            or (step - _pickup_start_step >= 35)
            or (_pickup_target_kind == 0 and (_pickup_target_id not in _seen_health_pickups or health >= 90.0))
            or (_pickup_target_kind == 1 and (_pickup_target_id not in _seen_ammo_pickups or ammo >= 35.0))
            or (_pickup_target_kind == 2 and (_pickup_target_id not in _seen_armor_pickups or _collected_armor))
            or (_pickup_target_kind == 3 and (_pickup_target_id not in _seen_weapon_pickups or _collected_weapon))
        ):
            if dist_to_goal <= 28.0:
                if _pickup_target_kind == 2:
                    _collected_armor = True
                elif _pickup_target_kind == 3:
                    _collected_weapon = True
            elif step - _pickup_start_step >= 35:
                _blacklisted_pickup_ids.add(_pickup_target_id)
            _seen_health_pickups.pop(_pickup_target_id, None)
            _seen_ammo_pickups.pop(_pickup_target_id, None)
            _seen_armor_pickups.pop(_pickup_target_id, None)
            _seen_weapon_pickups.pop(_pickup_target_id, None)
            _goal_is_pickup = False
            _has_goal = False
            _current_path = []
            _route_need_rejoin = True
            _route_rejoin_path = []
        else:
            if not _current_path or (step - _last_plan_step >= 10):
                _last_plan_step = step
                _current_path, dist_to_goal = astar_path(gx_p, gy_p, _goal_gx, _goal_gy)
                if dist_to_goal < 0.0:
                    _goal_is_pickup = False
                    _has_goal = False
                    _current_path = []
                    _route_need_rejoin = True
            if _goal_is_pickup and _current_path:
                return _follow_grid_path(_current_path, px, py, angle_deg, 48.0)

    # 5. Forward waypoint advancement & A* rejoin only when truly off-route
    cdef int adv_idx = _route_advance_forward(px, py, _route_idx)
    if adv_idx > _route_idx:
        _route_idx = adv_idx
        _route_wp_stuck_count = 0
        wp_x = _route_waypoints[_route_idx][0]
        wp_y = _route_waypoints[_route_idx][1]
        wp_type = _route_waypoints[_route_idx][2]
        wp_ang = _route_waypoints[_route_idx][3]
        if _route_rejoin_target_idx < _route_idx:
            _route_rejoin_path = []

    cdef double d_cur = sqrt((wp_x - px) * (wp_x - px) + (wp_y - py) * (wp_y - py))
    cdef double rtx, rty, d_rt, ldx, ldy, ld_ang, ld_proj
    # Compute cross-track distance to current route segment so long straightaways (e.g. 525 u)
    # do not falsely trigger A* rejoin when the player is right on the route!
    cdef double seg_x0, seg_y0, sdx, sdy, sl2, st, ctd
    if _route_idx > 0:
        seg_x0 = _route_waypoints[_route_idx - 1][0]
        seg_y0 = _route_waypoints[_route_idx - 1][1]
        sdx = wp_x - seg_x0
        sdy = wp_y - seg_y0
        sl2 = sdx * sdx + sdy * sdy
        if sl2 > 1e-6:
            st = ((px - seg_x0) * sdx + (py - seg_y0) * sdy) / sl2
            if st < 0.0:
                st = 0.0
            elif st > 1.0:
                st = 1.0
            ctd = sqrt((px - (seg_x0 + st * sdx)) * (px - (seg_x0 + st * sdx)) + (py - (seg_y0 + st * sdy)) * (py - (seg_y0 + st * sdy)))
        else:
            ctd = d_cur
    else:
        ctd = d_cur

    if _route_need_rejoin and (d_cur <= 88.0 or ctd <= 56.0):
        _route_need_rejoin = False
        _route_rejoin_path = []
        _current_path = []
    elif not _route_need_rejoin and ctd > 140.0:
        _route_need_rejoin = True
        _route_rejoin_path = []

    # If we were pushed back to the near side of the last door (e.g. during combat) and it may have closed,
    # step back to that door so we re-open it instead of slamming into the closed door!
    if _route_need_rejoin and _route_last_door_done >= 0 and _route_idx > _route_last_door_done:
        ldx = _route_waypoints[_route_last_door_done][0]
        ldy = _route_waypoints[_route_last_door_done][1]
        ld_ang = _route_waypoints[_route_last_door_done][3] * (M_PI / 180.0)
        ld_proj = (px - ldx) * cos(ld_ang) + (py - ldy) * sin(ld_ang)
        if ld_proj < -16.0 and sqrt((px - ldx) * (px - ldx) + (py - ldy) * (py - ldy)) < 220.0:
            _route_idx = _route_last_door_done
            _route_door_state = RDOOR_NONE
            _route_rejoin_path = []
            wp_x = ldx
            wp_y = ldy
            wp_type = _route_waypoints[_route_idx][2]
            wp_ang = _route_waypoints[_route_idx][3]
            d_cur = sqrt((wp_x - px) * (wp_x - px) + (wp_y - py) * (wp_y - py))

    if _route_need_rejoin:
        if not _route_rejoin_path or (step - _route_rejoin_plan_step >= 12):
            _route_plan_rejoin_path(gx_p, gy_p, px, py, step)
        if _route_rejoin_path and _route_rejoin_target_idx >= _route_idx:
            rtx, rty = _route_waypoints[_route_rejoin_target_idx][0], _route_waypoints[_route_rejoin_target_idx][1]
            d_rt = sqrt((rtx - px) * (rtx - px) + (rty - py) * (rty - py))
            if d_rt <= 56.0:
                _route_idx = _route_rejoin_target_idx
                _route_need_rejoin = False
                _route_rejoin_path = []
                _current_path = []
            else:
                _current_path = _route_rejoin_path
                return _follow_grid_path(_route_rejoin_path, px, py, angle_deg, 56.0)
        else:
            # Target not yet mapped in occupancy grid; steer directly toward current waypoint
            if d_cur <= 88.0:
                _route_need_rejoin = False
            _current_path = []

    # 6. Refresh current waypoint after advancement
    wp_x = _route_waypoints[_route_idx][0]
    wp_y = _route_waypoints[_route_idx][1]
    wp_type = _route_waypoints[_route_idx][2]
    d_to_wp = sqrt((wp_x - px) * (wp_x - px) + (wp_y - py) * (wp_y - py))

    # 7. Trigger door or exit switch interaction when within Doom USE approach range
    if wp_type == ROUTE_WP_DOOR and (
        d_to_wp <= 48.0
        or (
            d_to_wp <= 64.0
            and fabs(_wrap_angle_deg(wp_ang - angle_deg)) <= 35.0
            and _measure_center_depth(depth_buf) <= 8
        )
    ):
        _route_door_state = RDOOR_FACE
        _route_door_timer = 22 if _smooth_mode else 10
        _route_door_retries = 0
        _pos_hist_count = 0
        return [0, 0, 0, 0, 0, 0, 0, 0, 0, _clamp_turn_delta(_wrap_angle_deg(wp_ang - angle_deg), 90.0)]
    elif wp_type == ROUTE_WP_EXIT and d_to_wp <= 40.0:
        _route_door_state = RDOOR_EXIT_FACE
        _route_door_timer = 22 if _smooth_mode else 10
        _route_door_retries = 0
        _pos_hist_count = 0
        return [0, 0, 0, 0, 0, 0, 0, 0, 0, _clamp_turn_delta(_wrap_angle_deg(wp_ang - angle_deg), 90.0)]

    # 8. Lookahead point along route (never looking past next required door/exit)
    cdef double look_x = wp_x
    cdef double look_y = wp_y
    cdef int look_limit = _route_next_required_idx(_route_idx)
    cdef int i
    cdef double wx_k, wy_k
    for i in range(_route_idx, look_limit + 1):
        wx_k = _route_waypoints[i][0]
        wy_k = _route_waypoints[i][1]
        look_x = wx_k
        look_y = wy_k
        if sqrt((wx_k - px) * (wx_k - px) + (wy_k - py) * (wy_k - py)) >= 64.0:
            break

    # Update debug goal for --save-map visualization
    _has_goal = True
    _goal_gx = _world_to_grid_coord(wp_x, _map_origin_x)
    _goal_gy = _world_to_grid_coord(wp_y, _map_origin_y)
    _goal_is_door = (wp_type == ROUTE_WP_DOOR)
    _goal_is_exit = (wp_type == ROUTE_WP_EXIT)

    # Enable SR40 strafe-running on clear straights (not approaching door/exit closely and not just unstuck)
    cdef double d_look = sqrt((look_x - px) * (look_x - px) + (look_y - py) * (look_y - py))
    cdef bint allow_sr40 = (
        _stuck_cooldown <= 0
        and d_look >= 64.0
        and (wp_type == ROUTE_WP_MOVE or d_to_wp > 110.0)
    )
    return _route_steer_to_point(px, py, angle_deg, look_x, look_y, True, allow_sr40)


cpdef list decide_action(
    cnp.ndarray[cnp.uint8_t, ndim=3] screen_buf,
    cnp.ndarray[cnp.uint8_t, ndim=2] depth_buf,
    cnp.ndarray[cnp.uint8_t, ndim=2] labels_buf,
    cnp.ndarray[cnp.float64_t, ndim=1] game_vars,
    int step,
    object labels_meta=None,
):
    global _has_goal, _goal_is_door, _goal_is_pickup, _goal_is_exit
    global _goal_gx, _goal_gy, _door_face_gx, _door_face_gy
    global _last_plan_step, _goal_stuck_count, _goal_progress_step, _goal_best_dist
    global _current_path, _last_frontiers
    global _pos_hist_count, _pos_hist_head, _recovery_mode, _recovery_timer
    global _recovery_turn_dir, _stuck_cooldown, _use_tried_for_stuck
    global _last_killcount, _combat_target_id, _combat_strafe_dir, _combat_strafe_timer
    global _prev_damage_taken, _prev_health, _damage_scan_tics, _damage_scan_cooldown
    global _pickup_target_id, _pickup_target_is_health, _collected_armor, _collected_weapon
    global _exit_check_step, _current_step_num
    global _route_idx, _route_need_rejoin, _route_door_state

    if screen_buf is None or depth_buf is None or labels_buf is None or game_vars is None:
        raise ValueError("screen_buf, depth_buf, labels_buf, and game_vars must not be None")
    if game_vars.shape[0] <= GV_ANGLE:
        raise ValueError("game_vars must contain at least 5 elements (up to ANGLE)")

    if step < 0:
        step = 0
    _current_step_num = step

    cdef double health = game_vars[GV_HEALTH]
    cdef double ammo = game_vars[GV_AMMO2]
    cdef double px = game_vars[GV_POSITION_X]
    cdef double py = game_vars[GV_POSITION_Y]
    cdef double angle_deg = game_vars[GV_ANGLE]
    cdef int kills = <int>game_vars[GV_KILLCOUNT] if game_vars.shape[0] > GV_KILLCOUNT else 0
    cdef double cur_dmg = game_vars[GV_DAMAGE_TAKEN] if game_vars.shape[0] > GV_DAMAGE_TAKEN else -1.0
    cdef bint took_damage = False
    if cur_dmg >= 0.0:
        if cur_dmg > _prev_damage_taken + 1.0:
            took_damage = True
        _prev_damage_taken = cur_dmg
    else:
        if health < _prev_health - 1.0:
            took_damage = True
    _prev_health = health
    cdef int gx_p = _world_to_grid_coord(px, _map_origin_x)
    cdef int gy_p = _world_to_grid_coord(py, _map_origin_y)
    cdef int screen_w = screen_buf.shape[1]

    # Actions: [MOVE_FORWARD, MOVE_BACKWARD, TURN_LEFT, TURN_RIGHT,
    #           MOVE_LEFT, MOVE_RIGHT, ATTACK, USE, SPEED]
    cdef int fwd = 0
    cdef int back = 0
    cdef int turn_l = 0
    cdef int turn_r = 0
    cdef int strafe_l = 0
    cdef int strafe_r = 0
    cdef int attack = 0
    cdef int use = 0
    cdef int speed = 1

    # Track kills to mark freshly killed monster object_ids as dead
    if kills > _last_killcount:
        if _combat_target_id >= 0:
            _dead_object_ids.add(_combat_target_id)
            _combat_target_id = -1
        _last_killcount = kills

    # Prune seen pickups the player has walked onto (collected)
    cdef list to_remove = []
    cdef int oid
    cdef double ox, oy, d_p
    for oid, val in _seen_health_pickups.items():
        ox, oy = val[0], val[1]
        if (ox - px) * (ox - px) + (oy - py) * (oy - py) <= 36.0 * 36.0:
            to_remove.append(oid)
    for oid in to_remove:
        _seen_health_pickups.pop(oid, None)
    to_remove = []
    for oid, val in _seen_ammo_pickups.items():
        ox, oy = val[0], val[1]
        if (ox - px) * (ox - px) + (oy - py) * (oy - py) <= 36.0 * 36.0:
            to_remove.append(oid)
    for oid in to_remove:
        _seen_ammo_pickups.pop(oid, None)
    to_remove = []
    for oid, val in _seen_armor_pickups.items():
        ox, oy = val[0], val[1]
        if (ox - px) * (ox - px) + (oy - py) * (oy - py) <= 36.0 * 36.0:
            to_remove.append(oid)
            _collected_armor = True
    for oid in to_remove:
        _seen_armor_pickups.pop(oid, None)
    to_remove = []
    for oid, val in _seen_weapon_pickups.items():
        ox, oy = val[0], val[1]
        if (ox - px) * (ox - px) + (oy - py) * (oy - py) <= 36.0 * 36.0:
            to_remove.append(oid)
            _collected_weapon = True
    for oid in to_remove:
        _seen_weapon_pickups.pop(oid, None)

    # ------------------------------------------------------------------
    # COMBAT OVERRIDE:
    #   - Exploration mode: engage nearest visible living monster up to 850 u
    #   - Route mode: fight only monsters blocking the route or threatening survival,
    #     and keep moving along the route (projected fwd/back + strafe) while shooting!
    # ------------------------------------------------------------------
    cdef list active_labels = list(labels_meta) if labels_meta is not None else _latest_labels
    cdef object lbl, best_threat = None
    cdef str lname
    cdef double best_tdist = 1e18, best_tscore = 1e18, tdist, tscore, tx, ty, desired_deg, err_deg
    cdef double center_x = 0.5 * screen_w
    cdef bint aligned
    cdef bint near_barrel = False
    cdef bint barrel_in_lof = False
    cdef double bdist
    cdef double route_deg = angle_deg, rel_deg, rel_rad, rc, rs
    cdef int r_n_wps = len(_route_waypoints)
    cdef double r_wx, r_wy, r_dist_to_wp = 1e18
    cdef int r_wp_type = ROUTE_WP_MOVE
    cdef bint in_route_door = (_route_mode and _route_door_state != RDOOR_NONE)
    cdef bint near_route_door = False

    if _route_mode and r_n_wps > 0:
        # Advance passed waypoints even while checking threats so route_deg stays current
        _route_idx = _route_advance_forward(px, py, _route_idx)
        if _route_idx >= r_n_wps:
            _route_idx = r_n_wps - 1
        r_wx = _route_waypoints[_route_idx][0]
        r_wy = _route_waypoints[_route_idx][1]
        r_wp_type = _route_waypoints[_route_idx][2]
        r_dist_to_wp = sqrt((r_wx - px) * (r_wx - px) + (r_wy - py) * (r_wy - py))
        near_route_door = (r_wp_type != ROUTE_WP_MOVE and r_dist_to_wp <= 56.0)
        route_deg = atan2(r_wy - py, r_wx - px) * (180.0 / M_PI)

    for lbl in active_labels:
        lname = lbl.object_name
        if lname == "ExplosiveBarrel":
            tx = <double>lbl.object_position_x
            ty = <double>lbl.object_position_y
            bdist = sqrt((tx - px) * (tx - px) + (ty - py) * (ty - py))
            if bdist <= 170.0:
                near_barrel = True
                if (lbl.x - 8) <= center_x <= (lbl.x + lbl.width + 8):
                    barrel_in_lof = True
            continue
        if lname not in LIVING_MONSTER_NAMES:
            continue
        oid = <int>lbl.object_id
        if oid in _dead_object_ids:
            continue
        # Filter tiny occluded slivers and flat lying corpses (height < 0.75 * width)
        if lbl.width < 2 or lbl.height < 4:
            continue
        if (<double>lbl.height) < (<double>lbl.width) * 0.75:
            continue
        tx = <double>lbl.object_position_x
        ty = <double>lbl.object_position_y
        tdist = sqrt((tx - px) * (tx - px) + (ty - py) * (ty - py))
        if _route_mode:
            # Never interrupt active door/exit opening/waiting or door approach unless monster is point-blank
            if (in_route_door or near_route_door) and tdist > 96.0:
                continue
            # Don't interrupt an active armor/weapon pickup detour unless monster is close
            if _goal_is_pickup and _pickup_target_kind in (2, 3) and tdist > 120.0:
                continue
            # Ignore tiny occluded slivers behind pillars/corners in route mode
            if lbl.width < 4:
                continue
            desired_deg = atan2(ty - py, tx - px) * (180.0 / M_PI)
            # Prioritize hitscan threats (ShotgunGuy/ChaingunGuy first, then Zombieman) so they
            # cannot shred us across open rooms, plus any monster directly blocking our route.
            if lname in HIGH_THREAT_HITSCAN_NAMES:
                if tdist > 480.0:
                    continue
                tscore = tdist * 0.50
            elif lname in HITSCAN_MONSTER_NAMES:
                if tdist > 360.0:
                    continue
                tscore = tdist * 0.78
            else:
                if not (
                    tdist <= 140.0
                    or (tdist <= 260.0 and fabs(_wrap_angle_deg(desired_deg - route_deg)) <= 30.0)
                ):
                    continue
                tscore = tdist
            if tscore < best_tscore:
                best_tscore = tscore
                best_tdist = tdist
                best_threat = lbl
        else:
            if tdist <= 850.0 and tdist < best_tdist:
                best_tdist = tdist
                best_threat = lbl

    if best_threat is not None and ammo > 0.0:
        _damage_scan_tics = 0
        _combat_target_id = <int>best_threat.object_id
        tx = <double>best_threat.object_position_x
        ty = <double>best_threat.object_position_y
        desired_deg = atan2(ty - py, tx - px) * (180.0 / M_PI)
        err_deg = _wrap_angle_deg(desired_deg - angle_deg)

        # Precise, fast aiming with TURN_LEFT_RIGHT_DELTA: wait 1 tic to snap dead-center
        # instead of wasting a 37-tic Shotgun blast or Pistol shot off-axis.
        aligned = (
            (best_threat.x <= center_x <= (best_threat.x + best_threat.width))
            or (fabs(err_deg) <= (3.5 if best_tdist <= 160.0 else 2.0))
        )
        if aligned and ammo > 0.0 and not barrel_in_lof:
            attack = 1

        if _route_mode:
            _combat_strafe_timer += 1
            if _combat_strafe_timer >= 12:
                _combat_strafe_timer = 0
                _combat_strafe_dir = -_combat_strafe_dir
            rel_deg = _wrap_angle_deg(route_deg - angle_deg)
            rel_rad = rel_deg * (M_PI / 180.0)
            rc = cos(rel_rad)
            rs = sin(rel_rad)
            if (not near_barrel) and (best_threat.object_name in HIGH_THREAT_HITSCAN_NAMES):
                # Against ShotgunGuy/ChaingunGuy (away from barrels), strafe and maintain spacing
                # so full blasts don't land point-blank.
                strafe_l = 1 if _combat_strafe_dir > 0 else 0
                strafe_r = 0 if _combat_strafe_dir > 0 else 1
                if best_tdist < 160.0:
                    back = 1
            elif best_tdist < 72.0 and fabs(rel_deg) < 50.0:
                # Monster physically blocking straight ahead: weave around it while shooting
                strafe_l = 1 if _combat_strafe_dir > 0 else 0
                strafe_r = 0 if _combat_strafe_dir > 0 else 1
                fwd = 1
            else:
                if rc > 0.25:
                    fwd = 1
                elif rc < -0.25:
                    back = 1
                if rs > 0.25:
                    strafe_l = 1
                elif rs < -0.25:
                    strafe_r = 1
            return [fwd, back, 0, 0, strafe_l, strafe_r, attack, 0, 1, _clamp_turn_delta(err_deg, 60.0)]

        # Exploration mode combat: strafe and space
        _combat_strafe_timer += 1
        if _combat_strafe_timer >= 16:
            _combat_strafe_timer = 0
            _combat_strafe_dir = -_combat_strafe_dir
        if _combat_strafe_dir > 0:
            strafe_l = 1
        else:
            strafe_r = 1

        if best_tdist < 96.0:
            back = 1
        elif best_tdist > 340.0 and aligned:
            fwd = 1

        # Pause exploration watchdog & stuck detector so we cleanly resume old goal
        _goal_progress_step += 1
        _pos_hist_count = 0
        return [fwd, back, 0, 0, strafe_l, strafe_r, attack, 0, 1, _clamp_turn_delta(err_deg, 60.0)]

    if _route_mode:
        if _damage_scan_cooldown > 0:
            _damage_scan_cooldown -= 1
        # If shot from outside FOV (behind/side) while not opening a door, briefly spin to spot & clear attacker
        if took_damage and not in_route_door and not near_route_door and ammo > 0.0 and _damage_scan_tics <= 0 and _damage_scan_cooldown <= 0:
            _damage_scan_tics = 3
            _damage_scan_cooldown = 18
        if _damage_scan_tics > 0 and not in_route_door and not near_route_door:
            _damage_scan_tics -= 1
            return [0, 0, 0, 0, 1 if _combat_strafe_dir > 0 else 0, 0 if _combat_strafe_dir > 0 else 1, 0, 0, 1, _clamp_turn_delta(60.0, 60.0)]
        return _route_step(depth_buf, px, py, angle_deg, health, ammo, gx_p, gy_p, step)

    # Update rolling position history for stuck detection
    cdef int oldest_idx
    cdef double disp = 999.0
    if _pos_hist_count >= POS_HIST_LEN:
        oldest_idx = _pos_hist_head
        disp = sqrt(
            (px - _pos_hist_x[oldest_idx]) * (px - _pos_hist_x[oldest_idx])
            + (py - _pos_hist_y[oldest_idx]) * (py - _pos_hist_y[oldest_idx])
        )
    _pos_hist_x[_pos_hist_head] = px
    _pos_hist_y[_pos_hist_head] = py
    _pos_hist_head = (_pos_hist_head + 1) % POS_HIST_LEN
    if _pos_hist_count < POS_HIST_LEN:
        _pos_hist_count += 1
    if _stuck_cooldown > 0:
        _stuck_cooldown -= 1
    if _pos_hist_count >= POS_HIST_LEN and disp >= 56.0:
        _use_tried_for_stuck = False

    # Active recovery / door-USE / exit-USE state machine
    cdef double door_wx, door_wy
    if _recovery_mode == REC_USE_PRESS:
        use = 1
        fwd = 0
        speed = 0
        _recovery_timer -= 1
        if _recovery_timer <= 0:
            _recovery_mode = REC_USE_WAIT
            _recovery_timer = 14
        return [fwd, back, turn_l, turn_r, strafe_l, strafe_r, attack, use, speed, 0.0]

    elif _recovery_mode == REC_USE_WAIT:
        # Release USE and try moving forward slightly to see if a door opened
        use = 0
        fwd = 1
        speed = 1
        _recovery_timer -= 1
        if _recovery_timer <= 0:
            _recovery_mode = REC_NONE
            _stuck_cooldown = 16
            _pos_hist_count = 0
            _last_plan_step = -100
        return [fwd, back, turn_l, turn_r, strafe_l, strafe_r, attack, use, speed, 0.0]

    elif _recovery_mode == REC_BACKUP:
        back = 1
        speed = 1
        if _recovery_turn_dir > 0:
            turn_l = 1
            strafe_l = 1
        else:
            turn_r = 1
            strafe_r = 1
        _recovery_timer -= 1
        if _recovery_timer <= 0:
            _recovery_mode = REC_NONE
            _recovery_turn_dir = -_recovery_turn_dir
            _stuck_cooldown = 20
            _pos_hist_count = 0
            _last_plan_step = -100
        return [fwd, back, turn_l, turn_r, strafe_l, strafe_r, attack, use, speed, 0.0]

    elif _recovery_mode == REC_DOOR_FACE:
        door_wx = _map_origin_x + (<double>(_door_face_gx - GRID_CENTER_VAL)) * CELL_SIZE_VAL
        door_wy = _map_origin_y + (<double>(_door_face_gy - GRID_CENTER_VAL)) * CELL_SIZE_VAL
        desired_deg = atan2(door_wy - py, door_wx - px) * (180.0 / M_PI)
        err_deg = _wrap_angle_deg(desired_deg - angle_deg)
        _recovery_timer -= 1
        if fabs(err_deg) <= 10.0 or _recovery_timer <= 0:
            _recovery_mode = REC_DOOR_USE
            _recovery_timer = 2
            return [0, 0, 0, 0, 0, 0, 0, 1, 0, _clamp_turn_delta(err_deg, 60.0)]
        return [0, 0, 0, 0, 0, 0, 0, 0, 0, _clamp_turn_delta(err_deg, 60.0)]

    elif _recovery_mode == REC_DOOR_USE:
        use = 1
        _recovery_timer -= 1
        if _recovery_timer <= 0:
            _recovery_mode = REC_DOOR_WAIT
            _recovery_timer = 14
        return [0, 0, 0, 0, 0, 0, 0, use, 0, 0.0]

    elif _recovery_mode == REC_DOOR_WAIT:
        # Release USE and wait briefly for door to open into depth buffer; nudge forward once open
        _recovery_timer -= 1
        if _nav_grid_view[_door_face_gy, _door_face_gx] != NAV_OCCUPIED_VAL:
            _mark_door_tried(_door_face_gx, _door_face_gy, 5, step + 600)
            _recovery_mode = REC_NONE
            _has_goal = False
            _goal_is_door = False
            _stuck_cooldown = 16
            _pos_hist_count = 0
            _last_plan_step = -100
            return [1, 0, 0, 0, 0, 0, 0, 0, 1, 0.0]
        if _recovery_timer <= 0:
            _mark_door_tried(_door_face_gx, _door_face_gy, 5, step + 600)
            _recovery_mode = REC_NONE
            _has_goal = False
            _goal_is_door = False
            _stuck_cooldown = 16
            _pos_hist_count = 0
            _last_plan_step = -100
        return [0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]

    elif _recovery_mode == REC_EXIT_USE:
        # At exit switch: alternate USE press/release while turning slowly to hit switch linedef
        _recovery_timer -= 1
        use = 1 if (_recovery_timer % 4) >= 2 else 0
        turn_l = 1 if (_recovery_timer % 8) < 4 else 0
        if _recovery_timer <= 0:
            _recovery_mode = REC_NONE
            _has_goal = False
            _goal_is_exit = False
            _stuck_cooldown = 16
            _pos_hist_count = 0
        return [0, 0, turn_l, 0, 0, 0, 0, use, 0, 0.0]

    cdef int p_idx, p_gx, p_gy
    # Trigger stuck recovery if displacement over rolling window is too small
    if _stuck_cooldown <= 0 and _pos_hist_count >= POS_HIST_LEN and disp < 40.0:
        if not _use_tried_for_stuck:
            _use_tried_for_stuck = True
            _recovery_mode = REC_USE_PRESS
            _recovery_timer = 2
            return [0, 0, 0, 0, 0, 0, 0, 1, 0, 0.0]
        else:
            _use_tried_for_stuck = False
            # Permanently block unvisited eye-level-open cells ahead along path (impassable window sills)
            # and permanently blacklist frontiers only reachable through those windows.
            if _current_path:
                for p_idx in range(len(_current_path)):
                    p_gx, p_gy = _current_path[p_idx]
                    if (p_gx - gx_p) * (p_gx - gx_p) + (p_gy - gy_p) * (p_gy - gy_p) <= 9:
                        if not (p_gx == gx_p and p_gy == gy_p) and _visited_grid_view[p_gy, p_gx] == 0:
                            if not _goal_is_door and (_nav_grid_view[p_gy, p_gx] == NAV_FREE_VAL or _nav_grid_view[p_gy, p_gx] == NAV_INFLATED_VAL):
                                _perm_block_view[p_gy, p_gx] = 1
                            else:
                                _temp_block_until_view[p_gy, p_gx] = step + 600
            if _has_goal:
                if _goal_is_door:
                    _mark_door_tried(_door_face_gx, _door_face_gy, 4, step + 600)
                elif _goal_is_pickup:
                    if _pickup_target_is_health:
                        _seen_health_pickups.pop(_pickup_target_id, None)
                    else:
                        _seen_ammo_pickups.pop(_pickup_target_id, None)
                elif not _goal_is_exit:
                    _perm_blacklist_area(_goal_gx, _goal_gy, 5)
                _has_goal = False
                _goal_is_door = False
                _goal_is_pickup = False
                _goal_is_exit = False
                _current_path = []
            _recovery_mode = REC_BACKUP
            _recovery_timer = 14
            return [0, 1, 1 if _recovery_turn_dir > 0 else 0, 0 if _recovery_turn_dir > 0 else 1, 0, 0, 0, 0, 1, 0.0]

    # ------------------------------------------------------------------
    # LOW HEALTH / AMMO PICKUP OVERRIDE (path to already-seen pickups)
    # ------------------------------------------------------------------
    cdef bint need_health = (health < 55.0)
    cdef bint need_ammo = (ammo < 15.0)
    cdef tuple pick_res = None
    if (need_health or need_ammo) and not _goal_is_pickup and (step - _last_plan_step >= 5):
        if need_health:
            pick_res = _select_pickup_goal(gx_p, gy_p, True)
            if pick_res is not None:
                _has_goal = True
                _goal_is_door = False
                _goal_is_exit = False
                _goal_is_pickup = True
                _goal_gx = pick_res[0]
                _goal_gy = pick_res[1]
                _pickup_target_id = pick_res[2]
                _pickup_target_is_health = True
                _current_path = pick_res[3]
                _goal_best_dist = 1e18
                _goal_progress_step = step
                _last_plan_step = step
        if pick_res is None and need_ammo:
            pick_res = _select_pickup_goal(gx_p, gy_p, False)
            if pick_res is not None:
                _has_goal = True
                _goal_is_door = False
                _goal_is_exit = False
                _goal_is_pickup = True
                _goal_gx = pick_res[0]
                _goal_gy = pick_res[1]
                _pickup_target_id = pick_res[2]
                _pickup_target_is_health = False
                _current_path = pick_res[3]
                _goal_best_dist = 1e18
                _goal_progress_step = step
                _last_plan_step = step

    # ------------------------------------------------------------------
    # OPTIONAL --exit X Y GOAL (head for exit when a known path exists)
    # ------------------------------------------------------------------
    cdef tuple exit_res = None
    if _has_exit_goal and not _goal_is_pickup and not _goal_is_exit and (step - _exit_check_step >= 10):
        _exit_check_step = step
        exit_res = _select_exit_path(gx_p, gy_p)
        if exit_res is not None:
            _has_goal = True
            _goal_is_door = False
            _goal_is_pickup = False
            _goal_is_exit = True
            _goal_gx = exit_res[0]
            _goal_gy = exit_res[1]
            _current_path = exit_res[2]
            _goal_best_dist = 1e18
            _goal_progress_step = step
            _last_plan_step = step

    # Validate current goal (keep current goal unless it becomes invalid)
    cdef double goal_wx, goal_wy, dist_to_goal, dist_to_exit
    cdef bint need_replan = False
    cdef bint path_blocked = False
    if _has_goal:
        goal_wx = _map_origin_x + (<double>(_goal_gx - GRID_CENTER_VAL)) * CELL_SIZE_VAL
        goal_wy = _map_origin_y + (<double>(_goal_gy - GRID_CENTER_VAL)) * CELL_SIZE_VAL
        dist_to_goal = sqrt((goal_wx - px) * (goal_wx - px) + (goal_wy - py) * (goal_wy - py))

        # Goal progress watchdog: blacklist if no net distance reduction for 90 steps
        if dist_to_goal < _goal_best_dist - 16.0:
            _goal_best_dist = dist_to_goal
            _goal_progress_step = step
        elif step - _goal_progress_step >= 90:
            if _goal_is_door:
                _mark_door_tried(_door_face_gx, _door_face_gy, 5, step + 600)
            elif _goal_is_pickup:
                if _pickup_target_is_health:
                    _seen_health_pickups.pop(_pickup_target_id, None)
                else:
                    _seen_ammo_pickups.pop(_pickup_target_id, None)
            elif not _goal_is_exit:
                if _current_path:
                    for p_idx in range(len(_current_path)):
                        p_gx, p_gy = _current_path[p_idx]
                        if (p_gx - gx_p) * (p_gx - gx_p) + (p_gy - gy_p) * (p_gy - gy_p) <= 9:
                            if not (p_gx == gx_p and p_gy == gy_p) and _visited_grid_view[p_gy, p_gx] == 0:
                                if _nav_grid_view[p_gy, p_gx] == NAV_FREE_VAL or _nav_grid_view[p_gy, p_gx] == NAV_INFLATED_VAL:
                                    _perm_block_view[p_gy, p_gx] = 1
                _perm_blacklist_area(_goal_gx, _goal_gy, 5)
            _has_goal = False
            _goal_is_door = False
            _goal_is_pickup = False
            _goal_is_exit = False
            _current_path = []
            need_replan = True

    if _has_goal:
        if _goal_is_exit:
            dist_to_exit = sqrt((_exit_world_x - px) * (_exit_world_x - px) + (_exit_world_y - py) * (_exit_world_y - py))
            if dist_to_exit <= 44.0 or dist_to_goal <= 28.0:
                _recovery_mode = REC_EXIT_USE
                _recovery_timer = 24
                return [0, 0, 0, 0, 0, 0, 0, 1, 0, 0.0]
            elif not _is_passable(_goal_gx, _goal_gy):
                _has_goal = False
                _goal_is_exit = False
                need_replan = True
        elif _goal_is_pickup:
            if dist_to_goal <= 28.0:
                if _pickup_target_is_health:
                    _seen_health_pickups.pop(_pickup_target_id, None)
                else:
                    _seen_ammo_pickups.pop(_pickup_target_id, None)
                _has_goal = False
                _goal_is_pickup = False
                need_replan = True
            elif _pickup_target_is_health and (_pickup_target_id not in _seen_health_pickups or health >= 75.0):
                _has_goal = False
                _goal_is_pickup = False
                need_replan = True
            elif (not _pickup_target_is_health) and (_pickup_target_id not in _seen_ammo_pickups or ammo >= 35.0):
                _has_goal = False
                _goal_is_pickup = False
                need_replan = True
            elif not _is_passable(_goal_gx, _goal_gy):
                _has_goal = False
                _goal_is_pickup = False
                need_replan = True
        elif _goal_is_door:
            if dist_to_goal <= 28.0:
                _recovery_mode = REC_DOOR_FACE
                _recovery_timer = 25
                return [0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]
            if _nav_grid_view[_door_face_gy, _door_face_gx] != NAV_OCCUPIED_VAL:
                # Door opened! Switch back to frontier exploration
                _has_goal = False
                _goal_is_door = False
                need_replan = True
            elif not _is_passable(_goal_gx, _goal_gy):
                _mark_door_tried(_door_face_gx, _door_face_gy, 2, step + 300)
                _has_goal = False
                _goal_is_door = False
                need_replan = True
        else:
            if dist_to_goal <= 28.0:
                _has_goal = False
                need_replan = True
            elif _perm_blacklist_view[_goal_gy, _goal_gx] != 0 or _blacklist_until_view[_goal_gy, _goal_gx] > step:
                _has_goal = False
                need_replan = True
            elif not _is_passable(_goal_gx, _goal_gy):
                _has_goal = False
                need_replan = True
            elif not _frontier_still_has_unknown(_goal_gx, _goal_gy):
                _has_goal = False
                need_replan = True

    # Check if remaining path became blocked by newly mapped walls
    if _has_goal and _current_path:
        for p_idx in range(len(_current_path)):
            p_gx, p_gy = _current_path[p_idx]
            if not _is_passable(p_gx, p_gy):
                path_blocked = True
                break

    if not _has_goal or not _current_path or path_blocked or (step - _last_plan_step >= 10):
        need_replan = True

    cdef list clusters, all_frontiers, cand_list, cand_path, best_path
    cdef double cand_cost, score, best_score
    cdef int cgx, cgy, csize, best_gx, best_gy
    cdef tuple door_res

    if need_replan:
        _last_plan_step = step
        clusters, all_frontiers = detect_frontiers(2)
        _last_frontiers = all_frontiers

        # If current goal is still valid, just refresh A* path to it
        if _has_goal:
            cand_path, cand_cost = astar_path(gx_p, gy_p, _goal_gx, _goal_gy)
            if cand_cost >= 0.0:
                _current_path = cand_path
            else:
                if _goal_is_door:
                    _mark_door_tried(_door_face_gx, _door_face_gy, 2, step + 300)
                elif _goal_is_pickup:
                    if _pickup_target_is_health:
                        _seen_health_pickups.pop(_pickup_target_id, None)
                    else:
                        _seen_ammo_pickups.pop(_pickup_target_id, None)
                elif not _goal_is_exit:
                    _blacklist_area(_goal_gx, _goal_gy, 2, step + 300)
                _has_goal = False
                _goal_is_door = False
                _goal_is_pickup = False
                _goal_is_exit = False
                _current_path = []

        # Pick a new frontier goal if we don't have one
        if not _has_goal:
            cand_list = []
            for cgx, cgy, csize in clusters:
                if _perm_blacklist_view[cgy, cgx] != 0 or _blacklist_until_view[cgy, cgx] > step:
                    continue
                cand_list.append((_octile_h(gx_p, gy_p, cgx, cgy), cgx, cgy, csize))
            cand_list.sort()

            best_score = 1e18
            best_path = []
            best_gx = gx_p
            best_gy = gy_p
            for _, cgx, cgy, csize in cand_list[:16]:
                cand_path, cand_cost = astar_path(gx_p, gy_p, cgx, cgy)
                if cand_cost < 0.0:
                    _blacklist_area(cgx, cgy, 2, step + 300)
                    continue
                score = cand_cost / (1.0 + 0.5 * sqrt(<double>csize))
                if score < best_score:
                    best_score = score
                    best_path = cand_path
                    best_gx = cgx
                    best_gy = cgy

            if best_path:
                _has_goal = True
                _goal_is_door = False
                _goal_is_pickup = False
                _goal_is_exit = False
                _goal_gx = best_gx
                _goal_gy = best_gy
                _goal_best_dist = 1e18
                _goal_progress_step = step
                _current_path = best_path
            else:
                # No reachable frontiers remain: try USE on door-like obstacles
                door_res = _select_door_candidate(gx_p, gy_p, step)
                if door_res is not None:
                    _has_goal = True
                    _goal_is_door = True
                    _goal_is_pickup = False
                    _goal_is_exit = False
                    _goal_gx = door_res[0]
                    _goal_gy = door_res[1]
                    _door_face_gx = door_res[2]
                    _door_face_gy = door_res[3]
                    _goal_best_dist = 1e18
                    _goal_progress_step = step
                    _current_path = door_res[4]
                else:
                    # Exhausted all candidates: clear blacklists/door-tried and spin to scan
                    _blacklist_until_arr.fill(0)
                    _door_tried_until_arr.fill(0)
                    _current_path = []
                    return [0, 0, 1, 0, 0, 0, 0, 0, 0, 0.0]

    # Path follower: lookahead waypoint, SPEED on, turning dead zone
    if not _current_path:
        return [0, 0, 1, 0, 0, 0, 0, 0, 0, 0.0]

    cdef int best_i = 0
    cdef double min_d2 = 1e18
    cdef double wx_i, wy_i, d2
    cdef int n_pts = len(_current_path)
    for p_idx in range(n_pts):
        p_gx, p_gy = _current_path[p_idx]
        wx_i = _map_origin_x + (<double>(p_gx - GRID_CENTER_VAL)) * CELL_SIZE_VAL
        wy_i = _map_origin_y + (<double>(p_gy - GRID_CENTER_VAL)) * CELL_SIZE_VAL
        d2 = (wx_i - px) * (wx_i - px) + (wy_i - py) * (wy_i - py)
        if d2 < min_d2:
            min_d2 = d2
            best_i = p_idx

    # Pick lookahead waypoint >= 48 Doom units (~3 cells) ahead along the path
    cdef int look_i = n_pts - 1
    cdef double look_wx = _map_origin_x + (<double>(_current_path[look_i][0] - GRID_CENTER_VAL)) * CELL_SIZE_VAL
    cdef double look_wy = _map_origin_y + (<double>(_current_path[look_i][1] - GRID_CENTER_VAL)) * CELL_SIZE_VAL
    for p_idx in range(best_i, n_pts):
        p_gx, p_gy = _current_path[p_idx]
        wx_i = _map_origin_x + (<double>(p_gx - GRID_CENTER_VAL)) * CELL_SIZE_VAL
        wy_i = _map_origin_y + (<double>(p_gy - GRID_CENTER_VAL)) * CELL_SIZE_VAL
        if (wx_i - px) * (wx_i - px) + (wy_i - py) * (wy_i - py) >= 48.0 * 48.0:
            look_wx = wx_i
            look_wy = wy_i
            break

    desired_deg = atan2(look_wy - py, look_wx - px) * (180.0 / M_PI)
    err_deg = _wrap_angle_deg(desired_deg - angle_deg)

    # Smooth continuous yaw steering via TURN_LEFT_RIGHT_DELTA (respects --smooth max turn rate)
    fwd = 1 if fabs(err_deg) <= (60.0 if _smooth_mode else 75.0) else 0
    return [fwd, 0, 0, 0, 0, 0, 0, 0, 1, _clamp_turn_delta(err_deg, 60.0)]
