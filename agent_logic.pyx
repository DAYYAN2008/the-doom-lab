# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
cimport numpy as cnp
import numpy as np
from libc.math cimport sin, cos, tan, floor, M_PI

cnp.import_array()

# Empirically calibrated sensor constants for ViZDoom 1.3.3 (freedoom2.wad, 4:3)
DEF DEPTH_SCALE_DEFAULT = 7.125       # Doom map units per uint8 depth tick
DEF FOV_X_DEG_DEFAULT = 90.0          # Horizontal FOV at 4:3 (RES_160X120 / RES_800X600)
DEF HORIZON_TOP_FRAC_DEFAULT = 0.40   # Top of horizon slice (avoids ceiling/sky)
DEF HORIZON_BOT_FRAC_DEFAULT = 0.55   # Bottom of horizon slice (avoids floor/weapon)
DEF DEPTH_MAX_RAW = 255               # Saturated / max-range uint8 depth value

# Occupancy grid constants (256x256 @ 24.0 units/cell = 6144x6144 Doom units)
DEF GRID_SIZE_VAL = 256
DEF GRID_CENTER_VAL = 128
DEF CELL_SIZE_VAL = 24.0
DEF L_FREE_VAL = -1
DEF L_OCC_VAL = 3
DEF LOG_ODDS_MIN_VAL = -12
DEF LOG_ODDS_MAX_VAL = 12
DEF NAV_THRES_FREE = -2
DEF NAV_THRES_OCC = 2

DEF NAV_UNKNOWN_VAL = 0
DEF NAV_FREE_VAL = 1
DEF NAV_OCCUPIED_VAL = 2

# GameVariable indices matching main.py GAME_VARIABLES
DEF GV_HEALTH = 0
DEF GV_AMMO2 = 1
DEF GV_POSITION_X = 2
DEF GV_POSITION_Y = 3
DEF GV_ANGLE = 4
DEF GV_KILLCOUNT = 5

DEPTH_SCALE = DEPTH_SCALE_DEFAULT
DEFAULT_FOV_DEG = FOV_X_DEG_DEFAULT
HORIZON_TOP_FRAC = HORIZON_TOP_FRAC_DEFAULT
HORIZON_BOT_FRAC = HORIZON_BOT_FRAC_DEFAULT

GRID_SIZE = GRID_SIZE_VAL
CELL_SIZE = CELL_SIZE_VAL
NAV_UNKNOWN = NAV_UNKNOWN_VAL
NAV_FREE = NAV_FREE_VAL
NAV_OCCUPIED = NAV_OCCUPIED_VAL

# Persistent 2D occupancy map state
cdef cnp.ndarray _log_odds_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.int8)
cdef cnp.ndarray _nav_grid_arr = np.zeros((GRID_SIZE_VAL, GRID_SIZE_VAL), dtype=np.uint8)
cdef signed char[:, ::1] _log_odds_view = _log_odds_arr
cdef unsigned char[:, ::1] _nav_grid_view = _nav_grid_arr
cdef double _map_origin_x = 0.0
cdef double _map_origin_y = 0.0
cdef bint _map_initialized = False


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
    the per-column minimum valid depth in [1, 254], and back-projects through the
    calibrated pinhole model into Doom world space.

    Returns a dict with:
      - world_x: float64[W] world X hit (or max-range endpoint when is_wall_hit == 0)
      - world_y: float64[W] world Y hit (or max-range endpoint when is_wall_hit == 0)
      - is_wall_hit: uint8[W] (1 = valid wall hit, 0 = non-wall / max-range ray)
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

    cdef int y_start = <int>(slice_top_frac * h)
    cdef int y_end = <int>(slice_bot_frac * h)
    if y_start < 0:
        y_start = 0
    if y_end > h:
        y_end = h
    if y_end <= y_start:
        y_end = y_start + 1 if y_start + 1 <= h else h

    cdef cnp.ndarray[cnp.float64_t, ndim=1] world_x_arr = np.empty(w, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] world_y_arr = np.empty(w, dtype=np.float64)
    cdef cnp.ndarray[cnp.uint8_t, ndim=1] is_hit_arr = np.empty(w, dtype=np.uint8)

    cdef double[::1] world_x = world_x_arr
    cdef double[::1] world_y = world_y_arr
    cdef unsigned char[::1] is_hit = is_hit_arr

    cdef double theta = angle_deg * (M_PI / 180.0)
    cdef double fwd_x = cos(theta)
    cdef double fwd_y = sin(theta)
    cdef double right_x = sin(theta)
    cdef double right_y = -cos(theta)

    cdef double half_w = 0.5 * w
    cdef double tan_half_fov = tan(0.5 * fov_deg * (M_PI / 180.0))
    cdef double max_range = (<double>DEPTH_MAX_RAW) * depth_scale

    cdef int u, y
    cdef unsigned char d, lbl_val, min_d
    cdef double x_ndc, z_c, x_c

    for u in range(w):
        min_d = DEPTH_MAX_RAW
        for y in range(y_start, y_end):
            d = depth_buf[y, u]
            if d == 0 or d >= DEPTH_MAX_RAW:
                continue
            if has_mask:
                lbl_val = labels_buf[y, u]
                if dynamic_label_mask[lbl_val] != 0:
                    continue
            if d < min_d:
                min_d = d

        x_ndc = ((<double>u + 0.5) - half_w) / half_w
        if min_d < DEPTH_MAX_RAW:
            is_hit[u] = 1
            z_c = (<double>min_d) * depth_scale
        else:
            is_hit[u] = 0
            z_c = max_range

        x_c = z_c * x_ndc * tan_half_fov
        world_x[u] = player_x + z_c * fwd_x + x_c * right_x
        world_y[u] = player_y + z_c * fwd_y + x_c * right_y

    return {
        "world_x": world_x_arr,
        "world_y": world_y_arr,
        "is_wall_hit": is_hit_arr,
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
    int x0,
    int y0,
    int x1,
    int y1,
    bint mark_occupied,
) noexcept nogil:
    """Trace an integer Bresenham ray from (x0, y0) to (x1, y1), updating log-odds in [-12, 12]."""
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
            if mark_occupied and 0 <= cx < GRID_SIZE_VAL and 0 <= cy < GRID_SIZE_VAL:
                val = <int>grid[cy, cx] + L_OCC_VAL
                if val > LOG_ODDS_MAX_VAL:
                    val = LOG_ODDS_MAX_VAL
                grid[cy, cx] = <signed char>val
            break

        if 0 <= cx < GRID_SIZE_VAL and 0 <= cy < GRID_SIZE_VAL:
            val = <int>grid[cy, cx] + L_FREE_VAL
            if val < LOG_ODDS_MIN_VAL:
                val = LOG_ODDS_MIN_VAL
            grid[cy, cx] = <signed char>val

        e2 = 2 * err
        if e2 >= dy:
            err += dy
            cx += sx
        if e2 <= dx:
            err += dx
            cy += sy


cpdef void reset_occupancy_map(double start_x, double start_y):
    """Reset log-odds and navigation grids, anchoring (start_x, start_y) at grid center (128, 128)."""
    global _map_origin_x, _map_origin_y, _map_initialized
    cdef int y, x
    for y in range(GRID_SIZE_VAL):
        for x in range(GRID_SIZE_VAL):
            _log_odds_view[y, x] = 0
            _nav_grid_view[y, x] = NAV_UNKNOWN_VAL
    _map_origin_x = start_x
    _map_origin_y = start_y
    _map_initialized = True


cpdef cnp.ndarray[cnp.uint8_t, ndim=2] build_nav_grid():
    """Classify log_odds_grid into UNKNOWN(0)/FREE(1)/OCCUPIED(2) and inflate obstacles by 1 cell."""
    cdef int y, x, ny, nx
    cdef int y_lo, y_hi, x_lo, x_hi
    cdef signed char lo_val

    # Pass 1: base classification
    for y in range(GRID_SIZE_VAL):
        for x in range(GRID_SIZE_VAL):
            lo_val = _log_odds_view[y, x]
            if lo_val <= NAV_THRES_FREE:
                _nav_grid_view[y, x] = NAV_FREE_VAL
            elif lo_val >= NAV_THRES_OCC:
                _nav_grid_view[y, x] = NAV_OCCUPIED_VAL
            else:
                _nav_grid_view[y, x] = NAV_UNKNOWN_VAL

    # Pass 2: 1-cell C-space inflation around raw occupied cells
    for y in range(GRID_SIZE_VAL):
        for x in range(GRID_SIZE_VAL):
            if _log_odds_view[y, x] >= NAV_THRES_OCC:
                y_lo = y - 1 if y > 0 else 0
                y_hi = y + 1 if y + 1 < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
                x_lo = x - 1 if x > 0 else 0
                x_hi = x + 1 if x + 1 < GRID_SIZE_VAL else GRID_SIZE_VAL - 1
                for ny in range(y_lo, y_hi + 1):
                    for nx in range(x_lo, x_hi + 1):
                        _nav_grid_view[ny, nx] = NAV_OCCUPIED_VAL

    return _nav_grid_arr.copy()


cpdef cnp.ndarray[cnp.uint8_t, ndim=2] get_nav_grid():
    """Return a copy of the current 256x256 navigation grid (0=Unknown, 1=Free, 2=Occupied)."""
    return _nav_grid_arr.copy()


cpdef cnp.ndarray[cnp.int8_t, ndim=2] get_log_odds_grid():
    """Return a copy of the raw 256x256 int8 log-odds grid in [-12, +12]."""
    return _log_odds_arr.copy()


cpdef dict get_occupancy_stats():
    """Return cell counts (free_cells, occupied_cells, unknown_cells) from the current nav_grid."""
    cdef int y, x
    cdef int free_cnt = 0
    cdef int occ_cnt = 0
    cdef int unk_cnt = 0
    cdef unsigned char v
    for y in range(GRID_SIZE_VAL):
        for x in range(GRID_SIZE_VAL):
            v = _nav_grid_view[y, x]
            if v == NAV_FREE_VAL:
                free_cnt += 1
            elif v == NAV_OCCUPIED_VAL:
                occ_cnt += 1
            else:
                unk_cnt += 1
    return {
        "free_cells": free_cnt,
        "occupied_cells": occ_cnt,
        "unknown_cells": unk_cnt,
    }


cpdef dict update_occupancy_map(
    const unsigned char[:, ::1] depth_buf,
    const unsigned char[:, ::1] labels_buf,
    object labels_meta,
    cnp.ndarray[cnp.float64_t, ndim=1] game_vars,
):
    """Project depth_buf to world space, raycast into log_odds_grid, and refresh nav_grid."""
    if game_vars is None or game_vars.shape[0] <= GV_ANGLE:
        raise ValueError("game_vars must contain at least 5 elements (up to ANGLE)")

    cdef double px = game_vars[GV_POSITION_X]
    cdef double py = game_vars[GV_POSITION_Y]
    cdef double angle_deg = game_vars[GV_ANGLE]

    if not _map_initialized:
        reset_occupancy_map(px, py)

    cdef cnp.ndarray[cnp.uint8_t, ndim=1] dyn_mask = build_dynamic_label_mask(labels_meta)
    cdef dict proj = project_depth_to_world(
        depth_buf,
        labels_buf,
        px,
        py,
        angle_deg,
        dyn_mask,
    )

    cdef double[::1] wx_view = proj["world_x"]
    cdef double[::1] wy_view = proj["world_y"]
    cdef unsigned char[::1] hit_view = proj["is_wall_hit"]
    cdef int n_rays = wx_view.shape[0]
    cdef int gx_p = _world_to_grid_coord(px, _map_origin_x)
    cdef int gy_p = _world_to_grid_coord(py, _map_origin_y)
    cdef int u, gx_h, gy_h
    cdef bint is_hit

    with nogil:
        for u in range(n_rays):
            gx_h = _world_to_grid_coord(wx_view[u], _map_origin_x)
            gy_h = _world_to_grid_coord(wy_view[u], _map_origin_y)
            is_hit = hit_view[u] != 0
            bresenham_ray(_log_odds_view, gx_p, gy_p, gx_h, gy_h, is_hit)

    build_nav_grid()
    return proj


cpdef list decide_action(
    cnp.ndarray[cnp.uint8_t, ndim=3] screen_buf,
    cnp.ndarray[cnp.uint8_t, ndim=2] depth_buf,
    cnp.ndarray[cnp.uint8_t, ndim=2] labels_buf,
    cnp.ndarray[cnp.float64_t, ndim=1] game_vars,
    int step,
):
    if screen_buf is None or depth_buf is None or labels_buf is None or game_vars is None:
        raise ValueError("screen_buf, depth_buf, labels_buf, and game_vars must not be None")

    cdef int h = screen_buf.shape[0]
    cdef int w = screen_buf.shape[1]
    cdef int c = screen_buf.shape[2]
    if h <= 0 or w <= 0 or c < 3:
        raise ValueError("screen_buf must have shape (H, W, >=3) with H > 0 and W > 0")
    if depth_buf.shape[0] != h or depth_buf.shape[1] != w:
        raise ValueError("depth_buf must have shape (H, W) matching screen_buf")
    if labels_buf.shape[0] != h or labels_buf.shape[1] != w:
        raise ValueError("labels_buf must have shape (H, W) matching screen_buf")
    if game_vars.shape[0] <= 0:
        raise ValueError("game_vars must be non-empty")

    if step < 0:
        step = 0

    cdef int y_start = h // 3
    cdef int y_end = (2 * h) // 3
    cdef int x_start = w // 3
    cdef int x_end = (2 * w) // 3

    cdef int y, x
    cdef int r, g, b
    cdef int target_hits = 0
    cdef long long target_x_sum = 0
    cdef int center_x = w // 2

    # Scan central aim window for high-contrast/reddish targets
    for y in range(y_start, y_end, 4):
        for x in range(x_start, x_end, 4):
            r = screen_buf[y, x, 0]
            g = screen_buf[y, x, 1]
            b = screen_buf[y, x, 2]
            if r > 150 and g < 90 and b < 90:
                target_hits += 1
                target_x_sum += x

    # Actions: [MOVE_FORWARD, MOVE_BACKWARD, TURN_LEFT, TURN_RIGHT,
    #           MOVE_LEFT, MOVE_RIGHT, ATTACK, USE, SPEED]
    cdef int fwd = 1
    cdef int back = 0
    cdef int turn_l = 0
    cdef int turn_r = 0
    cdef int strafe_l = 0
    cdef int strafe_r = 0
    cdef int attack = 0
    cdef int use = 0
    cdef int speed = 1

    cdef int avg_x
    if target_hits > 6:
        avg_x = <int>(target_x_sum // target_hits)
        if avg_x < center_x - 25:
            turn_l = 1
        elif avg_x > center_x + 25:
            turn_r = 1
        else:
            attack = 1
            fwd = 0
        strafe_l = 1 if ((step // 15) % 2 == 0) else 0
        strafe_r = 1 - strafe_l
    else:
        # Patrol / explore with periodic turns so it doesn't stay wedged on one wall
        if (step % 90) < 18:
            turn_r = 1
            fwd = 0
        elif (step % 180) > 155:
            strafe_r = 1

    return [fwd, back, turn_l, turn_r, strafe_l, strafe_r, attack, use, speed]
