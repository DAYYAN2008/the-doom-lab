# cython: language_level=3
cimport numpy as cnp

cnp.import_array()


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
