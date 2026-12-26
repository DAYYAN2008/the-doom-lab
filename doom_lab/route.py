"""Human-recorded trajectory parsing, self-loop shortcutting, and RDP simplification."""

import csv
import math
import os
from typing import Dict, List, Tuple

from .config import ROUTE_WP_DOOR, ROUTE_WP_EXIT, ROUTE_WP_MOVE

REQUIRED_ROUTE_COLUMNS = {"tic", "pos_x", "pos_y", "angle"}


def _rdp_simplify(pts: List[Tuple[float, float]], eps: float) -> List[Tuple[float, float]]:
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


def _shortcut_self_loops(pts: List[Tuple[float, float]], tol: float) -> List[Tuple[float, float]]:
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


def load_route_from_csv(
    csv_path: str,
    use_merge_dist: float = 96.0,
    loop_tol: float = 16.0,
    rdp_eps: float = 8.0,
) -> Tuple[List[Tuple[float, float, int, float]], Dict]:
    """Extract simplified waypoints and merged USE actions (pos, angle) from a manual telemetry CSV.

    Returns (waypoints, meta) where each waypoint is (x, y, action_type, use_angle):
      - action_type 0 (ROUTE_WP_MOVE): normal waypoint
      - action_type 1 (ROUTE_WP_DOOR): required door USE action
      - action_type 2 (ROUTE_WP_EXIT): exit switch USE action
    """
    if not csv_path or not os.path.exists(csv_path):
        raise FileNotFoundError(f"Route CSV file not found: {csv_path!r}")
    if use_merge_dist < 0.0 or loop_tol < 0.0 or rdp_eps < 0.0:
        raise ValueError("use_merge_dist, loop_tol, and rdp_eps must be non-negative")

    by_ep = {}
    ep_outcome = {}
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        missing = REQUIRED_ROUTE_COLUMNS - fieldnames
        if missing:
            raise ValueError(
                f"Route CSV {csv_path!r} is missing required columns: {sorted(missing)}"
            )
        for line_no, row in enumerate(reader, start=2):
            if not row.get("pos_x") or not row.get("pos_y"):
                continue
            try:
                ep = int(row.get("episode", 1))
                tic = int(row["tic"])
                px = float(row["pos_x"])
                py = float(row["pos_y"])
                ang = float(row["angle"])
                use_p = int(row.get("use_pressed", 0))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid numeric value in {csv_path!r} at line {line_no}: {exc}"
                ) from exc
            by_ep.setdefault(ep, []).append((tic, px, py, ang, use_p))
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
        is_exit = (
            is_last
            and outcome == "exit"
            and (len(rows) - 1 - a_idx <= 5 or dist_to_end <= 48.0)
        )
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
        simp_len += math.hypot(
            waypoints[i][0] - waypoints[i - 1][0],
            waypoints[i][1] - waypoints[i - 1][1],
        )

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
