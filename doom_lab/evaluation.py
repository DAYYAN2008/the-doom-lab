"""Episode outcome classification, metrics collection, CSV logging, and benchmark summaries."""

import csv
import os
from typing import Dict, List, Optional, Tuple
import numpy as np

from .config import RESULTS_CSV_HEADER, format_skill_label, vzd


def classify_episode_outcome(
    game,
    episode_timeout: int,
    stopped_by_max_steps: bool = False,
    interrupted: bool = False,
) -> str:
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


def collect_episode_metrics(
    game,
    outcome: str,
    last_tic: int,
    last_hp: float,
    last_kills: int,
    last_damage_taken: float,
) -> Tuple[int, float, int, float]:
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


def append_result_csv(
    csv_path: Optional[str],
    mode: str,
    skill: int,
    seed: Optional[int],
    outcome: str,
    tics: int,
    hp: float,
    kills: int,
    damage_taken: float,
) -> None:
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


def summarize_benchmark_results(
    results: List[Dict],
    all_latencies_ms: List[float],
    skill: int,
    base_seed: int,
    route_meta: Optional[Dict] = None,
    results_csv: Optional[str] = None,
) -> Dict:
    """Compute structured summary statistics and return them for printing/reporting."""
    n = len(results)
    exits = [r for r in results if r["outcome"] == "exit"]
    deaths = [r for r in results if r["outcome"] == "death"]
    timeouts = [r for r in results if r["outcome"] in ("timeout", "max_steps")]
    all_tics = [r["tics"] for r in results]
    exit_tics = [r["tics"] for r in exits]
    all_hps = [r["hp"] for r in results]
    all_kills = [r["kills"] for r in results]
    all_dmg = [r["damage_taken"] for r in results]
    all_explored = [r["explored_cells"] for r in results]
    all_free = [r["free_cells"] for r in results]

    lat_stats = None
    if all_latencies_ms:
        lat_arr = np.asarray(all_latencies_ms, dtype=np.float64)
        lat_stats = {
            "mean_ms": float(lat_arr.mean()),
            "median_ms": float(np.median(lat_arr)),
            "p95_ms": float(np.percentile(lat_arr, 95)),
            "steps": int(len(lat_arr)),
        }

    return {
        "skill": skill,
        "skill_label": format_skill_label(skill),
        "episodes": n,
        "base_seed": base_seed,
        "end_seed": base_seed + n - 1 if n else base_seed,
        "exits": len(exits),
        "deaths": len(deaths),
        "timeouts": len(timeouts),
        "completion_pct": (100.0 * len(exits) / n) if n else 0.0,
        "exit_tics_mean": float(np.mean(exit_tics)) if exit_tics else None,
        "exit_tics_median": float(np.median(exit_tics)) if exit_tics else None,
        "exit_tics_worst": int(max(exit_tics)) if exit_tics else None,
        "exit_tics_best": int(min(exit_tics)) if exit_tics else None,
        "all_tics_mean": float(np.mean(all_tics)) if all_tics else 0.0,
        "all_tics_median": float(np.median(all_tics)) if all_tics else 0.0,
        "hp_mean": float(np.mean(all_hps)) if all_hps else 0.0,
        "hp_min": float(min(all_hps)) if all_hps else 0.0,
        "hp_max": float(max(all_hps)) if all_hps else 0.0,
        "kills_mean": float(np.mean(all_kills)) if all_kills else 0.0,
        "kills_min": int(min(all_kills)) if all_kills else 0,
        "kills_max": int(max(all_kills)) if all_kills else 0,
        "dmg_mean": float(np.mean(all_dmg)) if all_dmg else 0.0,
        "dmg_min": float(min(all_dmg)) if all_dmg else 0.0,
        "dmg_max": float(max(all_dmg)) if all_dmg else 0.0,
        "explored_mean": float(np.mean(all_explored)) if all_explored else 0.0,
        "explored_min": int(min(all_explored)) if all_explored else 0,
        "explored_max": int(max(all_explored)) if all_explored else 0,
        "free_mean": float(np.mean(all_free)) if all_free else 0.0,
        "free_min": int(min(all_free)) if all_free else 0,
        "free_max": int(max(all_free)) if all_free else 0,
        "latency": lat_stats,
        "failure_points": sum(len(r.get("failures", [])) for r in results),
        "reference_tics": route_meta.get("reference_tics") if route_meta else None,
        "results_csv": results_csv,
    }
