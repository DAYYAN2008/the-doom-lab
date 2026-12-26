"""Deterministic unit tests for log-odds updates, clamping, visited safeguard, inflation, and stats."""

import unittest
import numpy as np

import agent_logic


class TestOccupancyAndInflation(unittest.TestCase):
    def setUp(self):
        agent_logic.reset_episode_state(0.0, 0.0, clear_persistent_goals=True)

    def _observe_east_wall(self, depth_val=15, steps=1, px=0.0, py=0.0, angle=0.0):
        depth = np.full((120, 160), depth_val, dtype=np.uint8)
        labels = np.zeros((120, 160), dtype=np.uint8)
        gv = np.array([100.0, 50.0, px, py, angle, 0.0, 0.0], dtype=np.float64)
        for _ in range(steps):
            agent_logic.update_occupancy_map(depth, labels, [], gv)

    def test_log_odds_clamping_and_free_occ_updates(self):
        # Single frame at d=15 hits wall around gx = 160 + round(114/16) = 167
        self._observe_east_wall(depth_val=15, steps=1)
        lo = agent_logic.get_log_odds_grid()
        # Player cell gets free ray decrement (-1), never occupied (+3)
        self.assertEqual(int(lo[160, 160]), -1)
        # Wall endpoint gets +3 (single update per frame despite 160 columns!)
        wall_x = 160 + int(np.floor((15.0 + 1.0) * 7.125 / 16.0 + 0.5))
        self.assertEqual(int(lo[160, wall_x]), 3)

        # Repeated observations clamp to [-12, +12]
        self._observe_east_wall(depth_val=15, steps=20)
        lo2 = agent_logic.get_log_odds_grid()
        self.assertEqual(int(lo2[160, 160]), -12)
        self.assertEqual(int(lo2[160, wall_x]), 12)

    def test_free_only_inflation_never_inflates_unknown(self):
        self._observe_east_wall(depth_val=15, steps=3)
        nav = agent_logic.get_nav_grid()
        wall_x = 160 + int(np.floor((15.0 + 1.0) * 7.125 / 16.0 + 0.5))
        self.assertEqual(int(nav[160, wall_x]), agent_logic.NAV_OCCUPIED)
        # Cell directly in front of wall (free space) MUST be inflated
        self.assertEqual(int(nav[160, wall_x - 1]), agent_logic.NAV_INFLATED)
        # Cell directly behind wall (unknown space) MUST remain UNKNOWN, never INFLATED
        self.assertEqual(int(nav[160, wall_x + 1]), agent_logic.NAV_UNKNOWN)

    def test_visited_cell_safeguard_and_raw_conflict_counting(self):
        # Mark a wall at wall_x
        self._observe_east_wall(depth_val=15, steps=3)
        wall_x = 160 + int(np.floor((15.0 + 1.0) * 7.125 / 16.0 + 0.5))
        wx, wy = agent_logic.grid_to_world(wall_x, 160)
        # Now physically stand inside that previously-occupied cell
        depth = np.full((120, 160), 63, dtype=np.uint8)
        labels = np.zeros((120, 160), dtype=np.uint8)
        gv = np.array([100.0, 50.0, wx, wy, 0.0, 0.0, 0.0], dtype=np.float64)
        agent_logic.update_occupancy_map(depth, labels, [], gv)

        nav = agent_logic.get_nav_grid()
        # Visited cell is overridden from NAV_OCCUPIED to traversable (FREE, or INFLATED if adjacent wall remains)
        self.assertIn(int(nav[160, wall_x]), (agent_logic.NAV_FREE, agent_logic.NAV_INFLATED))
        stats = agent_logic.get_occupancy_stats()
        self.assertGreaterEqual(stats["visited_raw_occ_conflicts"], 1)

    def test_active_bounds_stats_match_full_grid_counts(self):
        self._observe_east_wall(depth_val=20, steps=4, px=0.0, py=0.0, angle=0.0)
        self._observe_east_wall(depth_val=18, steps=4, px=0.0, py=0.0, angle=90.0)
        nav = agent_logic.get_nav_grid()
        stats = agent_logic.get_occupancy_stats()

        total = (
            stats["free_cells"]
            + stats["raw_occupied_cells"]
            + stats["inflated_cells"]
            + stats["unknown_cells"]
        )
        self.assertEqual(total, agent_logic.GRID_SIZE * agent_logic.GRID_SIZE)
        self.assertEqual(stats["free_cells"], int(np.sum(nav == agent_logic.NAV_FREE)))
        self.assertEqual(stats["raw_occupied_cells"], int(np.sum(nav == agent_logic.NAV_OCCUPIED)))
        self.assertEqual(stats["inflated_cells"], int(np.sum(nav == agent_logic.NAV_INFLATED)))
        self.assertEqual(stats["unknown_cells"], int(np.sum(nav == agent_logic.NAV_UNKNOWN)))


if __name__ == "__main__":
    unittest.main()
