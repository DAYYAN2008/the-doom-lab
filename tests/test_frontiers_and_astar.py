"""Deterministic unit tests for frontier clustering and binary-heap 8-connected A*."""

import unittest
import numpy as np

import agent_logic


class TestFrontiersAndAStar(unittest.TestCase):
    def setUp(self):
        agent_logic.reset_episode_state(0.0, 0.0, clear_persistent_goals=True)

    def _carve_free_room(self, angle_deg=0.0, depth_val=25, steps=4):
        depth = np.full((120, 160), depth_val, dtype=np.uint8)
        labels = np.zeros((120, 160), dtype=np.uint8)
        gv = np.array([100.0, 50.0, 0.0, 0.0, angle_deg, 0.0, 0.0], dtype=np.float64)
        for _ in range(steps):
            agent_logic.update_occupancy_map(depth, labels, [], gv)

    def test_frontier_detection_on_open_raycast(self):
        # Max-range saturated free rays create an open boundary bordering UNKNOWN space
        depth = np.full((120, 160), 63, dtype=np.uint8)
        labels = np.zeros((120, 160), dtype=np.uint8)
        gv = np.array([100.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        for _ in range(3):
            agent_logic.update_occupancy_map(depth, labels, [], gv)

        clusters, all_frontiers = agent_logic.detect_frontiers(min_cluster_size=2)
        self.assertGreater(len(all_frontiers), 0)
        self.assertGreater(len(clusters), 0)
        # Every returned cluster centroid must be passable
        nav = agent_logic.get_nav_grid()
        for cgx, cgy, csize in clusters:
            self.assertGreaterEqual(csize, 2)
            self.assertIn(int(nav[cgy, cgx]), (agent_logic.NAV_FREE, agent_logic.NAV_INFLATED))

    def test_astar_trivial_and_unreachable_goals(self):
        self._carve_free_room(angle_deg=0.0, depth_val=25, steps=4)
        # Same start and goal -> length 1, cost 0.0
        path, cost = agent_logic.astar_path(160, 160, 160, 160)
        self.assertEqual(path, [(160, 160)])
        self.assertAlmostEqual(cost, 0.0)

        # Unmapped cell far outside explored region -> unreachable
        path, cost = agent_logic.astar_path(160, 160, 300, 300)
        self.assertEqual(path, [])
        self.assertEqual(cost, -1.0)

    def test_astar_finds_valid_path_and_never_cuts_corners(self):
        self._carve_free_room(angle_deg=0.0, depth_val=30, steps=4)
        nav = agent_logic.get_nav_grid()
        # Find a free cell east of spawn
        target = None
        for gx in range(165, 175):
            if int(nav[160, gx]) == agent_logic.NAV_FREE:
                target = (gx, 160)
        self.assertIsNotNone(target)

        path, cost = agent_logic.astar_path(160, 160, target[0], target[1])
        self.assertGreater(len(path), 1)
        self.assertGreater(cost, 0.0)
        self.assertEqual(path[0], (160, 160))
        self.assertEqual(path[-1], target)

        # Verify every diagonal step keeps both orthogonal neighbors passable (no corner cutting)
        for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
            self.assertLessEqual(abs(x1 - x0), 1)
            self.assertLessEqual(abs(y1 - y0), 1)
            self.assertIn(int(nav[y1, x1]), (agent_logic.NAV_FREE, agent_logic.NAV_INFLATED))
            if x1 != x0 and y1 != y0:
                self.assertIn(int(nav[y0, x1]), (agent_logic.NAV_FREE, agent_logic.NAV_INFLATED))
                self.assertIn(int(nav[y1, x0]), (agent_logic.NAV_FREE, agent_logic.NAV_INFLATED))


if __name__ == "__main__":
    unittest.main()
