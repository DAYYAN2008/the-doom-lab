"""Deterministic unit tests for episode state reset, diagnostics, and invalid-input validation."""

import os
import tempfile
import unittest
import numpy as np

import agent_logic
from doom_lab.config import AgentRuntimeConfig, validate_positive_int, validate_resolution, validate_skill
from doom_lab.environment import downscale_buffers_for_logic, resolve_wad_path
from doom_lab.route import load_route_from_csv


class TestResetAndValidation(unittest.TestCase):
    def test_reset_episode_state_clears_all_state(self):
        agent_logic.set_exit_goal(228.0, -648.2)
        agent_logic.set_route([(0.0, 0.0, 0, 0.0), (100.0, 0.0, 2, 0.0)])
        agent_logic.set_smooth_mode(True, 10.0)
        depth = np.full((120, 160), 15, dtype=np.uint8)
        labels = np.zeros((120, 160), dtype=np.uint8)
        gv = np.array([100.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        agent_logic.update_occupancy_map(depth, labels, [], gv)

        agent_logic.reset_episode_state(50.0, -50.0, clear_persistent_goals=True)
        stats = agent_logic.get_occupancy_stats()
        self.assertEqual(stats["free_cells"], 0)
        self.assertEqual(stats["occupied_cells"], 0)
        self.assertEqual(stats["visited_cells"], 0)
        self.assertEqual(stats["unknown_cells"], agent_logic.GRID_SIZE * agent_logic.GRID_SIZE)

        diag = agent_logic.get_agent_diagnostics()
        cx = agent_logic.GRID_SIZE // 2
        self.assertEqual(diag["mode"], "explore")
        self.assertEqual(diag["active_bounds"], (cx, cx, cx, cx))
        self.assertEqual(diag["goal_kind"], "none")
        self.assertEqual(diag["route_num_waypoints"], 0)
        agent_logic.set_smooth_mode(False)

    def test_config_and_validator_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            validate_skill(0)
        with self.assertRaises(ValueError):
            validate_skill(6)
        with self.assertRaises(ValueError):
            validate_resolution("1920x1080")
        with self.assertRaises(ValueError):
            validate_positive_int(0, "frame_skip", minimum=1)
        with self.assertRaises(ValueError):
            AgentRuntimeConfig(skill=9)
        with self.assertRaises(ValueError):
            AgentRuntimeConfig(max_turn_deg=0.0)

    def test_missing_files_and_bad_buffers_raise(self):
        with self.assertRaises(FileNotFoundError):
            resolve_wad_path("nonexistent_wad_file_xyz.wad")
        with self.assertRaises(FileNotFoundError):
            load_route_from_csv("nonexistent_route_xyz.csv")
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = os.path.join(tmp, "bad.csv")
            with open(bad_csv, "w", encoding="utf-8") as f:
                f.write("a,b,c\n1,2,3\n")
            with self.assertRaises(ValueError):
                load_route_from_csv(bad_csv)

        with self.assertRaises(ValueError):
            downscale_buffers_for_logic(
                np.zeros((120, 160, 3), dtype=np.uint8),
                np.zeros((60, 80), dtype=np.uint8),
                np.zeros((120, 160), dtype=np.uint8),
                [],
            )
        with self.assertRaises(ValueError):
            agent_logic.project_depth_to_world(
                np.zeros((120, 160), dtype=np.uint8),
                np.zeros((60, 80), dtype=np.uint8),
                0.0,
                0.0,
                0.0,
            )


if __name__ == "__main__":
    unittest.main()
