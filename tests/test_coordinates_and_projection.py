"""Deterministic unit tests for world/grid conversions, depth projection, and window-sill detection."""

import types
import unittest
import numpy as np

import agent_logic


class TestCoordinatesAndProjection(unittest.TestCase):
    def setUp(self):
        agent_logic.reset_episode_state(100.0, -200.0, clear_persistent_goals=True)

    def test_world_to_grid_origin_and_roundtrip(self):
        cx = agent_logic.GRID_SIZE // 2
        self.assertEqual(agent_logic.world_to_grid(100.0, -200.0), (cx, cx))
        self.assertEqual(agent_logic.grid_to_world(cx, cx), (100.0, -200.0))

        for gx, gy in [(cx + 5, cx - 3), (cx - 12, cx + 20), (10, 300)]:
            wx, wy = agent_logic.grid_to_world(gx, gy)
            self.assertEqual(agent_logic.world_to_grid(wx, wy), (gx, gy))

    def test_depth_offset_calibration_and_cardinal_angles(self):
        depth = np.full((120, 160), 20, dtype=np.uint8)
        labels = np.zeros((120, 160), dtype=np.uint8)
        expected_z = (20.0 + agent_logic.DEPTH_OFFSET) * agent_logic.DEPTH_SCALE
        self.assertAlmostEqual(expected_z, 149.625, places=3)

        # Facing East (0 deg)
        r0 = agent_logic.project_depth_to_world(depth, labels, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(float(r0["world_x"][80]), expected_z, places=2)
        self.assertEqual(int(r0["is_wall_hit"][80]), 1)
        self.assertEqual(int(r0["is_valid_ray"][80]), 1)

        # Facing North (90 deg)
        r90 = agent_logic.project_depth_to_world(depth, labels, 0.0, 0.0, 90.0)
        self.assertAlmostEqual(float(r90["world_y"][80]), expected_z, places=2)

        # Facing West (180 deg)
        r180 = agent_logic.project_depth_to_world(depth, labels, 0.0, 0.0, 180.0)
        self.assertAlmostEqual(float(r180["world_x"][80]), -expected_z, places=2)

        # Facing South (270 deg)
        r270 = agent_logic.project_depth_to_world(depth, labels, 0.0, 0.0, 270.0)
        self.assertAlmostEqual(float(r270["world_y"][80]), -expected_z, places=2)

    def test_resolution_dependent_wall_saturation(self):
        for w, h, sat in [(160, 120, 63), (320, 240, 127), (640, 480, 255)]:
            depth = np.full((h, w), sat, dtype=np.uint8)
            labels = np.zeros((h, w), dtype=np.uint8)
            res = agent_logic.project_depth_to_world(depth, labels, 0.0, 0.0, 0.0)
            self.assertEqual(int(res["is_wall_hit"][w // 2]), 0, f"sat={sat} at {w}x{h} must be free ray")
            self.assertEqual(int(res["is_valid_ray"][w // 2]), 1, f"sat={sat} at {w}x{h} must be valid ray")

    def test_dynamic_label_mask_filters_actors(self):
        lbl = types.SimpleNamespace(value=7)
        mask = agent_logic.build_dynamic_label_mask([lbl])
        self.assertEqual(int(mask[7]), 1)
        self.assertEqual(int(mask[0]), 0)
        self.assertEqual(int(mask[1]), 0)

        depth = np.full((120, 160), 20, dtype=np.uint8)
        labels = np.full((120, 160), 7, dtype=np.uint8)
        res = agent_logic.project_depth_to_world(depth, labels, 0.0, 0.0, 0.0, mask)
        self.assertEqual(int(res["is_valid_ray"][80]), 0)
        self.assertEqual(int(res["is_wall_hit"][80]), 0)

    def test_window_sill_detection_distinguishes_sill_from_uniform_wall(self):
        # Uniform flat wall -> zero sill detections
        depth = np.full((120, 160), 20, dtype=np.uint8)
        labels = np.zeros((120, 160), dtype=np.uint8)
        self.assertEqual(agent_logic.detect_window_sills(depth, labels, 0.0, 0.0, 0.0), [])

        # Synthetic waist-high sill: far opening eye-level (d=60) over close lower wall (d=12, rows 62..78)
        sill_depth = np.full((120, 160), 60, dtype=np.uint8)
        sill_depth[62:78, 70:90] = 12
        sill_labels = np.zeros((120, 160), dtype=np.uint8)
        sill_labels[78:, :] = 1  # floor flat
        dets = agent_logic.detect_window_sills(sill_depth, sill_labels, 100.0, -200.0, 0.0)
        self.assertEqual(len(dets), 20)
        expected_x = 100.0 + (12.0 + agent_logic.DEPTH_OFFSET) * agent_logic.DEPTH_SCALE
        self.assertAlmostEqual(dets[10][0], expected_x, delta=2.0)

        # Short stair riser (only 3 pixels tall) -> NOT flagged as waist-high sill
        stair_depth = np.full((120, 160), 60, dtype=np.uint8)
        stair_depth[72:75, 70:90] = 12
        stair_labels = np.zeros((120, 160), dtype=np.uint8)
        stair_labels[75:, :] = 1
        self.assertEqual(agent_logic.detect_window_sills(stair_depth, stair_labels, 100.0, -200.0, 0.0), [])


if __name__ == "__main__":
    unittest.main()
