"""Deterministic unit tests for route simplification, CSV parsing, and results logging."""

import csv
import os
import tempfile
import unittest

from doom_lab.config import RESULTS_CSV_HEADER, ROUTE_WP_DOOR, ROUTE_WP_EXIT, ROUTE_WP_MOVE
from doom_lab.evaluation import append_result_csv, summarize_benchmark_results
from doom_lab.route import _rdp_simplify, _shortcut_self_loops, load_route_from_csv


class TestRouteAndCSV(unittest.TestCase):
    def test_rdp_simplify_removes_collinear_points(self):
        pts = [(0.0, 0.0), (10.0, 0.5), (20.0, -0.5), (30.0, 0.0), (30.0, 30.0)]
        simp = _rdp_simplify(pts, eps=2.0)
        self.assertEqual(simp, [(0.0, 0.0), (30.0, 0.0), (30.0, 30.0)])

    def test_shortcut_self_loops_removes_backtrack(self):
        pts = [(0.0, 0.0), (20.0, 0.0), (40.0, 0.0), (5.0, 2.0), (60.0, 0.0)]
        out = _shortcut_self_loops(pts, tol=10.0)
        self.assertEqual(out, [(0.0, 0.0), (5.0, 2.0), (60.0, 0.0)])

    def test_load_route_from_synthetic_csv_preserves_door_and_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "route.csv")
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["episode", "tic", "pos_x", "pos_y", "angle", "use_pressed", "outcome"])
                w.writerow([1, 1, 0.0, 0.0, 0.0, 0, "exit"])
                w.writerow([1, 5, 50.0, 0.0, 0.0, 0, "exit"])
                w.writerow([1, 10, 100.0, 0.0, 5.0, 1, "exit"])
                w.writerow([1, 12, 105.0, 0.0, 7.0, 1, "exit"])  # merged into same door
                w.writerow([1, 20, 250.0, 0.0, 0.0, 0, "exit"])
                w.writerow([1, 30, 300.0, 0.0, 90.0, 1, "exit"])  # exit switch

            wps, meta = load_route_from_csv(path)
            self.assertEqual(len(meta["doors"]), 1)
            self.assertIsNotNone(meta["exit"])
            self.assertEqual(meta["doors"][0][3], 7.0)  # keeps final USE angle in cluster
            self.assertEqual(wps[-1][2], ROUTE_WP_EXIT)
            self.assertEqual(wps[0][2], ROUTE_WP_MOVE)
            self.assertTrue(any(wp[2] == ROUTE_WP_DOOR for wp in wps))

    def test_load_real_run1_csv_if_present(self):
        run1 = os.path.join(os.path.dirname(os.path.dirname(__file__)), "run1.csv")
        if not os.path.exists(run1):
            self.skipTest("run1.csv not present")
        wps, meta = load_route_from_csv(run1)
        self.assertEqual(meta["num_waypoints"], 81)
        self.assertEqual(len(wps), 81)
        self.assertEqual(len(meta["doors"]), 4)
        self.assertIsNotNone(meta["exit"])
        self.assertLess(meta["simplified_length"], meta["raw_length"])

    def test_append_result_csv_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = os.path.join(tmp, "res.csv")
            append_result_csv(out_csv, "route", 2, 1000, "exit", 650, 99.0, 6, 4.0)
            append_result_csv(out_csv, "route", 2, 1001, "death", 300, 0.0, 2, 105.0)
            with open(out_csv, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], RESULTS_CSV_HEADER)
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[1][3], "exit")
            self.assertEqual(rows[2][3], "death")

        summary = summarize_benchmark_results(
            [
                {
                    "outcome": "exit",
                    "tics": 650,
                    "hp": 99.0,
                    "kills": 6,
                    "damage_taken": 4.0,
                    "explored_cells": 8000,
                    "free_cells": 6000,
                    "failures": [],
                },
                {
                    "outcome": "death",
                    "tics": 300,
                    "hp": 0.0,
                    "kills": 2,
                    "damage_taken": 105.0,
                    "explored_cells": 4000,
                    "free_cells": 3000,
                    "failures": [{"wp_idx": 40}],
                },
            ],
            [0.15, 0.25],
            skill=2,
            base_seed=1000,
        )
        self.assertEqual(summary["exits"], 1)
        self.assertEqual(summary["deaths"], 1)
        self.assertAlmostEqual(summary["completion_pct"], 50.0)
        self.assertEqual(summary["failure_points"], 1)


if __name__ == "__main__":
    unittest.main()
