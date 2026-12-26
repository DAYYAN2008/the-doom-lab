"""Optional ViZDoom integration smoke tests (gracefully skipped if ViZDoom/WAD is absent)."""

import os
import unittest
import numpy as np

import agent_logic

try:
    import vizdoom as vzd
    from doom_lab.environment import AGENT_BUTTONS, create_agent_game, downscale_buffers_for_logic, resolve_wad_path
    from doom_lab.route import load_route_from_csv

    _HAS_VIZDOOM = True
    try:
        resolve_wad_path("freedoom2.wad")
    except FileNotFoundError:
        _HAS_VIZDOOM = False
except Exception:
    _HAS_VIZDOOM = False


@unittest.skipUnless(_HAS_VIZDOOM, "ViZDoom or freedoom2.wad not available")
class TestVizDoomIntegration(unittest.TestCase):
    def _run_short_episode(self, route_path=None, resolution="160x120", steps=25):
        if route_path:
            wps, _ = load_route_from_csv(route_path)
            agent_logic.set_route(wps)
        else:
            agent_logic.clear_route()
        agent_logic.clear_exit_goal()
        agent_logic.set_smooth_mode(False)

        game = create_agent_game(resolution=resolution, skill=2, episode_timeout=1000)
        try:
            game.set_seed(1000)
            game.new_episode()
            for step in range(steps):
                if game.is_episode_finished():
                    break
                state = game.get_state()
                self.assertIsNotNone(state)
                gv = np.asarray(state.game_variables, dtype=np.float64)
                l_scr, l_dep, l_lbl, l_meta = downscale_buffers_for_logic(
                    state.screen_buffer, state.depth_buffer, state.labels_buffer, state.labels
                )
                self.assertEqual(l_dep.shape, (120, 160))
                if step == 0:
                    agent_logic.reset_occupancy_map(float(gv[2]), float(gv[3]))
                agent_logic.update_occupancy_map(l_dep, l_lbl, l_meta, gv)
                action = agent_logic.decide_action(l_scr, l_dep, l_lbl, gv, step, l_meta)
                self.assertEqual(len(action), len(AGENT_BUTTONS))
                game.make_action(action, 1)
            stats = agent_logic.get_occupancy_stats()
            self.assertGreater(stats["free_cells"], 0)
        finally:
            game.close()

    def test_exploration_smoke_160x120(self):
        self._run_short_episode(route_path=None, resolution="160x120", steps=25)

    def test_route_smoke_160x120(self):
        run1 = os.path.join(os.path.dirname(os.path.dirname(__file__)), "run1.csv")
        self.assertTrue(os.path.exists(run1))
        self._run_short_episode(route_path=run1, resolution="160x120", steps=25)

    def test_highres_downscale_smoke_800x600(self):
        self._run_short_episode(route_path=None, resolution="800x600", steps=10)


if __name__ == "__main__":
    unittest.main()
