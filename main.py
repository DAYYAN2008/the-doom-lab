import argparse
import os
import time
import numpy as np
import vizdoom as vzd

import agent_logic


AGENT_BUTTONS = [
   vzd.Button.MOVE_FORWARD,
   vzd.Button.MOVE_BACKWARD,
   vzd.Button.TURN_LEFT,
   vzd.Button.TURN_RIGHT,
   vzd.Button.MOVE_LEFT,      # Strafe left
   vzd.Button.MOVE_RIGHT,     # Strafe right
   vzd.Button.ATTACK,
   vzd.Button.USE,            # Open doors / press switches
   vzd.Button.SPEED,          # Run / sprint
]

GAME_VARIABLES = [
   vzd.GameVariable.HEALTH,
   vzd.GameVariable.AMMO2,
   vzd.GameVariable.POSITION_X,
   vzd.GameVariable.POSITION_Y,
   vzd.GameVariable.ANGLE,
   vzd.GameVariable.KILLCOUNT,
]

RESOLUTIONS = {
   "160x120": vzd.ScreenResolution.RES_160X120,
   "320x240": vzd.ScreenResolution.RES_320X240,
   "640x480": vzd.ScreenResolution.RES_640X480,
   "800x600": vzd.ScreenResolution.RES_800X600,
}


def resolve_wad_path(wad_path="freedoom2.wad"):
   if os.path.isabs(wad_path) and os.path.exists(wad_path):
      return wad_path
   if os.path.exists(wad_path):
      return os.path.abspath(wad_path)
   bundled = os.path.join(os.path.dirname(vzd.__file__), wad_path)
   if os.path.exists(bundled):
      return bundled
   raise FileNotFoundError(f"Could not find WAD file: {wad_path}")


def create_agent_game(
   wad_path="freedoom2.wad",
   map_name="map01",
   skill=2,
   resolution="160x120",
   window_visible=False,
   episode_timeout=10500,
):
   if not (1 <= skill <= 5):
      raise ValueError("skill must be between 1 and 5")
   if resolution not in RESOLUTIONS:
      raise ValueError(f"Unsupported resolution '{resolution}'. Choose from: {list(RESOLUTIONS)}")

   game = vzd.DoomGame()
   try:
      game.set_doom_game_path(resolve_wad_path(wad_path))
      game.set_doom_map(map_name)
      game.set_doom_skill(skill)

      game.set_mode(vzd.Mode.PLAYER)
      game.set_available_buttons(AGENT_BUTTONS)
      game.set_available_game_variables(GAME_VARIABLES)

      game.set_screen_format(vzd.ScreenFormat.RGB24)
      game.set_screen_resolution(RESOLUTIONS[resolution])
      game.set_depth_buffer_enabled(True)
      game.set_labels_buffer_enabled(True)

      game.set_episode_timeout(episode_timeout)
      game.set_window_visible(window_visible)
      game.set_render_hud(window_visible)
      game.set_render_minimal_hud(False)
      game.init()
      return game
   except Exception:
      game.close()
      raise


def run_agent(
   wad_path="freedoom2.wad",
   map_name="map01",
   skill=2,
   episodes=1,
   resolution="160x120",
   window_visible=False,
   frame_skip=1,
   max_steps=0,
   episode_timeout=10500,
   watch=False,
):
   if frame_skip < 1:
      raise ValueError("frame_skip must be >= 1")

   if watch:
      window_visible = True
      resolution = "800x600"
      frame_skip = 1

   game = create_agent_game(
      wad_path=wad_path,
      map_name=map_name,
      skill=skill,
      resolution=resolution,
      window_visible=window_visible,
      episode_timeout=episode_timeout,
   )
   try:
      for ep in range(episodes):
         print(
            f"Agent episode {ep + 1}/{episodes} — Map: {map_name}, Skill: {skill}, "
            f"Res: {resolution}, Visible: {window_visible}, FrameSkip: {frame_skip}, Watch: {watch}"
         )
         game.new_episode()
         step = 0
         total_reward = 0.0
         map_reset = False

         while not game.is_episode_finished():
            if max_steps > 0 and step >= max_steps:
               break

            state = game.get_state()
            if state is None:
               break

            screen_buf = state.screen_buffer
            depth_buf = state.depth_buffer
            labels_buf = state.labels_buffer
            game_vars = np.asarray(state.game_variables, dtype=np.float64)

            if screen_buf is None or depth_buf is None or labels_buf is None:
               raise RuntimeError("Expected screen, depth, and labels buffers to be populated")

            if not map_reset:
               agent_logic.reset_occupancy_map(float(game_vars[2]), float(game_vars[3]))
               map_reset = True

            agent_logic.update_occupancy_map(
               np.ascontiguousarray(depth_buf),
               np.ascontiguousarray(labels_buf),
               state.labels,
               game_vars,
            )

            if step == 0:
               print(
                  f"  Initial obs — screen: {screen_buf.shape} {screen_buf.dtype}, "
                  f"depth: {depth_buf.shape} {depth_buf.dtype}, "
                  f"labels: {labels_buf.shape} {labels_buf.dtype}, "
                  f"game_vars: {game_vars.tolist()}"
               )

            action = agent_logic.decide_action(screen_buf, depth_buf, labels_buf, game_vars, step)
            if len(action) != len(AGENT_BUTTONS):
               raise ValueError(
                  f"Action length mismatch: got {len(action)}, expected {len(AGENT_BUTTONS)}"
               )

            total_reward += game.make_action(action, frame_skip)
            if watch:
               time.sleep(1.0 / 35.0)
            step += 1

         stats = agent_logic.get_occupancy_stats()
         print(
            f"Episode {ep + 1} finished after {step} steps. "
            f"Total reward: {total_reward:.2f} (engine total: {game.get_total_reward():.2f}) | "
            f"Map coverage — free: {stats['free_cells']}, occupied: {stats['occupied_cells']}, "
            f"unknown: {stats['unknown_cells']}"
         )
   except KeyboardInterrupt:
      print("\nStopped agent run.")
   finally:
      game.close()


def create_manual_game(wad_path="freedoom2.wad", map_name="map01", skill=2, resolution="800x600"):
   if not (1 <= skill <= 5):
      raise ValueError("skill must be between 1 and 5")
   if resolution not in RESOLUTIONS:
      raise ValueError(f"Unsupported resolution '{resolution}'. Choose from: {list(RESOLUTIONS)}")

   game = vzd.DoomGame()
   try:
      game.set_doom_game_path(resolve_wad_path(wad_path))
      game.set_doom_map(map_name)
      game.set_doom_skill(skill)

      # Real-time human play mode (ASYNC_PLAYER ignores keyboard/mouse input)
      game.set_mode(vzd.Mode.ASYNC_SPECTATOR)
      game.add_game_args("+use_mouse 1 +freelook 1")

      # Keyboard + mouse buttons
      game.set_available_buttons(
         AGENT_BUTTONS
         + [
            vzd.Button.TURN_LEFT_RIGHT_DELTA,  # Horizontal mouse turning
            vzd.Button.LOOK_UP_DOWN_DELTA,     # Vertical mouse look (ZDoom/Freedoom)
            vzd.Button.JUMP,
         ]
      )

      game.set_screen_format(vzd.ScreenFormat.RGB24)
      game.set_screen_resolution(RESOLUTIONS[resolution])
      game.set_episode_timeout(10500)  # ~5 minutes at 35 tics/sec
      game.set_window_visible(True)
      game.set_render_hud(True)
      game.set_render_minimal_hud(False)
      game.init()
      return game
   except Exception:
      game.close()
      raise


def run_manual(wad_path="freedoom2.wad", map_name="map01", skill=2, episodes=1, resolution="800x600"):
   game = create_manual_game(
      wad_path=wad_path, map_name=map_name, skill=skill, resolution=resolution
   )
   try:
      for ep in range(episodes):
         print(f"Manual episode {ep + 1}/{episodes} — Map: {map_name}, Skill: {skill}")
         game.new_episode()
         while not game.is_episode_finished():
            # Advances simulation while capturing your keyboard & mouse input
            game.advance_action()
            time.sleep(0.01)
         print("Episode finished. Total reward:", game.get_total_reward())
   except KeyboardInterrupt:
      print("\nStopped manual play.")
   finally:
      game.close()


def parse_args():
   parser = argparse.ArgumentParser(description="ViZDoom Freedoom2 AI Agent & Manual Runner")
   parser.add_argument("--manual", action="store_true", help="Run in manual human-play mode")
   parser.add_argument("--wad", default="freedoom2.wad", help="Path to IWAD file")
   parser.add_argument("--map", dest="map_name", default="map01", help="Map name (e.g., map01)")
   parser.add_argument("--skill", type=int, default=2, help="Doom skill level (1-5)")
   parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to run")
   parser.add_argument(
      "--res",
      default=None,
      choices=list(RESOLUTIONS.keys()),
      help="Screen resolution (default: 160x120 for agent, 800x600 for manual)",
   )
   parser.add_argument(
      "--visible",
      action="store_true",
      help="Show game window during agent mode (headless by default)",
   )
   parser.add_argument(
      "--watch",
      action="store_true",
      help="Real-time watch mode (800x600 visible, frame_skip=1, ~35 FPS)",
   )
   parser.add_argument(
      "--frame-skip",
      type=int,
      default=1,
      help="Number of tics per agent action (default: 1)",
   )
   parser.add_argument(
      "--max-steps",
      type=int,
      default=0,
      help="Optional max steps per episode (0 = run until episode finished)",
   )
   parser.add_argument(
      "--episode-timeout",
      type=int,
      default=10500,
      help="Episode timeout in tics (default: 10500)",
   )
   return parser.parse_args()


if __name__ == "__main__":
   args = parse_args()
   if args.manual:
      run_manual(
         wad_path=args.wad,
         map_name=args.map_name,
         skill=args.skill,
         episodes=args.episodes,
         resolution=args.res or "800x600",
      )
   else:
      run_agent(
         wad_path=args.wad,
         map_name=args.map_name,
         skill=args.skill,
         episodes=args.episodes,
         resolution="800x600" if args.watch else (args.res or "160x120"),
         window_visible=True if args.watch else args.visible,
         frame_skip=1 if args.watch else args.frame_skip,
         max_steps=args.max_steps,
         episode_timeout=args.episode_timeout,
         watch=args.watch,
      )
