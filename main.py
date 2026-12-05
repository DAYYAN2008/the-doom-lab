import os
import time
import vizdoom as vzd

def resolve_wad_path(wad_path="freedoom2.wad"):
   if os.path.isabs(wad_path) and os.path.exists(wad_path):
      return wad_path
   if os.path.exists(wad_path):
      return os.path.abspath(wad_path)
   bundled = os.path.join(os.path.dirname(vzd.__file__), wad_path)
   if os.path.exists(bundled):
      return bundled
   raise FileNotFoundError(f"Could not find WAD file: {wad_path}")

def create_manual_game(wad_path="freedoom2.wad", map_name="map01", skill=2):
   if not (1 <= skill <= 5):
      raise ValueError("skill must be between 1 and 5")

   game = vzd.DoomGame()
   try:
      game.set_doom_game_path(resolve_wad_path(wad_path))
      game.set_doom_map(map_name)
      game.set_doom_skill(skill)

      # Real-time human play mode (ASYNC_PLAYER ignores keyboard/mouse input)
      game.set_mode(vzd.Mode.ASYNC_SPECTATOR)
      game.add_game_args("+use_mouse 1 +freelook 1")

      # Keyboard + mouse buttons
      game.set_available_buttons([
         vzd.Button.MOVE_FORWARD,
         vzd.Button.MOVE_BACKWARD,
         vzd.Button.TURN_LEFT,
         vzd.Button.TURN_RIGHT,
         vzd.Button.MOVE_LEFT,           # Strafe left
         vzd.Button.MOVE_RIGHT,          # Strafe right
         vzd.Button.ATTACK,
         vzd.Button.USE,                 # Open doors / press switches
         vzd.Button.SPEED,               # Run / sprint
         vzd.Button.TURN_LEFT_RIGHT_DELTA,  # Horizontal mouse turning
         vzd.Button.LOOK_UP_DOWN_DELTA,
         vzd.Button.JUMP,     # Vertical mouse look (ZDoom/Freedoom)
      ])

      game.set_screen_format(vzd.ScreenFormat.RGB24)
      game.set_screen_resolution(vzd.ScreenResolution.RES_800X600)
      game.set_episode_timeout(10500)  # ~5 minutes at 35 tics/sec
      game.set_window_visible(True)
      game.set_render_hud(True)
      game.set_render_minimal_hud(False)
      game.init()
      return game
   except Exception:
      game.close()
      raise

def run_manual(wad_path="freedoom2.wad", map_name="map01", skill=2, episodes=1):
   game = create_manual_game(wad_path=wad_path, map_name=map_name, skill=skill)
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

if __name__ == "__main__":
   run_manual(wad_path="freedoom2.wad", map_name="map01", skill=2, episodes=1)
