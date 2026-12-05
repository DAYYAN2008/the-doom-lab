# ViZDoom Hybrid AI Experiments

An experimental AI course project exploring fast, efficient Doom gameplay using **ViZDoom**, **Cython**, **search algorithms**, and **reinforcement learning (RL)**.

## Current Status
- **Environment & Build:** Python (`vizdoom_env`), `vizdoom`, `cython`, `numpy`, and 64-bit MinGW-w64 (`x86_64-w64-mingw32`) configured to compile Cython extensions on Windows.
- **Current Mode:** Offline ViZDoom testing with bundled `freedoom2.wad`, configurable maps and difficulty (`doom_skill` `1`–`5`), HUD display, and manual/scripted control hooks.
- **Next Steps:** Build and compare hybrid search + RL agents for speed, navigation, and combat efficiency.

## Setup & Usage (Windows PowerShell)
1. Create/activate a Python virtual environment (`vizdoom_env`) and install `vizdoom`, `cython`, and `numpy`.
2. Compile the Cython module with 64-bit MinGW-w64:
   ```powershell
   .\vizdoom_env\Scripts\python.exe setup.py build_ext --inplace --compiler=mingw32