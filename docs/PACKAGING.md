# Packaging & Distribution Evaluation (`docs/PACKAGING.md`)

This document evaluates practical options for packaging and distributing **THE DOOM LAB** as a reusable library and CLI tool.

## Current Architecture Summary
- **Python Orchestration Package:** `doom_lab/` (pure Python, optional `vizdoom` and `pygame-ce` extras, console script `doom-lab = "doom_lab.cli:main"`).
- **Compiled Computational Core:** `agent_logic.pyx` (single Cython module compiling to one native shared library: `agent_logic.cp*.pyd` / `.so`, exporting `nogil` raycasting, active-bounds occupancy mapping, BFS frontier clustering, binary-heap A*, sill detection, combat override, and `--route` control).
- **External Dependency Footprint:** Only `numpy` is required to import `agent_logic` and run deterministic unit tests; `vizdoom` and `pygame-ce` are cleanly isolated as optional extras.

---

## Option A — Modern PEP 517/518 Python + Cython Package & Wheels *(Recommended)*

### How It Works
- `pyproject.toml` declares `setuptools`, `Cython`, and `numpy` build requirements using PEP 517 build isolation.
- `setup.py` applies platform/compiler flags cleanly (`-O2` on MinGW-w64 without redundant `-DMS_WIN64`, `/O2` on MSVC, `-O3` on POSIX GCC/Clang).
- Platform-specific binary wheels (`cp311`–`cp313` for Windows x64, Linux `manylinux`, macOS `arm64`/`x86_64`) are built with **`cibuildwheel`** via GitHub Actions and published to GitHub Releases or PyPI (alongside a source distribution `.tar.gz`).

### Pros
- **Zero rewrite risk:** Reuses the verified, `0.14–0.21 ms/step` Cython core directly.
- **Native Python UX:** Users install via `pip install the-doom-lab[vizdoom,watch]` without needing a local C compiler when wheels are published.
- **Minimal CI complexity:** Standard `cibuildwheel` matrix handles Windows MSVC, Linux GCC, and macOS Clang automatically.
- **Clean NumPy ABI handling:** Targets `NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION` and works cleanly with NumPy 1.26 / 2.x.

### Cons
- Non-Python consumers (e.g., standalone C++ engines or Unity/Unreal) cannot link directly to the `.pyd`/`.so` without going through CPython.

---

## Option B — Standalone C++ Core Library + CMake + Bindings

### What Extraction Would Involve
- Extract the pure `nogil` numerical kernels (`_project_depth_c`, `bresenham_ray`, `_rebuild_nav_grid_c`, `_astar_search_c`, BFS clustering) into header/source files (`include/doom_grid.hpp`, `src/doom_grid.cpp`).
- Build via **CMake** exporting `doom_grid::doom_grid` targets (`CMakeLists.txt` + `Config.cmake`).
- Expose to Python via **`nanobind`** or **`pybind11`** (via `scikit-build-core`).
- Distribute native C++ dependencies via **`vcpkg`** or **`Conan`**.

### Pros
- Reusable directly from C++, Rust (FFI), or game engines without embedding Python.
- Easier multi-instance parallelism (zero module-level global state if encapsulated into a C++ `OccupancyMapper` / `AStarPlanner` class).
- Enables sanitizers (`ASan`, `UBSan`, `TSan`) and Catch2/GoogleTest native unit testing.

### Cons
- **High migration cost:** Rewriting and re-validating ~3,150 lines of Cython (combat/route/exploration state machines + Python dict/label interop) carries regression risk without addressing any actual bottleneck — the current Cython core already consumes only **`0.50%–0.55%`** of Doom's `28.571 ms` tic budget.
- **Heavier contributor setup:** Requires CMake + C++20 toolchain + `vcpkg`/`Conan` in addition to Python.

---

## Recommendation

**Adopt Option A (PEP 517 Python + Cython package + `cibuildwheel`)** as the primary distribution architecture.

1. It delivers immediate developer usability (`pyproject.toml`, `doom-lab` console script, optional `[vizdoom]`/`[watch]`/`[dev]` extras, MIT license, cross-platform GitHub Actions CI).
2. The existing `nogil` Cython core is already `3.3–4.0×` faster after Phase 3 (`0.14–0.16 ms/step`), so rewriting it in C++ would not materially improve end-to-end ViZDoom speed (which is dominated by Doom's own software renderer and 35 Hz clock).
3. If future work ever requires multi-agent vectorized environments or embedding inside a non-Python C++ engine, encapsulating the mapping/A* kernels behind a C++ `OccupancyGrid` class via `nanobind` + `scikit-build-core` is the clean follow-up path.

## Unsupported Configurations (Documented Honestly)
- **Headless CI runners without `freedoom2.wad`:** ViZDoom integration tests skip gracefully in `.github/workflows/ci.yml`; deterministic unit tests run unconditionally.
- **PyPy / 32-bit Windows:** Untested and unsupported; package targets 64-bit CPython `3.11–3.13`.
- **External PyPI publication:** Not performed without explicit maintainer authorization.
