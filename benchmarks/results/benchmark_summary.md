# THE DOOM LAB — Reproducible Phase 4 Benchmark Report

- **Generated:** `2026-12-26 22:50:47 +0500`
- **Python:** `3.13.14` | **NumPy:** `2.5.5` | **Cython:** `3.3.2` | **ViZDoom:** `1.3.3`
- **Logic Resolution:** `160x120` | **Grid:** `320x320` (`16.0 u/cell`)
- **Clock Note:** Doom game time = `tics / 35` s (`28.571 ms/tic`). CPU latency (`ms/step`) is decision compute time, **not** human reaction time.

## Summary Table

| Suite | Map | Mode | Skill | Seeds (`n`) | Exits | Deaths | Timeouts | Mean Exit Time (s / tics) | Worst Exit (tics) | Mean HP | Kills | Dmg | Explored | CPU Mean / p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Route Tuning (S2) | `map01` | `route` | 2 | `1000..1004` (`5`) | **5/5 (100%)** | 0 | 0 | 18.57 s (650.0) | 684 | 96.6 | 6.2 | 6.0 | 8202 | `0.189` / `0.365` |
| Route Val (S1) | `map01` | `route` | 1 | `3000..3009` (`10`) | **10/10 (100%)** | 0 | 0 | 19.49 s (682.0) | 788 | 97.9 | 6.6 | 4.1 | 8391 | `0.286` / `0.905` |
| Route Val (S2) | `map01` | `route` | 2 | `3000..3009` (`10`) | **10/10 (100%)** | 0 | 0 | 19.25 s (673.9) | 788 | 95.7 | 6.2 | 6.4 | 8362 | `0.247` / `0.800` |
| Route Val (S3) | `map01` | `route` | 3 | `3000..3009` (`10`) | **10/10 (100%)** | 0 | 0 | 19.75 s (691.4) | 760 | 93.1 | 9.6 | 10.0 | 8416 | `0.204` / `0.492` |
| Route Val (S4) | `map01` | `route` | 4 | `3000..3009` (`10`) | **10/10 (100%)** | 0 | 0 | 24.11 s (843.8) | 929 | 65.8 | 13.5 | 38.6 | 8586 | `0.351` / `1.198` |
| Route Val (S5) | `map01` | `route` | 5 | `3000..3009` (`10`) | **4/10 (40%)** | 6 | 0 | 20.99 s (734.5) | 776 | 8.6 | 10.4 | 95.4 | 7248 | `0.400` / `1.189` |
| Explore Unguided (S2) | `map01` | `explore` | 2 | `1000..1004` (`5`) | **0/5 (0%)** | 0 | 5 | N/A | N/A | 101.2 | 3.4 | 1.0 | 5204 | `0.206` / `0.407` |
| Explore + --exit (S2) | `map01` | `explore_exit` | 2 | `1000..1004` (`5`) | **0/5 (0%)** | 0 | 5 | N/A | N/A | 101.2 | 3.4 | 1.0 | 5527 | `0.214` / `0.403` |
| Unseen MAP02 Explore (S2) | `map02` | `explore` | 2 | `1000..1002` (`3`) | **0/3 (0%)** | 0 | 3 | N/A | N/A | 75.0 | 14.7 | 30.7 | 6695 | `0.245` / `0.441` |

## Raw-Occupied Visited Conflict Rate (Without Override)

- **Route Tuning (S2):** `25/2178` (`1.15%`)
- **Route Val (S1):** `50/4418` (`1.13%`)
- **Route Val (S2):** `51/4444` (`1.15%`)
- **Route Val (S3):** `49/4260` (`1.15%`)
- **Route Val (S4):** `15/4680` (`0.32%`)
- **Route Val (S5):** `21/3676` (`0.57%`)
- **Explore Unguided (S2):** `9/3181` (`0.28%`)
- **Explore + --exit (S2):** `20/4255` (`0.47%`)
- **Unseen MAP02 Explore (S2):** `5/2194` (`0.23%`)
