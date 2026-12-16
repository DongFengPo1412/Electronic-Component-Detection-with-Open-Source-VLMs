# Phase 1 Round 92 — `Qwen3` Real Stage-1 Hard-Mined `504px` Unoccluded `Crop7-v7` & Clean Dual-Scale Ensembles

## 1. 2×2 Scale × Hard-Mining Factorial & Clean Dual-Scale Ensembles (`DSLR_DEV_6FAM`, `583 GT`)

| Arm | TP/583 | FP | Micro-F1 | 5-Fresh F1 | Macro-F1 | AP50 | ECE | Pure-BG FP | `ind/dio/tra` TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `r84_v5_rot4 (504px synth ref)` | 429 | 128 | **0.7526** | 0.7790 | **0.5022** | 0.6804 | 0.1131 | 59 | 8/18, 8/20, 0/6 |
| `qwen3_r92_v7_1v (504px hard-mined)` | 403 | 75 | **0.7597** | 0.7615 | **0.5576** | 0.6350 | 0.0606 | 20 | 8/18, 8/20, 1/6 |
| `qwen3_r92_v7_rot4 (504px hard-mined)` | 401 | 73 | **0.7588** | 0.7576 | **0.5514** | 0.6406 | 0.0705 | 18 | 8/18, 7/20, 1/6 |
| `r88_v6_s101_rot4 (448px hard-mined ref)` | 435 | 72 | **0.7982** | 0.7900 | **0.5581** | 0.7101 | 0.0215 | 18 | 7/18, 6/20, 1/6 |
| `qwen3_r92_v6s101_v7_dualscale_8v` | 432 | 68 | **0.7978** | 0.7977 | **0.5728** | 0.7006 | 0.0591 | 17 | 7/18, 8/20, 1/6 |
| `qwen3_r92_v6_3seed_plus_v7_16v` | 436 | 76 | **0.7963** | 0.7955 | **0.5633** | 0.7035 | 0.0417 | 18 | 7/18, 7/20, 1/6 |

## 2. 10,000-Resample Paired Family Bootstrap (`N=6`)
- **`r92_v7_rot4_vs_r84_v5_rot4`**: `delta=+0.0061`, `win/tie/loss=3/0/3`, `LOO=[-0.0213, +0.0454]`, `95% CI=[-0.044597, 0.079048]` (`excludes_zero=False`).
- **`r92_v6_3seed_v7_16v_vs_r90_v6_3seed_old_v5_16v`**: `delta=+0.0054`, `win/tie/loss=4/1/1`, `LOO=[+0.0031, +0.0071]`, `95% CI=[-0.001237, 0.010214]` (`excludes_zero=False`).
- **`r92_v6_3seed_v7_16v_vs_r90_v6_3seed_12v`**: `delta=-0.0011`, `win/tie/loss=3/1/2`, `LOO=[-0.0059, +0.0032]`, `95% CI=[-0.013455, 0.00643]` (`excludes_zero=False`).
- **`r92_v6s101_v7_8v_vs_r88_v6_s101`**: `delta=-0.0004`, `win/tie/loss=3/1/2`, `LOO=[-0.0054, +0.0077]`, `95% CI=[-0.016726, 0.021261]` (`excludes_zero=False`).
- **`r92_v6_3seed_v7_16v_vs_r87_v4_3seed_v5_16v`**: `delta=+0.0383`, `win/tie/loss=5/0/1`, `LOO=[+0.0129, +0.0510]`, `95% CI=[-0.002881, 0.094438]` (`excludes_zero=False`).
