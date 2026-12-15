# Phase 1 Round 90 — Qwen3 `Crop7-v6` 3-Seed Reproducibility, 12/16-View Ensembles & Saturation Audit

## 1. Per-Seed & Ensemble Performance (`DSLR_DEV_6FAM`, `583 GT` / `607` Frozen Proposals)

| Arm | TP/583 | FP | Micro-F1 | 5-Fresh F1 | Macro-F1 | Micro-AP50 | ECE | Pure-BG FP | `ind/dio/tra` TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qwen3_r88_v6_s101_rot4 (ref)` | 435 | 72 | **0.7982** | 0.7900 | **0.5581** | 0.7101 | 0.0215 | 18 | 7/18, 6/20, 1/6 |
| `qwen3_r90_v6_s202_1v` | 418 | 106 | **0.7552** | 0.7525 | **0.5359** | 0.6720 | 0.0995 | 29 | 6/18, 9/20, 1/6 |
| `qwen3_r90_v6_s202_rot4` | 433 | 91 | **0.7823** | 0.7852 | **0.5479** | 0.7071 | 0.0487 | 24 | 8/18, 7/20, 1/6 |
| `qwen3_r90_v6_s303_1v` | 410 | 97 | **0.7523** | 0.7494 | **0.5090** | 0.6718 | 0.0893 | 23 | 5/18, 7/20, 0/6 |
| `qwen3_r90_v6_s303_rot4` | 419 | 90 | **0.7674** | 0.7664 | **0.5259** | 0.6822 | 0.0436 | 20 | 5/18, 5/20, 1/6 |
| `qwen3_r90_v6_3seed_rot4_ens` | 437 | 76 | **0.7974** | 0.7923 | **0.5607** | 0.7089 | 0.0228 | 19 | 6/18, 7/20, 1/6 |
| `qwen3_r90_v6_3seed_plus_v5_ens` | 437 | 85 | **0.7910** | 0.7924 | **0.5584** | 0.7097 | 0.0351 | 25 | 7/18, 7/20, 1/6 |

## 2. 3-Seed Reproducibility & Seed-Matched `v6 - v4` Deltas
- **3-Seed `Crop7-v6 Rot4` (`s101/s202/s303`)**: `Micro-F1 = 0.7826 +/- 0.0154`, `5-fresh = 0.7806 +/- 0.0125`, `Macro-F1 = 0.5440 +/- 0.0164`, `Micro-AP50 = 0.6998 +/- 0.0153`, `ECE = 0.0379 +/- 0.0145`.
- **Matched Paired Gain (`v6 - v4` across 3 seeds)**: `Delta Micro-F1 = +0.0335 +/- 0.0053` (`values=[0.035763, 0.037333, 0.027434]`), `H1 checks`: `beat>0.015=True`, `pure_bg_cut>=40%=True`, `ece<0.08=True`.

## 3. 10,000-Resample Paired Family Bootstrap (`N=6` Families)
- **`r90_v6_3seed_ens_vs_r87_v4_3seed_ens`**: `delta=+0.0435`, `win/tie/loss=5/0/1`, `LOO=[+0.0127, +0.0579]`, `95% CI=[0.000256, 0.110884]` (`excludes_zero=True`).
- **`r90_v6_3seed_plus_v5_vs_r87_v4_3seed_plus_v5`**: `delta=+0.0329`, `win/tie/loss=5/0/1`, `LOO=[+0.0098, +0.0457]`, `95% CI=[0.000755, 0.083859]` (`excludes_zero=True`).
- **`r90_v6_3seed_ens_vs_r83_nf4_1v`**: `delta=+0.0481`, `win/tie/loss=5/0/1`, `LOO=[+0.0329, +0.0565]`, `95% CI=[0.006921, 0.077217]` (`excludes_zero=True`).
- **`r90_v6_3seed_ens_vs_r88_s101_v6_rot4`**: `delta=-0.0007`, `win/tie/loss=2/2/2`, `LOO=[-0.0028, +0.0023]`, `95% CI=[-0.007943, 0.006619]` (`excludes_zero=False`).
