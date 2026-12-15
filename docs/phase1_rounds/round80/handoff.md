# Phase 1 Round 80 — 3-Seed Reproducibility & Jittered Crop7-v4 Weak-Class Breakthrough (6 Families, 583 GT)

## 1. Full 6-Family Benchmark (`DSLR_DEV_6FAM`, 583 GT)

| Arm | TP/583 | FP | Precision | Recall | Micro-F1 | Macro-F1 (6cls) | Weak TP (`ind/dio/tra`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **R77 `crop7_v3` baseline** | 366 | 204 | 0.6421 | 0.6278 | **0.6349** | **0.4305** | ind:5/18, dio:6/20, tra:0/6 |
| **qwen3_r80_crop7v4_s101** | **432** | 145 | 0.7487 | 0.7410 | **0.7448** | **0.4880** | **ind:6/18, dio:5/20, tra:0/6** |
| **qwen3_r80_crop7v4_s202** | **417** | 154 | 0.7303 | 0.7153 | **0.7227** | **0.4767** | **ind:7/18, dio:8/20, tra:0/6** |
| **qwen3_r80_crop7v4_s303** | **406** | 169 | 0.7061 | 0.6964 | **0.7012** | **0.4757** | **ind:7/18, dio:7/20, tra:0/6** |
| **qwen3_r80_crop7v4_3seed_vote** | **415** | 160 | 0.7217 | 0.7118 | **0.7168** | **0.4684** | **ind:6/18, dio:6/20, tra:0/6** |

## 2. 3-Seed Reproducibility Summary (Mean ± Std across seeds 101, 202, 303 on 6-Family 583 GT)
- Micro-F1: `0.7229 ± 0.0178`
- Macro-F1 (6cls): `0.4801 ± 0.0056`
