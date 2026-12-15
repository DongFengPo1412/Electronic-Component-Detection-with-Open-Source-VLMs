# Phase 1 Round 85 — Symmetric Qwen2 Rot4-TTA, Pure-Qwen3 Dual-Scale (`v4+v5`) Fusion & Upgraded 60-Query NL

## 1. Symmetric 6-Family Benchmark (`DSLR_DEV_6FAM`, 583 GT)

| Arm | TP/583 | FP | Micro-F1 | Macro-F1 | Micro-AP50 | Macro-mAP50-95 | ECE | Weak TP (`ind/dio/tra`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| R81 Qwen2 `crop7_v4` (1-view) | 196 | 173 | 0.4118 | 0.3176 | 0.2677 | 0.0717 | 0.3654 | ind:1/18, dio:3/20, tra:2/6 |
| **R85 Qwen2 `rot4_tta` (4-view)** | **197** | 177 | **0.4117** | **0.2940** | **0.2760** | **0.0691** | 0.3233 | **ind:1/18, dio:3/20, tra:1/6** |
| **R85 Qwen3 `v4+v5` Dual-Scale (8-view)** | **441** | 120 | **0.7710** | **0.5093** | **0.7080** | **0.2529** | 0.0982 | **ind:7/18, dio:6/20, tra:0/6** |

## 2. Upgraded 60-Query Natural Language Instruction Benchmark (251 In-Scope GT)

| Arm | TP/251 | FP | Micro-F1 | Unauth Leaks | Absent Empty |
|---|---:|---:|---:|---:|---:|
| R78 Qwen3 `cpu_filter` | 156 | 64 | 0.6624 | 14 | 10/12 |
| **qwen3_r84_v4_rot4_nl_cpu** | **183** | 39 | **0.7738** | 5 | 12/12 |
| **qwen3_r85_v4v5_dualscale_nl_cpu** | **183** | 39 | **0.7738** | 5 | 12/12 |
| **qwen2_r85_rot4_nl_cpu** | **59** | 62 | **0.3172** | 3 | 12/12 |
