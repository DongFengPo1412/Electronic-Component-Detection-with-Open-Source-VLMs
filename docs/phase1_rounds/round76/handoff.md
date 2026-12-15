# Phase 1 Round 76 — Qwen3 448px Crop7-v3 & Qwen2 600-Tile S1 Handoff

## 1. End-to-End Detection on Unseen `s20_front` (111 GT)

| Model | Arm | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 | Geom TP | Weak TP (`ind/dio/tra`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-VL-2B` | R75 `qwen3_r75_s1_600` | 42 | 71 | 69 | 0.3717 | 0.3784 | 0.3750 | 0.2547 | 81/111 | ind:0/3, dio:1/9, tra:0/2 |
| `Qwen2-VL-2B` | R74 `2stage_pure` (240t S1) | 22 | 80 | 89 | 0.2157 | 0.1982 | 0.2066 | 0.2610 | — | ind:1/3, dio:1/9, tra:1/2 |
| `Qwen3-VL-2B-Instruct` | **qwen3_r76_s1_600_crop7v3_pure** | **60** | 52 | 51 | 0.5357 | 0.5405 | **0.5381** | **0.4406** | 81/111 | ind:1/3, dio:5/9, tra:0/2 |
| `Qwen2-VL-2B-Instruct` | **qwen2_r76_s1_600** | **8** | 82 | 103 | 0.0889 | 0.0721 | **0.0796** | **0.0556** | 26/111 | ind:0/3, dio:0/9, tra:0/2 |
| `Qwen2-VL-2B-Instruct` | **qwen2_r76_s1_600_2stage_pure** | **20** | 55 | 91 | 0.2667 | 0.1802 | **0.2151** | **0.3027** | 26/111 | ind:2/3, dio:2/9, tra:1/2 |

## 2. Qwen3 141-Crop Diagnostic (`s20_oracle_crop7_diag_448` vs R74 `crop7_v2`)
- R74 `qwen3_crop7_v2` (320px, ctx=2.5, 4-bit vis): 7-way=`0.6950 (98/141)` | Macro6=`0.6016` | BG_spec=`0.9667`
- R76 `qwen3_crop7_v3` (448px, ctx=1.8, BF16 vis): 7-way=`0.8582 (121/141)` | Macro6=`0.5542` | BG_spec=`0.9667`
