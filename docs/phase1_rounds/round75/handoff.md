# Phase 1 Round 75 — DeepSeek sub384 + Qwen3 600-Tile S1 Handoff

## End-to-End Detection on Unseen `s20_front` (111 GT)

| Model | Arm | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 | Geom TP | Weak TP (`ind/dio/tra`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-VL-2B` | R74 `2stage_pure` (240t S1) | 41 | 69 | 70 | 0.3727 | 0.3694 | 0.3710 | 0.3077 | — | ind:2/3, dio:2/9, tra:0/2 |
| `Qwen2-VL-2B` | R74 `2stage_pure` (240t S1) | 22 | 80 | 89 | 0.2157 | 0.1982 | 0.2066 | 0.2610 | — | ind:1/3, dio:1/9, tra:1/2 |
| `DeepSeek-VL-1.3B-Chat` | **deepseek_r75_sub384_s1** | **2** | 75 | 109 | 0.0260 | 0.0180 | **0.0213** | **0.0297** | 3/111 | ind:0/3, dio:1/9, tra:0/2 |
| `DeepSeek-VL-1.3B-Chat` | **deepseek_r75_sub384_2stage_pure** | **3** | 37 | 108 | 0.0750 | 0.0270 | **0.0397** | **0.0422** | 3/111 | ind:0/3, dio:2/9, tra:0/2 |
| `Qwen3-VL-2B-Instruct` | **qwen3_r75_s1_600** | **42** | 71 | 69 | 0.3717 | 0.3784 | **0.3750** | **0.2547** | 81/111 | ind:0/3, dio:1/9, tra:0/2 |
| `Qwen3-VL-2B-Instruct` | **qwen3_r75_s1_600_2stage_pure** | **41** | 71 | 70 | 0.3661 | 0.3694 | **0.3677** | **0.2903** | 80/111 | ind:1/3, dio:3/9, tra:0/2 |
