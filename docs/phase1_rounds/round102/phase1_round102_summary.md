# Phase 1 Round 102 — `Qwen2-VL-2B` Warm-Start Direct `NL60` Re-Inference (60 Queries / 251 GT)

| Arm | Mode | Micro-F1 | TP/FP/FN | 6-Cls | Single | Excl | ZH-Multi | Region | Absent | Leaks | Switch |
|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| `R78 qwen2_r76_s1_600_nl (ref)` | true_vlm_reinfer | **0.1479** | 40/250/211 | 0.2367 | 0.1795 | 0.0000 | 0.2456 | 0.1091 | 1/12 | 143 | 0.79 |
| `R78 deepseek_r75_sub384_nl (ref)` | true_vlm_reinfer | **0.0055** | 1/114/250 | 0.0130 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0/12 | 35 | 1.00 |
| `qwen2_r102_nl_s1_v2` | true_vlm_reinfer | **0.0634** | 11/85/240 | 0.0800 | 0.0000 | 0.1071 | 0.0556 | 0.0000 | 12/12 | 7 | 1.00 |
| `qwen2_r102_nl_2stage_v7_pure` | true_vlm_reinfer+S2 | **0.0806** | 11/11/240 | 0.1157 | 0.0000 | 0.1538 | 0.0606 | 0.0000 | 12/12 | 1 | 0.90 |
| `qwen2_r102_nl_2stage_v7_scoped` | true_vlm_reinfer+S2 | **0.0809** | 11/10/240 | 0.1157 | 0.0000 | 0.1579 | 0.0606 | 0.0000 | 12/12 | 0 | 0.90 |
| `qwen2_r102_nl_2stage_v6v7_pure` | true_vlm_reinfer+S2 | **0.0806** | 11/11/240 | 0.1157 | 0.0000 | 0.1538 | 0.0606 | 0.0000 | 12/12 | 1 | 0.90 |
| `qwen2_r102_nl_2stage_v6v7_scoped` | true_vlm_reinfer+S2 | **0.0809** | 11/10/240 | 0.1157 | 0.0000 | 0.1579 | 0.0606 | 0.0000 | 12/12 | 0 | 0.90 |
