# Phase 1 Round 86 — Unified Final-Candidate Stress Verification (`NF4-LLM+BF16-Vis S1-b4 + Crop7-v4 Rot4-TTA`)

## 1. Track A: Mobile Degradation Robustness (`90` unseen tiles, `176 GT/cond`)

| Arm | Clean | Blur (s=1.5) | JPEG-q25 | LowLight+Glare | Perspective |
|---|---:|---:|---:|---:|---:|
| R79 `qwen3_s1_600 + crop7_v3` | 0.5559 | 0.5495 (0.99x) | 0.5886 (1.06x) | 0.5157 (0.93x) | 0.6424 (1.16x) |
| **R86 `NF4-b4 + Crop7-v4 Rot4`** | **0.7446** | **0.7091 (0.95x)** | **0.6754 (0.91x)** | **0.6877 (0.92x)** | **0.7439 (1.00x)** |

## 2. Track B: Zero-Shot Cross-Domain `FPIC12` (`189` GT, 0 FPIC train)

| Arm | TP/189 | FP | Micro-F1 | Macro-F1 | Micro-AP50 | Weak (`ind/dio/tra`) |
|---|---:|---:|---:|---:|---:|---|
| R82 BF16 S1 + `v4 1v` | 49 | 65 | 0.3234 | 0.2769 | 0.1842 | ind:0/3, dio:0/6, tra:1/8 |
| **R86 `NF4-b4 + Crop7-v4 Rot4`** | **27** | 55 | **0.1993** | **0.2494** | **0.1103** | **ind:1/3, dio:0/6, tra:0/8** |

## 3. Track C: Direct 2-Stage VLM NL Re-Inference (`60` Queries, `251` GT)

| Arm | TP/251 | FP | Micro-F1 | Unauth Leaks | Absent Empty |
|---|---:|---:|---:|---:|---:|
| R78 Direct S1 `nl_inst` | 83 | 72 | 0.4089 | 10 | 12/12 |
| **R86 Direct S1 + Stage-2 (`pure`)** | **106** | 42 | **0.5313** | 10 | 12/12 |
| **R86 Direct S1 + Stage-2 (`scoped`)** | **106** | 38 | **0.5367** | 6 | 12/12 |
