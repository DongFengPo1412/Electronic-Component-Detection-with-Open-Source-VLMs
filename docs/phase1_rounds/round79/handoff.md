# Phase 1 Round 79 — Simulated Mobile Robustness (90 Images) & 6-Family Error Ceiling (583 GT)

## 1. Mobile-Capture Degradation Robustness (18 Unseen 6-Family Tiles × 5 Conditions)

| Arm | Clean F1 | Blur σ=1.5 (Ret) | JPEG q=25 (Ret) | LowLight+Glare (Ret) | Perspective (Ret) |
|---|---:|---:|---:|---:|---:|
| **qwen3_s1_600** | **0.4424** | 0.4890 (1.11) | 0.4832 (1.09) | 0.4877 (1.10) | 0.5190 (1.17) |
| **qwen3_s1_600_crop7v3_pure** | **0.5559** | 0.5495 (0.99) | 0.5886 (1.06) | 0.5157 (0.93) | 0.6424 (1.16) |
| **qwen2_s1_600** | **0.2541** | 0.1184 (0.47) | 0.2117 (0.83) | 0.2222 (0.87) | 0.2848 (1.12) |
| **qwen2_s1_600_2stage_pure** | **0.3668** | 0.1533 (0.42) | 0.2576 (0.70) | 0.3012 (0.82) | 0.3630 (0.99) |

## 2. 6-Family (583 GT) Formal Error Ceiling & IoU Spectrum

| Arm | IoU≥0.25 F1 | IoU≥0.50 F1 | IoU≥0.75 F1 | Oracle-Cls Ceiling | Oracle-BG Ceiling |
|---|---:|---:|---:|---:|---:|
| **qwen3_s1_600** | 0.5777 | **0.5592** | 0.3073 | **0.8195** | 0.6218 |
| **qwen3_s1_600_crop7v3_pure** | 0.6522 | **0.6349** | 0.3417 | **0.8430** | 0.6848 |
| **qwen2_s1_600** | 0.4201 | **0.2842** | 0.0494 | **0.4237** | 0.3913 |
| **qwen2_s1_600_2stage_pure** | 0.5213 | **0.3585** | 0.0620 | **0.4651** | 0.4496 |
