# Phase 1 Round 74 — 320px Crop7-v2 (Qwen3 Visual Merger+DeepStack) & DeepSeek Zoom256 Handoff

## 1. Pure Single-Model End-to-End Detection on Unseen `s20_front` (111 GT)

| Model | Config | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 (6cls) | Weak TP (`ind/dio/tra`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen2-VL-2B` | R73 `2stage_pure` (224px) | 17 | 88 | 94 | 0.1619 | 0.1532 | 0.1574 | 0.2284 | 1/3, 1/9, 2/2 |
| `Qwen2-VL-2B-Instruct` | **qwen2_r74_2stage_pure** | **22** | 80 | 89 | 0.2157 | 0.1982 | **0.2066** | **0.2610** | **inductor:1/3, diode:1/9, transistor:2/2** |
| `Qwen3-VL-2B` | R73 `2stage_pure` (224px) | 35 | 73 | 76 | 0.3241 | 0.3153 | 0.3196 | 0.3321 | 2/3, 2/9, 1/2 |
| `Qwen3-VL-2B-Instruct` | **qwen3_r74_2stage_pure** | **41** | 69 | 70 | 0.3727 | 0.3694 | **0.3710** | **0.3077** | **inductor:2/3, diode:2/9, transistor:0/2** |

## 2. Diagnostic 7-Way Zoomed-Crop v2 (320px, Realistic Ratios, 141 Unseen Crops)

| Model Arm | 7-Way Acc | 6-Cls Macro-F1 | BG Spec | Cap Rec | Res Rec | Ind Rec | Dio Rec | Tra Rec | IC Rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen2_crop7_v2` | **75.18%** (106/141) | **0.5900** | 90.00% | 92.86% | 68.09% | 33.33% | 22.22% | 100.00% | 37.50% |
| `deepseek_crop7_v2` | **80.85%** (114/141) | **0.6994** | 90.00% | 76.19% | 85.11% | 66.67% | 66.67% | 50.00% | 75.00% |
| `qwen3_crop7_v2` | **69.50%** (98/141) | **0.6016** | 96.67% | 40.48% | 82.98% | 66.67% | 33.33% | 50.00% | 87.50% |

## 3. DeepSeek Warm-Started `256×256` Zoomed Single-Box Regression (`ds_zoom256_box`, 28 unseen)
- **Parse Rate**: `28/28` | **Empty `null` Control**: `3/4`
- **Localization (`24` unseen jitter/flip)**: `IoU>=0.50`=`8/24`, `IoU>=0.25`=`21/24`, mean IoU=`0.4379`, mean center err=`84.96`.
- **Flip Correlation**: `r_cx(hflip)`=`0.963`, `r_cy(vflip)`=`0.6551`.
