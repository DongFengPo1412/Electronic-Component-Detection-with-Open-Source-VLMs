# Phase 1 Round 73 — Pure-VLM 2-Stage Self-Reclassification & DeepSeek 4x4 Grid Handoff

## 1. Pure Single-Model End-to-End Detection on Unseen `s20_front` (111 GT)

| Model | Config | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 (6cls) | Weak TP (`ind/dio/tra`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen2-VL-2B` | R71 1-Stage Native SFT | 10 | 136 | 101 | 0.0685 | 0.0901 | 0.0778 | 0.0525 | 0/3, 0/9, 0/2 |
| `Qwen2-VL-2B-Instruct` | **qwen2_r73_2stage_pure** | **17** | 88 | 94 | 0.1619 | 0.1532 | **0.1574** | **0.2284** | **inductor:1/3, diode:1/9, transistor:2/2** |
| `Qwen3-VL-2B` | R72 1-Stage Table B 240 | 31 | 88 | 80 | 0.2605 | 0.2793 | 0.2696 | 0.1778 | 0/3, 0/9, 0/2 |
| `Qwen3-VL-2B-Instruct` | **qwen3_r73_2stage_pure** | **35** | 73 | 76 | 0.3241 | 0.3153 | **0.3196** | **0.3321** | **inductor:2/3, diode:2/9, transistor:1/2** |

## 2. Diagnostic 7-Way Zoomed-Crop Classification (`s20_front` 111 GT + 30 Hard-Neg = 141 crops)

| Model Arm | 7-Way Acc | 6-Cls Macro-F1 | BG Spec | Cap Rec | Res Rec | Ind Rec | Dio Rec | Tra Rec | IC Rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen2_crop7` | **60.28%** (85/141) | **0.5048** | 60.00% | 38.10% | 80.85% | 100.00% | 22.22% | 50.00% | 87.50% |
| `deepseek_crop7` | **58.87%** (83/141) | **0.4819** | 83.33% | 76.19% | 23.40% | 100.00% | 77.78% | 100.00% | 37.50% |
| `qwen3_crop7` | **53.19%** (75/141) | **0.3716** | 73.33% | 28.57% | 57.45% | 100.00% | 33.33% | 0.00% | 100.00% |

## 3. DeepSeek Warm-Started `4×4` Center-Grid Spatial Probe (`ds_l3_grid4x4`, 28 unseen queries)
- **Exact Cell Acc**: `70.83%` (`17/24`) | **Manhattan <=1 Acc**: `95.83%` (`23/24`)
- **3-Way H/V Flip Consistency**: `2/8` (hflip=`4/8`, vflip=`5/8`, const-collapse=`0/8`, blank=`4/4`)
- **Flip Coordinate Correlation**: `r_col(hflip)`=`0.6596`, `r_row(vflip)`=`0.7884`.
