# Phase 1 Round 88 — DeepSeek Frozen-Vision Probe, Qwen3 Stage-1 Hard-Mined `Crop7-v6` & Qwen2 Oracle Decomposition

## 1. Track A: DeepSeek-VL-1.3B Frozen-Vision Multi-Layer Spatial Probe (`Codex §5.3.2`, Diagnostic Probe Only)

| Probe Layer & Head | Control | Mean IoU | IoU>=0.25 | IoU>=0.50 | `r(cx_hflip)` | `r(cy_vflip)` | R² (`cx/cy`) |
|---|---|---:|---:|---:|---:|---:|---|
| `early_vit_b5__ridge` | none | 0.0000 | 0/24 | 0/24 | 0.5346 | 0.6652 | -5.8172/-7.093 |
| `early_vit_b5__mlp` | none | 0.1668 | 5/24 | 0/24 | 0.9642 | 0.3636 | 0.3745/0.2148 |
| `mid_vit_b11__ridge` | none | 0.0000 | 0/24 | 0/24 | 0.6724 | 0.3785 | -5.5856/-7.1072 |
| `mid_vit_b11__mlp` | none | 0.1826 | 7/24 | 0/24 | 0.92 | 0.5155 | 0.458/0.2862 |
| `final_vision_model__ridge` | none | 0.0000 | 0/24 | 0/24 | 0.698 | 0.5898 | -5.6085/-6.9677 |
| `final_vision_model__mlp` | none | 0.1703 | 4/24 | 0/24 | 0.8344 | 0.2056 | 0.4092/0.2613 |
| `final_vision_model__ridge__shuffled_patch` | shuffled_patch | 0.0000 | 0/24 | 0/24 | -0.1225 | -0.0812 | -6.319/-7.2883 |
| `final_vision_model__ridge__shuffled_image` | shuffled_image | 0.0000 | 0/24 | 0/24 | 0.698 | 0.5898 | -5.8265/-7.0024 |
| `final_vision_model__ridge__random_label` | random_label | 0.0000 | 0/24 | 0/24 | -0.0971 | -0.9092 | -6.1387/-7.4022 |
| `post_aligner__ridge` | none | 0.0000 | 0/24 | 0/24 | 0.6848 | 0.6744 | -5.4159/-6.8728 |
| `post_aligner__mlp` | none | 0.1612 | 7/24 | 0/24 | 0.531 | 0.7323 | 0.3108/0.2423 |
| `post_aligner__ridge__shuffled_patch` | shuffled_patch | 0.0000 | 0/24 | 0/24 | 0.1637 | -0.3082 | -6.2847/-7.15 |
| `post_aligner__ridge__shuffled_image` | shuffled_image | 0.0000 | 0/24 | 0/24 | 0.6848 | 0.6744 | -5.6878/-6.9501 |
| `post_aligner__ridge__random_label` | random_label | 0.0000 | 0/24 | 0/24 | 0.3379 | -0.7695 | -6.0462/-7.1109 |

## 2. Track B: Warm-Started Real Stage-1 Hard-Mined `Crop7-v6` (`607` Frozen Proposals, `583` GT)

| Arm | TP/583 | FP | Micro-F1 | Macro-F1 | AP50 | ECE | Pure-BG FP | `ind/dio/tra` TP |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `qwen3_r88_v6_1v` | 428 | 78 | **0.7860** | **0.5335** | 0.6914 | 0.0498 | 22 | 6/18, 9/20, 0/6 |
| `qwen3_r88_v6_rot4` | 435 | 72 | **0.7982** | **0.5581** | 0.7101 | 0.0215 | 18 | 7/18, 6/20, 1/6 |
| `qwen3_r88_v4_v6_blend` | 437 | 109 | **0.7741** | **0.5405** | 0.7095 | 0.0660 | 44 | 5/18, 6/20, 1/6 |
| `qwen3_r88_v4_v5_v6_triblend` | 445 | 108 | **0.7835** | **0.5252** | 0.7253 | 0.0488 | 51 | 7/18, 7/20, 0/6 |

## 3. Track C: Symmetric Qwen2-VL-2B vs Qwen3-VL-2B Oracle Ceiling (`583 GT`)
- **Qwen2 (`550` Stage-1 proposals)**: Stage-1 GeomTP = **`240/583` (`41.17%`)**, Stage-1 Miss = `343`, **Oracle Stage-2 Ceiling = `0.5832`**.
- **Qwen2 R85 `Rot4-TTA` Error Split (`TP=197, FP=177, FN=386`)**: FN = `{'no_stage1_proposal': 343, 'located_but_wrong_class': 42, 'located_but_rejected_bg': 1}`; FP = `{'low_iou_01_to_05': 103, 'pure_background_lt01': 31, 'wrong_class_iou50': 42, 'duplicate_of_matched_gt': 1}`.
