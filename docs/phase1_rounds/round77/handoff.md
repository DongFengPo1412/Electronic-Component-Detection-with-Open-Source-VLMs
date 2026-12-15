# Phase 1 Round 77 — Official 6-Family Cross-Board Generalization (`DSLR_DEV_6FAM`, 583 GT)

Zero new training; 100% frozen R74/R75/R76 checkpoints evaluated on 5 unexposed boards (`s1, s2, s3, s4, s30`: 472 GT) + frozen `s20_front` (111 GT).

## 1. Pooled Multi-Board Table C Comparison

| Split | Arm | GT | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 (6cls) | Geom TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5-Fresh (472 GT) | **qwen3_s1_600** | 472 | **291** | 204 | 181 | 0.5879 | 0.6165 | **0.6019** | **0.3110** | 407/472 |
| 5-Fresh (472 GT) | **qwen3_s1_600_crop7v3_pure** | 472 | **306** | 152 | 166 | 0.6681 | 0.6483 | **0.6581** | **0.4018** | 405/472 |
| 5-Fresh (472 GT) | **qwen2_s1_600** | 472 | **153** | 307 | 319 | 0.3326 | 0.3242 | **0.3283** | **0.1952** | 214/472 |
| 5-Fresh (472 GT) | **qwen2_s1_600_2stage_pure** | 472 | **165** | 209 | 307 | 0.4412 | 0.3496 | **0.3901** | **0.2805** | 214/472 |
| 6-Fam All (583 GT) | **qwen3_s1_600** | 583 | **333** | 275 | 250 | 0.5477 | 0.5712 | **0.5592** | **0.3111** | 488/583 |
| 6-Fam All (583 GT) | **qwen3_s1_600_crop7v3_pure** | 583 | **366** | 204 | 217 | 0.6421 | 0.6278 | **0.6349** | **0.4305** | 486/583 |
| 6-Fam All (583 GT) | **qwen2_s1_600** | 583 | **161** | 389 | 422 | 0.2927 | 0.2762 | **0.2842** | **0.1748** | 240/583 |
| 6-Fam All (583 GT) | **qwen2_s1_600_2stage_pure** | 583 | **185** | 264 | 398 | 0.4120 | 0.3173 | **0.3585** | **0.2948** | 240/583 |
| DS 2-Board (163 GT) | **deepseek_sub384_s1** | 163 | **4** | 107 | 159 | 0.0360 | 0.0245 | **0.0292** | **0.0484** | 5/163 |
| DS 2-Board (163 GT) | **deepseek_sub384_2stage_pure** | 163 | **4** | 47 | 159 | 0.0784 | 0.0245 | **0.0374** | **0.0435** | 5/163 |

## 2. Across-Family Mean ± Std (All 6 Boards)
- `qwen3_s1_600`: Micro-F1 = `0.5874 ± 0.1234`, Macro-F1 = `0.4078 ± 0.1094`
- `qwen3_s1_600_crop7v3_pure`: Micro-F1 = `0.6930 ± 0.1243`, Macro-F1 = `0.5392 ± 0.1264`
- `qwen2_s1_600`: Micro-F1 = `0.3103 ± 0.1209`, Macro-F1 = `0.2338 ± 0.0932`
- `qwen2_s1_600_2stage_pure`: Micro-F1 = `0.3999 ± 0.1112`, Macro-F1 = `0.3504 ± 0.0656`
