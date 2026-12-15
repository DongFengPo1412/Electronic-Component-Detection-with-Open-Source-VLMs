# Phase 1 Round 72 — DeepSeek L3 + First Fair 3-Model Table B (240-Tile SFT) Handoff

## 1. Protocol & Integrity
- **Pre-GT Lock**: `gt_read_during_inference=False`, `predictions.jsonl` SHA-256=`5918cd902cb2f2ce...`.
- **Dual Scorer Parity**: `all_dual_scorers_exact=True` (`repo_r41 == cleanroom_v1`, 0 discrepancies).
- **Equal-Budget Table B Contract**: Shared 240 pure-train tiles (7 families, 1,033 boxes), 2 epochs (60 optimizer steps), LoRA `r=16, alpha=32`, 576 visual tokens, unseen `s20_front` (111 GT, 35 tiles).

## 2. Official Table B Equal-Budget 3-Model Comparison (`s20_front`, 111 GT)

| Model | Checkpoint | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 (6cls) | IoU>=0.75 TP | Geom 1-to-1 TP | Weak TP (`ind/dio/tra`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen2-VL-2B` | R69 Base `T_768` | 5 | 68 | 106 | 0.0685 | 0.0450 | 0.0543 | - | - | - | 0/3, 0/9, 0/2 |
| `DeepSeek-VL-1.3B` | R70 Base `dense10` | 0 | 20 | 83 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | - |
| `Qwen3-VL-2B` | R70 Base `Compact1024` | 26 | 195 | 85 | 0.1176 | 0.2342 | 0.1566 | 0.1583 | - | 42 | - |
| `Qwen2-VL-2B-Instruct` | **qwen2_r71_native_sft** | **10** | 136 | 101 | 0.0685 | 0.0901 | **0.0778** | **0.0525** | 2 | **27** | inductor:0/3, diode:0/9, transistor:0/2 |
| `DeepSeek-VL-1.3B-Chat` | **deepseek_tableB_240** | **0** | 34 | 111 | 0.0000 | 0.0000 | **0.0000** | **0.0000** | 0 | **0** | inductor:0/3, diode:0/9, transistor:0/2 |
| `Qwen3-VL-2B-Instruct` | **qwen3_tableB_240** | **31** | 88 | 80 | 0.2605 | 0.2793 | **0.2696** | **0.1778** | 8 | **68** | inductor:0/3, diode:0/9, transistor:0/2 |

## 3. DeepSeek-VL-1.3B-Chat Charter §5.3 L3 Single-Box Flip-Shift (`ds_l3_single_box`)
- **JSON Parse Rate**: `28/28` | **Blank `null` Control**: `4/4`
- **Localization (`24` unseen orig/hflip/vflip)**: `IoU>=0.50`=`0/24`, `IoU>=0.25`=`0/24`, mean IoU=`0.004`, mean center err=`575.37` (`[0,1000]` scale).
- **Flip Coordinate Following**: `r(cx_orig, 1000-cx_hflip)`=`-0.4322` (mean err=`767.25`, half-shift=`0/8`), `r(cy_orig, 1000-cy_vflip)`=`-0.0068` (mean err=`763.0`, half-shift=`0/8`).
