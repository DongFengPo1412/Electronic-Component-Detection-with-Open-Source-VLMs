# Phase 1 Round 70 — Table A 6-Board `W_roi`, `s20_front` Calibration & DeepSeek L1/L2 Handoff

## 1. Protocol & Integrity
- **Pre-GT Lock**: `gt_read_during_inference=False`, `predictions.jsonl` SHA-256=`d5a9ab562d654395...`.
- **Dual Scorer Parity**: `all_dual_scorers_exact=True` (`repo_r41 == cleanroom_v1`, 0 discrepancies).
- **Reserve & Sealed Holdouts Untouched**: pcb_21f_cc_12, pcb_48f_cc_26, pcb_64f_cc_32, s10, s12, s16, s19, s24, s31, s31_front

## 2. Table A — 6-Board `DSLR_DEV_6FAM` `W_roi` (6 Unique Physical Families, 583 GT, max_new_tokens=1024)

| Model Arm | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 (6cls) | IoU>=0.75 TP | Geom 1-to-1 TP | Trunc Rate | Avg GPU s/board |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen2__W_roi_1024` | 0 | 75 | 583 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 1 | 33.33% | 55.86 |
| `deepseek__W_roi_1024` | 0 | 0 | 583 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 16.67% | 6.58 |
| `qwen3__W_roi_1024` | 8 | 138 | 575 | 0.0548 | 0.0137 | 0.0219 | 0.0108 | 5 | 22 | 100.00% | 154.13 |

## 3. `s20_front` `T_768` Calibration & Dense-10 Prompt Sensitivity (111 GT on full board)

| Arm | Scope | TP | FP | FN | Micro-F1 | Macro-F1 | Geom TP | Avg GPU s/tile | Trunc Rate | Proj 506 Tiles (min) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3__T768_compact1024` | 111 GT | 26 | 195 | 85 | 0.1566 | 0.1583 | 42 | 108.62 | 60.00% | 916.23 |
| `qwen2__T768_576tok_json` | 111 GT | 0 | 2 | 111 | 0.0000 | 0.0000 | 0 | 25.35 | 17.14% | 213.96 |
| `deepseek__dense10_1shot_json` | 83 GT | 0 | 20 | 83 | 0.0000 | 0.0000 | 0 | 1.54 | 0.00% | None |
| `deepseek__dense10_ref_det` | 83 GT | 0 | 0 | 83 | 0.0000 | 0.0000 | 0 | 5.08 | 70.00% | None |

- **Qwen3 Compact-1024 vs R69**: F1 `0.1313` -> `0.1566`, trunc=`60.00%`, avg `108.624s`/tile.
- **Qwen2 576tok+JSON vs R69**: F1 `0.0543` -> `0.0000`, avg GPU `46.689s` -> `25.349s`/tile, VRAM `6066.0` -> `5397.5` MiB.
- **Qwen2 `patch_embed` Pre-Hook**: `float_verified=True`, dtypes=['torch.bfloat16'].

## 4. DeepSeek-VL-1.3B-Chat Ability Boundary Probe (Charter §5.3)
- **L1 Presence (`28` calls)**: real-tile accuracy=`50.00%`, balanced accuracy=`50.00%` (pos recall=`100.00%`, neg spec=`0.00%`), blank-control pass=`0/4`, answers={'yes': 28}.
- **L2 Quadrant Shift/Flip (`28` calls)**: real/flip accuracy=`29.17%` (7/24), paired 3-way consistent=`0/8`, constant-collapse pairs=`0/8`, blank=`1/4`, answers={'bottom-right': 11, 'top-right': 15, 'top-left': 1, 'none': 1}.
