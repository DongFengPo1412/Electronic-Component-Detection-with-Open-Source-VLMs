# Phase 1 Round 69 — 3-Model Base DSLR (W/T) Smoke & Calibration Handoff

## 1. Execution & Protocol Summary
- **Scope**: Zero-shot base BF16 inference across `Qwen2-VL-2B-Instruct`, `DeepSeek-VL-1.3B-Chat`, and `Qwen3-VL-2B-Instruct` in strictly isolated subprocesses (`1` model per process, offline HF caches).
- **Smoke Boards**: `s18_front` (36 GT, sparse; ROI + 18 tiles @ `768×768`) and `s20_front` (111 GT, dense, 6 classes; ROI + 35 tiles @ `768×768`), totaling **55 VLM calls/model** (2 `W` + 53 `T`).
- **Pre-GT Lock**: `gt_read_during_inference=False`, `predictions.jsonl` SHA-256=`408feb3651ac8aa4...`.
- **Dual Scorer Parity**: `all_dual_scorers_exact=True` (`repo_r41` == `cleanroom_v1`, 0 discrepancies).
- **Sealed Holdouts Untouched**: pcb_21f_cc_12, pcb_48f_cc_26, pcb_64f_cc_32, s10, s12, s16, s19, s24

## 2. Combined 2-Board Smoke Results (s18_front + s20_front, 147 GT)

| Config | Mode | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 (6cls) | IoU>=0.75 TP | Class-Agnostic 1-to-1 TP | Trunc>=512 Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `deepseek__T_768` | T | 0 | 0 | 147 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 7.55% |
| `deepseek__W_roi` | W | 0 | 0 | 147 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 100.00% |
| `qwen2__T_768` | T | 6 | 95 | 141 | 0.0594 | 0.0408 | 0.0484 | 0.0254 | 2 | 8 | 5.66% |
| `qwen2__W_roi` | W | 0 | 0 | 147 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 50.00% |
| `qwen3__T_768` | T | 35 | 279 | 112 | 0.1115 | 0.2381 | 0.1518 | 0.1283 | 9 | 66 | 60.38% |
| `qwen3__W_roi` | W | 6 | 24 | 141 | 0.2000 | 0.0408 | 0.0678 | 0.0352 | 1 | 7 | 100.00% |

## 3. Per-Board & Weak-Class Breakdown (`s18_front` vs `s20_front`)

| Config | Board | GT | TP | FP | FN | Micro-F1 | Weak Classes TP (`inductor`/`diode`/`transistor`) |
|---|---|---:|---:|---:|---:|---:|---|
| `deepseek__T_768` | `s18_front` | 36 | 0 | 0 | 36 | 0.0000 | inductor:0/1, diode:0/1, transistor:0/0 |
| `deepseek__T_768` | `s20_front` | 111 | 0 | 0 | 111 | 0.0000 | inductor:0/3, diode:0/9, transistor:0/2 |
| `deepseek__W_roi` | `s18_front` | 36 | 0 | 0 | 36 | 0.0000 | inductor:0/1, diode:0/1, transistor:0/0 |
| `deepseek__W_roi` | `s20_front` | 111 | 0 | 0 | 111 | 0.0000 | inductor:0/3, diode:0/9, transistor:0/2 |
| `qwen2__T_768` | `s18_front` | 36 | 1 | 27 | 35 | 0.0312 | inductor:0/1, diode:0/1, transistor:0/0 |
| `qwen2__T_768` | `s20_front` | 111 | 5 | 68 | 106 | 0.0543 | inductor:0/3, diode:0/9, transistor:0/2 |
| `qwen2__W_roi` | `s18_front` | 36 | 0 | 0 | 36 | 0.0000 | inductor:0/1, diode:0/1, transistor:0/0 |
| `qwen2__W_roi` | `s20_front` | 111 | 0 | 0 | 111 | 0.0000 | inductor:0/3, diode:0/9, transistor:0/2 |
| `qwen3__T_768` | `s18_front` | 36 | 13 | 77 | 23 | 0.2063 | inductor:0/1, diode:0/1, transistor:0/0 |
| `qwen3__T_768` | `s20_front` | 111 | 22 | 202 | 89 | 0.1313 | inductor:0/3, diode:1/9, transistor:0/2 |
| `qwen3__W_roi` | `s18_front` | 36 | 5 | 9 | 31 | 0.2000 | inductor:0/1, diode:0/1, transistor:0/0 |
| `qwen3__W_roi` | `s20_front` | 111 | 1 | 15 | 110 | 0.0157 | inductor:0/3, diode:0/9, transistor:0/2 |

## 4. Latency, VRAM, Visual Token & Runtime Diagnostics

| Config | Calls | Load (s) | Infer (s) | Avg GPU s/call | Peak VRAM (MiB) | Projected 6-Board `DSLR_DEV_6FAM` Time (min) |
|---|---:|---:|---:|---:|---:|---:|
| `deepseek__T_768` | 53 | 9.73 | 795.13 | 15.003 | 4011.8 | 126.68 |
| `deepseek__W_roi` | 2 | 9.73 | 88.23 | 44.117 | 4011.8 | 4.57 |
| `qwen2__T_768` | 53 | 9.35 | 2474.50 | 46.689 | 6066.0 | 393.90 |
| `qwen2__W_roi` | 2 | 9.35 | 63.08 | 31.538 | 6066.0 | 3.31 |
| `qwen3__T_768` | 53 | 11.38 | 1514.78 | 28.581 | 4296.0 | 241.22 |
| `qwen3__W_roi` | 2 | 11.38 | 68.55 | 34.274 | 4296.0 | 3.62 |

- **Qwen2 `patch_embed` Pre-Hook**: `float_verified=True`, dtypes=['torch.bfloat16'].
- **DeepSeek W-mode `expand2square`**: [{'call_id': 's18_front__W', 'sq_size': 3489, 'pad_left': 0.0, 'pad_top': 781.5, 'aspect_ratio': 1.8115}, {'call_id': 's20_front__W', 'sq_size': 4036, 'pad_left': 0.0, 'pad_top': 487.5, 'aspect_ratio': 1.3185}]
- **DSLR Split Registry**: `DSLR_DEV_6FAM` = 6 boards across 6 unique physical families (0 train-family overlap).

## 5. Round 70 Calibration Recommendation
- Projected full 6-board `DSLR_DEV_6FAM` (`W` + `T` = `6 + 506` calls/model, all 3 models): **773.3 min (12.89 h)**.
- Max `512`-token truncation rate across configs: **100.00%** -> Recommended `max_new_tokens` for Round 70 Table A: **1024**.
- **Visual Overlays**: Saved 12 inspection PNGs in `overlays/` (`{side_id}_{config_id}_overlay.png`).
