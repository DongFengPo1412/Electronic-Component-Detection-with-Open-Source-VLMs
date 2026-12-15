# Phase 1 Round 91 — Symmetric `Qwen2-VL-2B` Real Stage-1 Hard-Mined `Crop7-v6` & Cross-Model Transfer

## 1. `Qwen2-VL-2B` `Crop7-v6` vs `Crop7-v4` (`DSLR_DEV_6FAM`, `583 GT` / `550` Frozen Proposals)

| Arm | TP/583 | FP | Micro-F1 | 5-Fresh F1 | Macro-F1 | AP50 | ECE | Pure-BG / Low-IoU FP | `ind/dio/tra` TP |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `qwen2_r85_v4_rot4 (ref)` | 197 | 177 | **0.4117** | 0.4377 | **0.2940** | 0.2760 | 0.3233 | 31 / 103 | 1/18, 3/20, 1/6 |
| `qwen2_r91_v6_1v` | 177 | 130 | **0.3978** | 0.4168 | **0.3137** | 0.2378 | 0.2273 | 22 / 62 | 5/18, 3/20, 1/6 |
| `qwen2_r91_v6_rot4` | 180 | 119 | **0.4082** | 0.4344 | **0.3103** | 0.2493 | 0.1750 | 20 / 56 | 3/18, 3/20, 1/6 |
| `qwen2_r91_v4_v6_blend` | 192 | 151 | **0.4147** | 0.4384 | **0.2959** | 0.2666 | 0.2326 | 24 / 84 | 1/18, 3/20, 1/6 |

## 2. 10k Paired Family Bootstrap & Cross-Model Hard-Mining Mechanism Transfer
- **`qwen2_r91_v6_rot4` vs `R85 v4_rot4`**: `delta=-0.0035`, `win/tie/loss=3/0/3`, `95% CI=[-0.023687, 0.01502]` (`excludes_zero=False`).
- **`qwen2_r91_v4_v6_blend` vs `R85 v4_rot4`**: `delta=+0.0030`, `win/tie/loss=3/0/3`, `95% CI=[-0.003167, 0.011868]` (`excludes_zero=False`).
- **Cross-Model Transfer (`v4 -> v6`)**: Qwen3 `s101` (`0.7624 -> 0.7982`, `Δ=+0.0358`, 3-seed mean `+0.0335`, ECE `0.1435 -> 0.0215`) vs Qwen2 (`0.4117 -> 0.4082`, `Δ=-0.0035`, ECE `0.3233 -> 0.1750`, Stage-1 Oracle Ceiling `0.5832`).
