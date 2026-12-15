# Phase 1 Round 89 — `Crop7-v6` Cross-Suite Stress Validation, 10k Bootstrap & `Qwen2` Sub-448 Granularity Test

## 1. Track A1: Mobile Degradation Robustness (`Rob90`, 176 GT/cond)
| Arm | Clean | Blur (s=1.5) | JPEG-q25 | LowLight+Glare | Perspective |
|---|---:|---:|---:|---:|---:|
| R86 (`Crop7-v4 Rot4`) | 0.7446 | 0.7091 | 0.6754 | 0.6877 | 0.7439 |
| **R89 (`Crop7-v6 Rot4`)** | **0.7436** | **0.7314 (0.98x)** | **0.6360 (0.86x)** | **0.7157 (0.96x)** | **0.7717 (1.04x)** |

## 2. Track A2 & A3: `FPIC12 BF16` (`189 GT`), `NL60 v2+v6` (`251 GT`), & 10k Paired Family Bootstrap
- **FPIC12 BF16 + `Crop7-v6 Rot4`**: `TP=47/189, FP=41, Micro-F1=0.3393, Macro-F1=0.2749, AP50=0.1805` (vs R87 v4 Rot4 `0.3256, FP=63`).
- **NL60 (`251 GT`) with `Crop7-v6`**: Direct 2-Stage `pure=0.6362` (TP=146, leaks=36), `scoped=0.6887` (TP=146, FP=27, leaks=1), Path F CPU-filter (`R88 v6_rot4`) = **`0.8161`** (TP=193, FP=29, leaks=3).
- **10k Paired Family Bootstrap (`R88 v6_rot4` vs `R84 v4_rot4`, `N=6`)**: `delta=+0.0358`, win/tie/loss=`5/0/1`, LOO min/max=`[+0.0108, +0.0459]`, 95% CI=`[-0.00281, 0.089602]` (`excludes_zero=False`).

## 3. Track B: `Qwen2-VL-2B` `2x2` Zoomed `448px` Sub-Tiling Granularity Test (`s20_front`, `111 GT`)
- **R81 Native `T768` Ref (`2-Stage`)**: `TP=22/111, FP=27, Micro-F1=0.2750, GeomTP=26/111`.
- **R89 `Sub-448` Stage-1 Only**: `TP=23/111, FP=114, Micro-F1=0.1855, GeomTP=35/111` (`<64px`: `11/65`).
- **R89 `Sub-448` + `Crop7-v4` (`2-Stage`)**: `TP=27/111, FP=45, Micro-F1=0.2951, Macro-F1=0.3115, GeomTP=34/111`.
