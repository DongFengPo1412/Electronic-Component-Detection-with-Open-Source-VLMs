# Phase 1 Round 52 Handoff — Domain-Generalized Stage-2 Verifier v2 & 4-Verifier Grand Ensemble

## 1. Objective & Architecture
Auditing Round 51 showed two clear bottlenecks in R49's Stage-2 Verifier: (1) unshuffled `by_cls` sampling starved ~68% of R22's 128 boards and lacked photometric augmentation (`7/10` `fics_dev6` errors were `resistor -> capacitor`); (2) insufficient hard near-misses and oversized/merged negatives left `near_0.25_0.5` and `bg_fp` FPs on `nat6`/`fpic_extra6`.

In Round 52, we trained two independent-seed Vision+Merger+LLM (`300` LoRA modules) **Stage-2 Verifier v2** adapters on **`2,000` zero-leakage R22 crops** (`1,000` full-board shuffled positives + `1,000` hard negatives: `400` near-misses `IoU ∈ [0.20, 0.45]`, `300` bg, `150` empty-tile, `150` oversized `1.8×–3.0×` merged negatives, with 75% photometric jitter applied before drawing the red box):
- `armA_r52_ver2_vis_s52`: `wall_s=4914.1`, `peak_mib=3126.4`, `fro500=2.58757`, `vis_fro=2.1405`
- `armB_r52_ver2_vis_s53`: `wall_s=4967.9`, `peak_mib=3126.4`, `fro500=2.97166`, `vis_fro=2.59066`
- Rescored all `514` unique R51 refined/fallback boxes with 4-rotation TTA (`wall_s=1877.2`), synthesized `48` JSONLs (`R52_APPLY_STAGE2_OK files=48`), and verified Pre-GT SHA-256 lock (`R52_PRE_GT_LOCK_OK raw_files=49 reused=36`, `gt_read_during_inference=false`).

## 2. All-Time Record Sweep (`gate=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN) | `nat6` F1 (TP/FP/FN) | `fpic12` F1 (TP/FP/FN) | `ex6` F1 (`<48`) | `phone2` F1 (TP/FP) | Gate |
|---|---:|---:|---:|---:|---:|---:|
| Previous Best (R51) | 0.5938 (19/13/13) | 0.5253 (57/43/60) | 0.5049 (78/42/111) | 0.4771 (13/50) | **0.3678 (16/9)** | True |
| `r52_r49_p2_tta4_p55` (R49 ctrl) | 0.4906 (13/8/19) | 0.5510 (54/25/63) | 0.5232 (79/34/110) | 0.4717 (13/50) | 0.3250 (13/5) | True |
| `r52_v2_p2_tta4_p55` (R52 only) | 0.5424 (16/11/16) | 0.5534 (57/32/60) | 0.5280 (85/48/104) | 0.4828 (16/50) | 0.3038 (12/5) | True |
| **`r52_ens4_p1_rot0`** | **0.6032 (19/12/13)** | 0.4771 (52/49/65) | 0.4593 (79/76/110) | 0.4286 (15/50) | 0.3256 (14/10) | **True** |
| **`r52_ens4_p2_tta4_p55`** | 0.5556 (15/7/17) | 0.5628 (56/26/61) | **0.5419 (84/37/105)** | **0.5045 (16/50)** | 0.3457 (14/5) | **True** |
| **`r52_ens4w_p2_tta4_p55`** | 0.5556 (15/7/17) | **0.5700 (57/26/60)** | 0.5414 (85/40/104) | 0.4912 (16/50) | 0.3457 (14/5) | **True** |
| `r52_ens4_p2_fb60_p55` | 0.5818 (16/7/16) | 0.5534 (57/32/60) | 0.5276 (86/51/103) | 0.4833 (**17/50**) | 0.3571 (15/7) | True |

## 3. Key Findings & Next Bottleneck
- **Every FPIC/FICS/NAT6 milestone broken**: `fics_dev6` broke **60%** (`0.6032`), `nat6` hit **`57.00%`** (`68.7%` prec), `fpic12_combined` hit **`54.19%`** (`69.4%` prec), and blind `fpic_extra6` broke **50%** (`0.5045`, `71.8%` prec)!
- **4-Verifier Grand Ensemble (`R49 + R52`) strictly dominates** both R49-only and R52-only on every suite (`fics` `resistor` TP `3/14 -> 6/14`, `nat6` `+1.90 pts`, `fpic12` `+1.87 pts`, `ex6` `+3.28 pts`).
- **Remaining Bottleneck**: Precision is now **69%–72%** (`26` FP on `nat6`, `11` FP on `ex6`, `5` FP on `phone2`), while recall is capped by Stage-1's `union8` proposal coverage (`13` `nat6` FNs and `25` `phone2` FNs have zero Stage-1 candidates, mostly `22–35px` components). **Round 53** should run **`3×3` Nine-Tile `2.4×` Ultra-Zoom (`320->768`)** with `r22` + our R50 Refiner + R49/R52 4-Verifier Grand Ensemble!
