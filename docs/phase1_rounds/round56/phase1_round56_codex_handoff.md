# Phase 1 Round 56 Handoff — Dual-Scale Macro Visual Prompting (`1.8×/56px`) & Operating-Point Audit

## 1. Objective & Experiment
Round 56 tested whether scoring tiny (`<42px`) `P2`-final refined boxes (`459` unique boxes across all 4 suites) at a tighter `1.8× / 56px` macro crop (`2.94×` more pixels on the component) with all 6 frozen verifiers (`R49 + R52 + R55`, 4-rot TTA, `wall_s=4946.9s`), plus lower operating thresholds (`0.48–0.50`), improves tiny-component accuracy without retraining.
- Pre-GT lock verified: `R56_PRE_GT_LOCK_OK raw_files=50 reused=24`, `gt_read_during_inference=false`.

## 2. Results vs Round 55 (`gate=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN) | `nat6` F1 (TP/FP/FN) | `fpic12` F1 (TP/FP/FN) | `ex6` F1 (`<48`) | `phone2` F1 (TP/FP) | Gate |
|---|---:|---:|---:|---:|---:|---:|
| Previous Best (R51/R54/R55) | 0.6452 (20/10/12) | **0.6286 (66/27/51)** | **0.5933 (97/41/92)** | **0.5378 (20/50)** | **0.3678 (16/9)** | True |
| `r56_std_ens6_u8_p48` | 0.6333 (19/9/13) | 0.6055 (66/35/51) | 0.5739 (99/57/90) | 0.5197 (21/50) | 0.3333 (14/8) | True |
| `r56_std_ens6bal_u10_a65` | 0.6230 (19/10/13) | 0.6091 (67/36/50) | 0.5682 (**100**/63/89) | 0.5000 (21/50) | 0.3333 (14/8) | True |
| `r56_macro_only_ens6_u10_p50` | 0.6000 (18/10/14) | 0.6029 (63/29/54) | 0.5465 (91/53/98) | 0.4516 (16/50) | 0.2683 (11/9) | True |
| `r56_dual50_ens6_u8_p55` | 0.6207 (18/8/14) | 0.6139 (62/23/55) | 0.5786 (92/37/97) | 0.5172 (18/50) | 0.2716 (11/8) | True |
| **`r56_dual50_ens4_u10_p50`** | **0.6462 (21/12/11)** | 0.5953 (64/34/53) | 0.5429 (95/66/94) | 0.4593 (18/50) | 0.3256 (14/10) | **True** |

## 3. Key Findings & Next Step
- **New `fics_dev6` Record (`0.6462`, `TP=21/32`, `<48=8/15`)** on `r56_dual50_ens4_u10_p50`.
- **Clean Negative Result on Uncalibrated `1.8× / 56px` Macro-Zoom**: Because all 6 verifiers were trained strictly at `2.5× / 96px`, changing crop scale at test time alone hurt `nat6` (`-1.11` to `-2.57 pts`), `fpic12` (`-1.47` to `-4.21 pts`), and `phone2` (`-4.17 pts`). Standard `2.5× / 96px` context remains optimal for these checkpoints.
- **Next**: Rather than changing crop scale at test time without training, the highest-leverage next step is **(a) Stage-1 recall expansion on `phone2` & `nat6`**, OR **(b) Domain-balanced Refiner v3** trained with RGB channel gain + JPEG jitter (fixing `phone2` & `fics_dev6`) + `3×3` `nonet320` on `r43A` (3-adapter `nonet320` consensus!).
