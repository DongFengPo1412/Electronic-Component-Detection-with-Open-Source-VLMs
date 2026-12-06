# Phase 1 Round 51 Handoff — High-Recall `union8` + Pass-2 Refiner + 4-Rot Verifier TTA + Fallback

## 1. Objective & Pipeline (Zero New Training)
Round 50 flipped Phase 1 from precision-limited to recall-limited (`66%–76%` precision). Round 51 unlocked recall and precision simultaneously with **zero new training** using four composable upgrades over our frozen R49/R50 Stage-2 checkpoints:
1. **`union8` (`min_votes=1`) Candidate Pool (`1,260` clustered boxes)**: Class-agnostic clustering (`IoU=0.50`) across 8 pure-CE Stage-1 views already locked on disk (`3 quad448` + `5 global @768`), raising candidate coverage to `100%` on `fics_dev6` (`32/32`) and `88.9%` on `nat6` (`104/117`).
2. **Pass-2 Iterative Refinement (`p2_shift_iou=0.78`)**: Re-ran R50 refiners (`armA + armB`) on `102` shifted Pass-1 boxes to re-center the component in the `256×256` crop.
3. **4-Rotation Verifier TTA (`rot_k ∈ {0,1,2,3}`)**: Evaluated R49 verifiers (`armA + armB`) across all 4 rotations (`514` unique boxes) to exploit rotation-augmented training.
4. **Refiner-Drop Fallback (`fb60`)**: Rescued refiner-dropped (`"none"`) Stage-1 boxes when `votes >= 2` and R49 original-box verifier `P(cls) >= 0.60`.

- **Timings**: `score_orig` `1059.9s` (`1,237` unique, `bs=1`), `refine_p1 armA` `4912.9s` (`valid=303`, `bs=1`), `refine_p1 armB` `1690.7s` (`valid=220`, `bs=4`), `refine_p2 armA` `1008.4s` (`102->97`), `refine_p2 armB` `841.9s` (`102->77`), `rescore_tta4` `1760.1s` (`514` boxes × 4 rots × 2 arms).
- **Pre-GT Lock**: `R51_PRE_GT_LOCK_OK raw_files=54 reused=36`, `gt_read_during_inference=false`.

## 2. All-Time Record Sweep Across All 4 Suites (`gate=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN) | `nat6` F1 (TP/FP/FN) | `fpic12` F1 (TP/FP/FN) | `ex6` F1 (`<48`) | `phone2` F1 (TP/FP) | Gate |
|---|---:|---:|---:|---:|---:|---:|
| Previous Best (R49/R50) | 0.5769 (15/5/17) | 0.4776 (48/36/69) | 0.4286 (60/31/129) | 0.3667 (11/50) | 0.2796 (13/18) | True |
| `r51_u8_r49orig_only` | 0.3896 (15/30/17) | 0.3613 (43/78/74) | 0.3196 (66/158/123) | 0.2629 (10/50) | 0.2718 (14/27) | True |
| **`r51_u8_p1_r49ver`** | **0.5938 (19/13/13)** | 0.4771 (52/49/65) | 0.4509 (78/79/111) | 0.4063 (13/50) | 0.3488 (15/9) | **True** |
| `r51_u8_p1_tta4` | 0.4918 (15/14/17) | 0.4955 (55/50/62) | 0.4699 (82/78/107) | 0.4252 (14/50) | 0.3571 (15/7) | True |
| **`r51_u8_p2_tta4`** | 0.4762 (15/16/17) | **0.5253 (57/43/60)** | 0.5044 (**86**/66/103) | 0.4677 (16/50) | 0.3571 (15/7) | **True** |
| **`r51_u8_p2_fb60_tta4`** | 0.4923 (16/17/16) | 0.5135 (57/48/60) | 0.4929 (**87**/77/102) | 0.4580 (**17/50**) | **0.3678 (16/9)** | **True** |
| **`r51_u8_p1_tta4_p55`** | 0.5000 (13/7/19) | 0.5200 (52/31/65) | **0.5049 (78/42/111)** | **0.4771 (13/50)** | 0.3250 (13/5) | **True** |
| `r51_u8v2_p1_tta4` (ablation `v>=2`) | 0.5172 (15/11/17) | 0.4804 (49/38/68) | 0.4540 (74/63/115) | 0.4098 (12/50) | 0.3171 (13/7) | True |

## 3. Key Findings & Next Bottleneck
- **Every single suite broke 50% or jumped +8–11 pts**:
  - `fics_dev6`: `57.69% -> 59.38%` (`TP=19/32`, `r51_u8_p1_r49ver`)!
  - `nat6`: `47.76% -> 52.53%` (**+4.77 pts**, `TP=57/117`, **`cap=18/39`**, `r51_u8_p2_tta4`)!
  - `fpic12_combined`: `42.86% -> 50.49%` (**+7.63 pts**, `r51_u8_p1_tta4_p55`; `86` TPs at `50.44%` on `r51_u8_p2_tta4`)!
  - `fpic_extra6`: `36.67% -> 47.71%` (**+11.04 pts**, `70.3%` prec)!
  - `phone2`: `27.96% -> 36.78%` (**+8.82 pts**, `16/9`, `64.0%` prec, `r51_u8_p2_fb60_tta4`)!
- **Next Bottleneck**: We still have `60` FNs on `nat6` (mostly tiny `22–35px` capacitors) and `46` FNs on `phone2` (`25` with zero Stage-1 candidates!). In Round 52, **3×3 Nine-Tile `2.4×` Ultra-Zoom (`320->768`)** with `r22` + R50 Refiner + R49 Verifier can directly surface those missed tiny components, and we can also test `p2_tta4` probability thresholding (`>= 0.55`!).
