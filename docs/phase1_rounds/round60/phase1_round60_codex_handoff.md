# Phase 1 Round 60 Handoff — Stage-1 `90°/180°` Multi-Orientation Proposal Expansion (`union10 -> union14`) + `Ver-8` Grand Fusion

## 1. Objective & Architecture (Zero Training)
- **Hypothesis**: Stage-1 `r22` and `r27` had only ever been evaluated at `0°`, creating raster-order `(y1, x1, y2, x2)` truncation/attention decay and orientation blind spots. Running `r22` and `r27` at `rot_k in {1, 2}` (`90°/180°` CCW) across `1×1` global + `2×2` quad (`416/768`) windows (`200` passes/adapter), extracting net-new clustered proposals (`max_IoU < 0.55` vs `union10`), refining them via 2-stage `8-view @384px` Refiner v3 TTA (`rot 0/2` -> active filter -> `rot 1/3`), and scoring with `Ver-8` (`ens8` & `ens8hr` upweighting `R57 @384px`) breaks both the `0.70` `fics_dev6` barrier and raises `nat6`/`fpic12` recall ceilings.
- **Verification**:
  - Synthetic PIL Stage-1 inverse-rotation unit test passed (`<= 2.5 px` error across `global`, `q_tl`, `q_br` for `rot_k=1,2`).
  - `r22` `rot12`: `200` passes, `1,445` boxes (`5288.5s`); `r27` `rot12`: `200` passes, `1,436` boxes (`5702.4s`).
  - `extract_rot_new`: `2,881` raw rot boxes -> **`958` clustered net-new candidates** (`fics=150, nat6=300, ex6=306, phone2=202`).
  - 2-stage `384px` Refiner TTA (`1916` tasks/arm in `P02`, `594` tasks/arm on `297` active survivors in `P13`): **`cons_valid=297/958`**, all `297` unique boxes scored across all 8 verifiers × `4-rot TTA` (`1778.78s`).
  - `R60_PRE_GT_LOCK_OK files=48`, `gt_read_during_inference: false`.

## 2. Verified Scoring Results (`R60_SCORING_OK`, all 12 targets `gate_pass=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN, `<48`) | `nat6` F1 (TP/FP/FN) | `fpic12_combined` F1 (TP/FP/FN) | `fpic_extra6` F1 (TP/FP, `<48`) | `phone2` F1 (TP/FP) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `r60_u14_v4_ens8hr_p45_a60_r55` | **0.7000 (21/7/11, `9/15`)** 🏆 | 0.7273 (**80**/23/37) | 0.6724 (**118**/44/71) | 0.5802 (38/21, `26/50`) | 0.2500 (11/15) |
| `r60_u14_v3_ens8_p48_a65_r58` | 0.6552 (19/7/13, `7/15`) | **0.7281 (79/21/38)** 🏆 | 0.6763 (117/40/72) | 0.5891 (38/19, `26/50`) | 0.2353 (10/13) |
| `r60_u10_v3_u8only_ens8hr_p50` | 0.6429 (18/6/14, `6/15`) | 0.7150 (74/16/43) | **0.6768 (111/28/78)** 🏆 | **0.6116 (37/12, `25/50`)** | **0.2588 (11/12)** |
| `r60_u10_v3_ens8hr_p46_a62` | **0.7000 (21/7/11, `9/15`)** 🏆 | 0.7196 (77/20/40) | 0.6686 (115/40/74) | 0.5846 (38/20, `26/50`) | 0.2558 (11/13) |
| `r60_u14_v3_ens8hr_p46_a62_r55` | **0.7000 (21/7/11, `9/15`)** 🏆 | 0.7143 (**80**/27/37) | 0.6629 (**118**/49/71) | 0.5758 (38/22, `26/50`) | 0.2558 (11/13) |

## 3. Key Takeaways & Next Bottleneck (for Round 61)
1. **Three New All-Time Records (`fics_dev6 0.7000`, `nat6 0.7281`, `fpic12_combined 0.6768`)**:
   - `fics_dev6` broke **70.00%** for the first time (`0.6557 -> 0.7000`, `21/7/11`, `<48=9/15`, +4.43 pts F1).
   - `nat6` climbed to **`0.7281`** (`79/21/38`), and `r60_u14_v4_ens8hr_p45_a60_r55` achieved **`80/117` TP (`68.4%` recall)** with **`cap=31/39` (`79.5%`)** & **`res=43/61` (`70.5%`)**, and **`118/189` TP (`62.4%` recall)** on `fpic12_combined`!
2. **Remaining Bottleneck**:
   - Look at `R57 @384px` Verifier v4: it is STILL the only `384px` verifier, and it was trained BEFORE `R58`/`R59`/`R60` `384px` Refiner TTA existed (using 30% `@256px`-mined negatives from R55)! Training **Verifier v5 (`@384px`, `144` tokens)** on **real hard negatives & tight positives mined directly from `R58/R59/R60` `@384px` TTA consensus outputs** (with `near_0.3_0.5=8..12` and `bg_lt_0.1=21..27` still dominating `nat6` FPs!) is the highest-leverage next step!
