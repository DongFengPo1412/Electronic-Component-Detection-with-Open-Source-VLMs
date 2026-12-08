# Phase 1 Round 61 Handoff — Self-Mined `384×384` Verifier v5 + `10-Verifier` Multi-Res Grand Ensemble

## 1. Objective & Architecture
- **Hypothesis**: Training two `384×384` (`144` visual tokens) Verifier v5 arms on `2,200` crops including real `R58 armA @384px` mined positives/hard negatives (`r61_mined_ref384_meta.json`: `pos=183, nm=23, bg=136`, `wall_s=2166.6`) + tight-jittered (`IoU >= 0.72`) synthetic positives and tight-boundary (`0.30..0.47`) / half-box (`0.20..0.47`) negatives will suppress remaining `near_0.3_0.5` and `bg` FPs when combined into a `10-Verifier` (`6@256px + 4@384px`) ensemble.
- **Training & Rescoring**:
  - `armA_r61_ver384m_vis_s62`: `step_550`, `fro550=2.94703`, `vis_fro=2.58383`, `peak_mib=3198.1`, `wall_s=1918.2`.
  - `armB_r61_ver384m_vis_s63`: `step_550`, `fro550=2.74507`, `vis_fro=2.37783`, `peak_mib=3198.1`, `wall_s=1884.2`.
  - `rescore_v5_tta4`: all `967` unique R59+R60 consensus boxes scored across both arms × `4-rot TTA` (`1358.81s`).
  - `R61_PRE_GT_LOCK_OK files=48`, `gt_read_during_inference: false`.

## 2. Verified Scoring Results (`R61_SCORING_OK`, all 12 targets `gate_pass=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN, `<48`) | `nat6` F1 (TP/FP/FN) | `fpic12_combined` F1 (TP/FP/FN) | `fpic_extra6` F1 (TP/FP, `<48`) | `phone2` F1 (TP/FP) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `r61_ens10hr_u8only_v3_p50` | 0.6429 (18/6/14, `6/15`) | **0.7164 (72/12/45)** | **0.6751 (107/21/82)** | **0.6034 (35/9, `23/50`)** | **0.2558 (11/13)** |
| `r61_ens10hr_u10_v3_p46_a62` | 0.6429 (18/6/14, `6/15`) | 0.7157 (73/14/44) | 0.6708 (109/27/80) | 0.5950 (36/13, `24/50`) | 0.2558 (11/13) |
| `r61_ens10hr_u14_v4_p45_a60_r55` | 0.6429 (18/6/14, `6/15`) | 0.7150 (74/16/43) | 0.6707 (111/31/78) | 0.5968 (37/15, `25/50`) | 0.2558 (11/13) |
| `r61_ens10_u10_v3_p48_a65` | 0.6429 (18/6/14, `6/15`) | 0.7122 (73/15/44) | 0.6708 (109/27/80) | 0.6000 (36/12, `24/50`) | 0.2558 (11/13) |
| `r61_ver384x4_u10_v3_p48_a65` | 0.5818 (16/7/16, `4/15`) | 0.6866 (69/15/48) | 0.6500 (104/27/85) | 0.5882 (35/12, `23/50`) | 0.2326 (10/14) |
| `r61_v5_u10_v3_p48_a65` | 0.5385 (14/6/18, `3/15`) | 0.6701 (65/12/52) | 0.6133 (92/19/97) | 0.5094 (27/7, `15/50`) | 0.2093 (9/15) |

## 3. Honest Scientific Finding & Next Step (for Round 62)
1. **Precision Gain vs Calibration Shift**:
   - Verifier v5 pushed precision to new highs (`85.7%` on `nat6` `72/12`, `83.6%` on `fpic12` `107/21`, `near_0.3_0.5: 9 -> 6`), but training with `IoU >= 0.72` positives + `0.30..0.47` tight near-misses + `0.20..0.47` half-boxes over-penalized borderline `0.50..0.70` detections (`u14` recall dropped `80 -> 74` on `nat6`, `118 -> 111` on `fpic12`, `21 -> 18` on `fics_dev6`), so Round 61 did not break Round 59/60 F1 records.
2. **Next Bottleneck**:
   - To push past `fics 70.00%`, `nat6 72.81%`, `fpic12 67.68%`, and `ex6 62.18%`, we need **higher recall & better `270°` Stage-1 orientation coverage** AND/OR **threshold-calibrated `R60+R61` fusion** rather than penalizing `0.50..0.70` boxes with `0.30` weight on strict v5!
