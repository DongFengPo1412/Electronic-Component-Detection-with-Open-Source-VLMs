# Phase 1 Round 64 Handoff — Full 4-Orientation Stage-1 (`rot270 -> u16`) + Outward-Halo & ISP-Bridged `@384px` Verifier v6 + `10-Verifier` Ensemble

## 1. Objective & Architecture
- **Hypothesis**:
  1. Drawing an **outward `+5px` halo frame** (`halo_pad=5, red_width=2`, `@384px` `144` tokens, `context_scale=2.3, min_crop_side=88px`) instead of painting over component rims preserves solder end-caps/leads/cathode stripes; training two 7-way Halo Verifier v6 arms on all `17` board-disjoint `R22_SCHED` boards (`six + target`) with `38%` smartphone ISP optical bridge simulation (`176..264` downscale + `GaussianBlur` + `JPEG 48..86`) improves high-resolution precision and cross-device robustness.
  2. Completing the 4th Stage-1 orientation **`rot_k = 3` (`270°` CCW)** on `1×1 + 2×2` (`r22 + r27`, `100` passes/adapter) achieves full rotational symmetry (`u14 -> u16`).
- **Execution & Receipts**:
  - `R64_PROTOCOL_OK board_overlap=0`: `s68` (`2,000` crops: `1,120` pos / `880` neg, `mined_pos=160, mined_neg=229`) and `s69` (`2,000` crops: `1,120` pos / `880` neg, `mined_pos=160, mined_neg=231`).
  - Stage-1 `rot270`: `r22` (`100` passes, `756` boxes, `8784.6s`), `r27` (`100` passes, `738` boxes, `2734.8s`) -> **`409` clustered net-new `rot270` candidates** (`fics_dev6=55, nat6=140, fpic_extra6=140, phone2=74`).
  - 2-Stage `R58` 8-view Refiner TTA on `rot270`: **`cons_valid=131/409`**, all `131` rescored across `8` frozen verifiers + `2` `R63` `Specialist-6` arms (`1042.36s`), expanding unified eval box pool to **`2,669`** unique boxes.
  - Halo Verifier v6 Training (`500` steps, `4-bit NF4 QLoRA`, `104/208` visual grads verified, `base_unchanged=True`):
    * `armA_r64_ver384_halo_s68`: `fro500=2.43039`, `vis_fro=1.99573`, `peak_mib=3214.1`, `wall_s=1772.682`.
    * `armB_r64_ver384_halo_s69`: `fro500=2.4643`, `vis_fro=2.02888`, `peak_mib=3214.1`, `wall_s=1801.044`.
  - Rescored all `2,669` boxes (`4-rot TTA`, `3748.78s`), applied 12 suite-agnostic Stage-2 configs (`48` JSONLs), locked (`R64_PRE_GT_LOCK_OK files=48`, `gt_read_during_inference: false`), and scored on CPU (`R64_SCORING_OK`).

## 2. Verified Scoring Results (All 12 Targets `gate_pass=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN, `<48`) | `nat6` F1 (TP/FP/FN) | `fpic12_combined` F1 (TP/FP/FN) | `fpic_extra6` F1 (TP/FP, `<48`) | `phone2` F1 (TP/FP) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`r64_ens10halo_u8only_v3_p50`** 🏆 | 0.6429 (18/6/14, `6/15`) | **0.7220 (74/14/43)** | **0.6810 (111/26/78)** 🏆 | **0.6116 (37/12, `25/50`)** | 0.2353 (10/13) |
| `r64_u16_v4_ver8hr_p45_a60_r55` | **0.6774 (21/9/11, `9/15`)** | 0.7207 (80/25/37) | 0.6686 (118/46/71) | 0.5802 (38/21, `26/50`) | **0.2889 (13/15)** |
| `r64_ens10halohr_u16_v4_p45_a60_r55` | 0.6441 (19/8/13, `7/15`) | 0.7182 (79/24/38) | 0.6629 (117/47/72) | 0.5714 (38/23, `26/50`) | 0.2667 (12/16) |
| `r64_halo_only_u14_v3_p48` | 0.5085 (15/12/17, `5/15`) | 0.7130 (77/22/40) | 0.6706 (115/39/74) | 0.5984 (38/17, `25/50`) | 0.2222 (11/26) |
| `r64_ens10halo_u14_v3_p48_a65_r58` | 0.6316 (18/7/14, `6/15`) | 0.7189 (78/22/39) | 0.6686 (116/42/73) | 0.5846 (38/20, `26/50`) | 0.2299 (10/15) |
| `r64_tta12_ens10halohr_selrare_u16_v4` | 0.6349 (20/11/12, `8/15`) | 0.7091 (78/25/39) | 0.6518 (117/53/72) | 0.5612 (39/28, `26/50`) | 0.2472 (11/16) |

## 3. Key Findings & Takeaways for Round 65
1. **New All-Time `fpic12_combined` Record (`0.6810`, `111/26/78`, `81.0%` Precision)**: Adding the outward `+5px` Halo Verifier v6 into the `10-Verifier` (`ens10halohr`) ensemble cut false positives on high-consensus `u8` candidates (`nat6 74/14/43` = **`84.1%` prec**; `fpic12` +0.42 pts over R60's `0.6768`).
2. **Strongest Standalone 2-Arm Verifier on FPIC (`nat6 0.7130 / fpic12 0.6706 / ex6 0.5984`)**: `r64_halo_only_u14_v3_p48` dramatically outperformed R61 Verifier v5 standalone (`nat6 0.6701`), while `fics_dev6` (`0.5085`) dipped because the `38%` heavy blur/downscale aug blurred tight DSLR FICS resistor end-caps when used standalone.
3. **`rot270` (`u14 -> u16`) Cross-Device Lift on `phone2` (`0.2500 -> 0.2889`)**: Completing the 4th Stage-1 orientation boosted `@384px` `phone2` F1 by `+3.89 pts` (`13/15`), while on FPIC `u16` added `+2..+6` FPs unless thresholded tighter (`r270 >= 0.62..0.65`).
4. **Immediate Opportunity for Round 65**: Per the strategic roadmap (`PHASE1_STRATEGIC_REVIEW_R62.md`), we now have ultra-strong `@384px` multi-view pseudo-teachers (`u10..u16` + `10-Verifier` + `Specialist-6`) across the **17 zero-leakage training boards** to build/distill a **fast high-precision single-pass student / joint refiner-classifier & compact Verifier** (`8–10×` inference speedup) plus calibrate `Verifier + Refiner-12 + Specialist-6` tie-breaking cleanly (`fics_dev6` `resistor <-> capacitor` & `inductor`) without extra FPs.
