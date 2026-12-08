# Phase 1 Round 62 Handoff — Wide-Snap `384×384` Refiner v4 + `12-View` Grand Consensus + Calibrated `10-Verifier` Fusion

## 1. Objective & Architecture
- **Hypothesis**: Training two wide-snap recall-first `384×384` (`144` visual tokens) Refiner v4 arms (`85%` pos on `2,000` crops with `3× <36px` weighting, `65%` wide hard offsets `0.15..0.58`, `120` real mined offset pairs), running `0°/180°` TTA across all `1,015` active `u14` anchors (`718 u10 + 297 rot`), forming a `12-view` (`R58 8v + R62 4v`) grand consensus across `4` `@384px` refiners, and testing calibrated `10-Verifier` fusion recovers remaining recall (`fics`, `phone2`, tiny `<48px` SMDs).
- **Training & Inference**:
  - `armA_r62_ref384v4_vis_s64`: `step_500`, `fro500=2.90254`, `vis_fro=2.33112`, `peak_mib=3291.7`, `wall_s=1924.8`.
  - `armB_r62_ref384v4_vis_s65`: `step_500`, `fro500=2.68947`, `vis_fro=2.07772`, `peak_mib=3290.9`, `wall_s=1943.5`.
  - `refine_tta02`: `2,030` tasks/arm -> `armA valid=1,718` (`6954.6s`), `armB valid=1,639` (`6969.6s`).
  - `fuse_and_rescore_ver10_tta4`: `r62_valid=934/1,015`, `tta12_valid=982/1,015`, `1,843` net-new boxes scored across all `10` verifiers (`4-rot TTA`).
  - `R62_PRE_GT_LOCK_OK files=48`, `gt_read_during_inference: false`.

## 2. Verified Scoring Results (`R62_SCORING_OK`, all 12 targets `gate_pass=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN, `<48`) | `nat6` F1 (TP/FP/FN) | `fpic12_combined` F1 (TP/FP/FN) | `fpic_extra6` F1 (TP/FP, `<48`) | `phone2` F1 (TP/FP) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `r62_tta12_v4_u14_ens8_p48_a65_r58` | 0.6780 (20/7/12, `8/15`) | **0.7248 (79/22/38)** | **0.6744 (117/41/72)** | 0.5891 (38/19, **`26/50`**) | **0.2791 (12/12)** |
| `r62_tta12_v5_u14_ens8hr_p45_a60_r55` | **0.6984 (22/9/10, `9/15`)** | 0.7059 (78/26/39) | 0.6610 (116/46/73) | 0.5846 (38/20, **`26/50`**) | 0.2697 (12/15) |
| `r62_tta12_v4_u10_ens10cal_p42_a58` | 0.6885 (21/8/11, `8/15`) | 0.7204 (76/18/41) | 0.6647 (113/38/76) | 0.5736 (37/20, `25/50`) | 0.2558 (11/13) |
| `r62_tta12_v4_u8_ens8hr_p50` | 0.6897 (20/6/12, `8/15`) | 0.6890 (72/20/45) | 0.6586 (109/33/80) | **0.6066 (37/13, `25/50`)** | 0.2619 (11/11) |
| `r62_refv4_u14_v2_ens8_p48_a65_r58` | 0.6780 (20/7/12, `8/15`) | 0.6948 (74/22/43) | 0.6510 (111/41/78) | 0.5781 (37/19, `25/50`) | **0.2791 (12/12)** |

## 3. Key Takeaways
1. **Recall & Cross-Domain Gains (`fics_dev6 22/32 TP`, `phone2 +4.4 pts`)**: `r62_tta12` unlocked our highest ever `fics_dev6` TP count (**`22/32 = 68.8%`** vs `21/32` in R60), boosted `phone2` among `384px` runs (`0.2353 -> 0.2791`), and lifted `nat6 cap=31/39` (`79.5%`) with `near_0.3_0.5=8`.
2. **Localization Dilution & Verifier Comparison**: Blending `R62` wide-snap (`0.15..0.58`) boxes with `R58` (`0.20..0.58`) slightly softened tight IoU boundaries (`r62_refv4` alone `nat6 0.6948`), so `tta12` closely approached but did not surpass R60's F1 records (`fics 0.7000`, `nat6 0.7281`, `fpic12 0.6768`, `ex6 0.6218`). Moreover, calibrated `ens10` (`p40..p45`) still trailed `ens8`/`ens8hr` on `fpic12`/`ex6`.
