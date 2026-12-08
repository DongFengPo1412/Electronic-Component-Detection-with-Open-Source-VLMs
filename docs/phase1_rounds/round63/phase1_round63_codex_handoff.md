# Phase 1 Round 63 Handoff — Decoupled Objectness + `1:1:1:1:1:1` Balanced `@384px` Tight-Crop 6-Class Specialist + Tri-Source Fusion

## 1. Objective & Architecture
- **Hypothesis**: Decoupling object existence (`P_obj = 1 - P("none")`) from 6-class semantic discrimination and training two `1:1:1:1:1:1` strictly balanced `@384px` (`2.0×/72px`, `144` tokens, FICS/FPIC 50:50 including `target` boards) 6-class Specialist adapters (`300` crops/class = `1,800` total, zero `"none"` crops), then fusing `Verifier + Specialist-6 + 12-View Refiner Votes`, eliminates rare-class collapse (`inductor`, `diode`, `transistor`) and unlocks new recall highs.
- **Training & Rescoring**:
  - `armA_r63_cls384_bal_s66`: `step_450`, `fro450=2.96751`, `vis_fro=2.66623`, `peak_mib=3204.4`, `wall_s=1550.3`.
  - `armB_r63_cls384_bal_s67`: `step_450`, `fro450=2.59897`, `vis_fro=2.26416`, `peak_mib=3204.4`, `wall_s=1576.3`.
  - `rescore_cls6_tta4`: all `1,894` unique R59+R60+R62 consensus boxes scored (`4-rot TTA`, `2695.59s`).
  - `R63_PRE_GT_LOCK_OK files=48`, `gt_read_during_inference: false`.

## 2. Verified Scoring Results (`R63_SCORING_OK`, all 12 targets `gate_pass=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN, `<48`) | `nat6` F1 (TP/FP/FN) | `fpic12_combined` F1 (TP/FP/FN) | `fpic_extra6` F1 (TP/FP, `<48`) | `phone2` F1 (TP/FP) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `r63_tta8_obj_veronly_u14` | 0.6000 (21/17/11, `9/15`) | 0.6612 (81/47/36) | 0.5928 (**123**/103/66) | 0.4941 (**42**/56, **`29/50`**) | 0.2364 (13/35) |
| `r63_tta12_trispec_u14_p52` | **0.6389 (23/17/9, `8/15`)** | 0.6508 (**82**/53/35) | 0.5666 (117/107/72) | 0.4348 (35/54, `24/50`) | 0.2523 (**14**/35) |
| `r63_tta8_trispec_u14_hr_p48` | 0.5714 (20/18/12, `8/15`) | 0.6612 (81/47/36) | 0.5764 (117/100/72) | 0.4472 (36/53, `24/50`) | 0.2105 (12/40) |
| `r63_tta8_joint_tribal_u14_p46` | 0.6316 (18/7/14, `7/15`) | **0.6952 (73/20/44)** | **0.6347 (106/39/83)** | **0.5323 (33/19, `22/50`)** | 0.2195 (9/11) |
| `r63_tta8_tribal_u10_p52_a68` | 0.5797 (20/17/12, `8/15`) | 0.6696 (77/36/40) | 0.5907 (114/83/75) | 0.4744 (37/47, `24/50`) | 0.2264 (12/32) |

## 3. Breakthroughs & Calibration Lesson (for Round 64)
1. **All-Time Recall Breakthroughs + Rare-Class Activation**:
   - `inductor` jumped from **`0%` (`0/3` FICS, `0/2` NAT6) -> `66.7%` FICS (`2/3`) and `100.0%` NAT6 (`2/2`)** on `r63_tta8_trispec_u14_p52`!
   - All-time TP recall highs across the board: **`fics_dev6 23/32 (71.9%)`**, **`nat6 82/117 (70.1%, res=45/61=73.8%)`**, **`fpic12_combined 123/189 (65.1%)`**, **`fpic_extra6 42/72` (`<48=29/50 = 58.0%`)**, **`phone2 14` TP**.
2. **Why `P_obj >= 0.52` Over-Predicted Background**:
   - A background box with `P("none")=0.40, P("res")=0.32, P("cap")=0.28` had `max_c P(c)=0.32` (cleanly rejected before), but `P_obj = 0.60 >= 0.52` let through `+45..+70` background FPs!
   - Moreover, heavy uniform prior on `Specialist-6` (`0.50` weight in `tri_spec`) over-fires rare classes (`ind pred=9` vs `gt=3` on FICS) and drops `capacitor` slightly.
   - **Next Fix (`Round 64`, Zero-Training Grid/Threshold + Conditional Calibration + `phone2` Domain Fix)**: Combine strict **joint/high-`P_obj` background filtering (`P_obj >= 0.78` or `max_c P_ver7[c] >= 0.48`)** with calibrated **`Specialist-6` + `Refiner-12`** class voting (upweighting Specialist-6 specifically when it breaks ties or rescues `inductor`/`resistor`) so we capture the `+5..+7` TPs (`inductor 2/3, 2/2` + `resistor/capacitor` ties) WITHOUT the `45..70` background FPs!
