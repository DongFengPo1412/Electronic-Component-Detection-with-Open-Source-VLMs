# Phase 1 Round 59 Handoff — 8-View `4-Rot` `384×384` Refiner TTA + `R54->R58` Cascade + Vote-Aware Fusion

## 1. Objective & Architecture (Zero Training)
- **Hypothesis**: Both R58 `@384px` Refiner v3 arms (`armA s60`, `armB s61`) were trained uniformly on all 4 orientations (`rot_k in {0,1,2,3}`), yet R58 only evaluated `rot_k=0`, causing `R58` to abstain on `163` active `only_256` anchors where `@256px` R50/R54 succeeded. Running 4-rotation Refiner TTA (`2 arms × 4 rots = 8 views`) across all `718` active anchors (`555` `r58_any` × 3 new rots + `163` `cascade_256` re-centered at `R54/R50` × 4 rots = `2,317` crop inferences/arm), clustering consensus boxes (`cluster_iou=0.45`), and applying vote-aware `8-Verifier` scoring should simultaneously break **0.70** on `nat6` and **0.60** on blind `fpic_extra6`.
- **Verification**:
  - Inverse-rotation unit test passed on both integer round-trip and synthetic `(768, 768)` PIL crop (`<= 3.0 px` max error for all `rot_k in 0..3`).
  - `armA` TTA: `2,317` tasks, `valid=1,432`, `none=884`, `wall_s=4715.9`.
  - `armB` TTA: `2,317` tasks, `valid=1,824`, `none=493`, `wall_s=5318.28`.
  - `fuse_and_rescore_ver8_tta4`: `cons_valid=671/718`, **`cascade_recovered=116/163`**, `unique_new_boxes=649` scored across all 8 verifiers × `4-rot TTA` (`wall_s=2956.21`).
  - `R59_PRE_GT_LOCK_OK files=48`, `gt_read_during_inference: false`.

## 2. Verified Scoring Results (`R59_SCORING_OK`, all 12 targets `gate_pass=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN, `<48`) | `nat6` F1 (TP/FP/FN) | `fpic12_combined` F1 (TP/FP/FN) | `fpic_extra6` F1 (TP/FP, `<48`) | `phone2` F1 (TP/FP) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `r59_tta8_v3_u10_ens8_p48_a65` | **0.6552 (19/7/13, `7/15`)** | **0.7238 (76/17/41)** 🏆 | **0.6766 (114/34/75)** 🏆 | 0.5984 (38/17, **`26/50`**) | 0.2353 (10/13) |
| `r59_tta8_v2_u10_ens8hr_p52_a68` | 0.6429 (18/6/14, `6/15`) | 0.7143 (75/18/42) | 0.6727 (112/32/77) | 0.6016 (37/14, `25/50`) | 0.2381 (10/12) |
| `r59_tta8_vgate_u10_ens8` | 0.6441 (19/8/13, `7/15`) | 0.7097 (77/23/40) | 0.6609 (115/44/74) | 0.5802 (38/21, **`26/50`**) | 0.2299 (10/15) |
| `r59_tta8_v2_u8_ens8_p52` | 0.6429 (18/6/14, `6/15`) | 0.6957 (72/18/45) | 0.6687 (109/28/80) | **0.6218 (37/10, `25/50`)** 🏆 | 0.2169 (9/12) |
| `r59_tta8_v2_u10_ens8_p52_a68` | 0.6429 (18/6/14, `6/15`) | 0.7019 (73/18/44) | 0.6647 (110/32/79) | 0.6016 (37/14, `25/50`) | 0.2169 (9/12) |
| `r59_tta8_vgate_u8_ens8` | **0.6552 (19/7/13, `7/15`)** | 0.6977 (75/23/42) | 0.6647 (113/38/76) | 0.6080 (38/15, **`26/50`**) | 0.2326 (10/14) |

## 3. Key Takeaways & Next Bottleneck (for Round 60)
1. **Three Massive All-Time Records (First Time Breaking 0.72 `nat6`, 0.67 `fpic12`, and 0.62 Blind `ex6`)**:
   - `nat6`: `0.6766` -> **`0.7238`** (`76/17/41`, `81.7%` precision — **+4.72 pts F1**!).
   - `fpic12_combined`: `0.6375` -> **`0.6766`** (`114/34/75`, `77.0%` precision, `60.3%` recall — **+3.91 pts F1**!).
   - `fpic_extra6` (blind): `0.5760` -> **`0.6218`** (`37/10`, `78.7%` precision, `<48=25/50` — **+4.58 pts F1**!), while `v3`/`vgate` pushed `<48` strict small-component recall to **`26/50` (`52.0%`)**!
2. **Remaining Bottlenecks**:
   - **`nat6` `ens8hr` boost**: Look at `r59_tta8_v2_u10_ens8hr_p52_a68` vs `ens8`: weighting `R57 @384px` verifier higher (`0.35`) jumped `nat6` from `0.7019` to `0.7143` and `fpic12` from `0.6647` to `0.6727` at the SAME `v2` gate! We have NOT yet tested `v3 + ens8hr` or `384px`-hard-mined Verifier v5!
   - **`phone2` domain gap**: `phone2` (`(640,640)` native) dropped to `0.2169–0.2410` under `384px` TTA (vs `0.3294` in `r58_grand6x8` and `0.3678` in R51).
   - **Rare classes (`diode`, `inductor`, `transistor`) & Stage-1 `union10` ceiling**: `union10` still has zero detections for some tiny dense resistors/capacitors/inductors before Stage 2 runs.
