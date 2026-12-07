# Phase 1 Round 58 Handoff — High-Res `384×384` Recall-First Refiner v3 + Multi-Res `6-Refiner × 8-Verifier` Grand Pipeline

## 1. Objective & Architecture
- **Hypothesis**: Moving Stage-2 Refiner from `256×256` (`64` visual tokens, `width=2` red box) to `384×384` (`144` visual tokens, `width=3` red box) on `1,600` recall-first crops per arm (`1,280` pos with `2× <40px` weighting + `60%` hard near-miss `0.20..0.58` + `40% >=0.58`, `320` pure-BG negs, `75%` photometric/RGB-gain + `30%` JPEG aug) will cut near-miss localization errors and improve small capacitor/resistor separation, especially when paired with the 8-verifier multi-res ensemble (`R49/R52/R55 @256px` + `R57 @384px`).
- **Two Unmerged `384×384` Vision+Merger+LLM Refiner v3 Arms** (`144` visual tokens, `300` LoRA modules, `104/104` nonzero visual grads at step 1):
  - `armA_r58_ref384_vis_s60`: `step_400`, `deltaW_fro=2.45855`, `visual_deltaW_fro=1.86275`, `peak_mib=3266.7`, `wall_s=1320.2`.
  - `armB_r58_ref384_vis_s61`: `step_400`, `deltaW_fro=2.40152`, `visual_deltaW_fro=1.85531`, `peak_mib=3290.2`, `wall_s=1340.2`.
- **Stage-2 Refinement & Rescore**:
  - `P1` across `1,560` `union10` candidates: `armA` `valid=396/1560` (`bs=4 parity=4/4`, `826.86s`), `armB` `valid=545/1560` (`bs=1`, `2168.51s`).
  - `P2` across `332` shifted boxes: `armA` `valid=264/332` (`798.52s`), `armB` `valid=311/332` (`908.59s`).
  - `rescore_ver8_tta4`: `555` net-new `P2`-final boxes scored across all `8` verifiers × `4-rot TTA` (`2607.04s`).
  - `apply_stage2`: `12` targets × `4` suites = `48` JSONLs (`R58_PRE_GT_LOCK_OK`, `gt_read_during_inference: false`, `board_overlap=0`).

## 2. Verified Scoring Results (`R58_SCORING_OK`, all 12 targets `gate_pass=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN, `<48`) | `nat6` F1 (TP/FP/FN) | `fpic12_combined` F1 (TP/FP/FN) | `fpic_extra6` F1 (TP/FP, `<48`) | `phone2` F1 (TP/FP) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `r58_ref384_u10_ens8_a70` | 0.5926 (16/6/16, `6/15`) | **0.6766 (68/16/49)** 🏆 | **0.6375 (102/29/87)** 🏆 | 0.5714 (34/13, `22/50`) | 0.2963 (12/7) |
| `r58_ref384_u8_ens8_p55` | 0.5926 (16/6/16, `6/15`) | 0.6734 (67/15/50) | 0.6369 (100/25/89) | 0.5739 (33/10, `21/50`) | 0.2963 (12/7) |
| `r58_grand6x8_u8_p52` | **0.6557 (20/9/12, `7/15`)** 🏆 | 0.6606 (72/29/45) | 0.6279 (108/47/81) | 0.5714 (36/18, `24/50`) | 0.3256 (14/10) |
| `r58_grand6x8_u10_wbf_a70` | 0.6207 (18/8/14, `6/15`) | 0.6573 (70/26/47) | 0.6272 (106/43/83) | **0.5760 (36/17, `24/50`)** 🏆 | **0.3294 (14/9)** |
| `r58_grand6x8_u8_p55` | 0.6102 (18/9/14, `6/15`) | 0.6667 (71/25/46) | 0.6291 (106/42/83) | 0.5645 (35/17, `23/50`) | **0.3294 (14/9)** |
| `r58_grand6x8_u10_p52_a68` | 0.6452 (20/10/12, `7/15`) | 0.6516 (72/32/45) | 0.6211 (109/53/80) | 0.5692 (37/21, `25/50`) | 0.3256 (14/10) |

## 3. Key Takeaways & Next Bottleneck (for Round 59)
1. **Four Simultaneous All-Time Records**:
   - `nat6`: `0.6286` -> **`0.6766`** (+4.80 pts F1; `near_0.3_0.5` halved from 9 to **5**!).
   - `fpic12_combined`: `0.5933` -> **`0.6375`** (+4.42 pts F1; `77.9%` precision!).
   - `fpic_extra6` (blind): `0.5440` -> **`0.5760`** (+3.20 pts F1; `<48` recall up to `24/50` and `25/50` at `p52_a68`!).
   - `fics_dev6`: `0.6462` -> **`0.6557`** (+0.95 pts F1).
2. **Refiner v3 Precision vs Recall Tradeoff**:
   - Standalone `r58_ref384` is ultra-clean (`nat6` FP=15–16, `fpic12` FP=25–29) and dramatically tightens `bbox_2d` (`near_0.3_0.5=5`), while `grand6x8` merges `R50+R54+R58` to boost recall (`nat6 cap=26/39` vs `24/39`, `fpic12 TP=109/189` vs `102/189`), at the cost of extra FPs from `256px` refiners (`near_0.3_0.5` rises back to `9–13`).
   - Next bottleneck: `r58_ref384` is STILL conservative on `fics_dev6` (`16/32`) and `phone2` (`12/25`), and `grand6x8` includes `256px` boxes that still carry `near_0.3_0.5` FPs — plus Stage-1 `union10` still misses ~35% of `fpic12` components before Stage 2 even sees them!
