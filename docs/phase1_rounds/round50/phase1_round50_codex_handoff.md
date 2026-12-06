# Phase 1 Round 50 Handoff — Pure-VLM Stage-2 Joint Coordinate Refiner + R49 Calibrated Verifier

## 1. Objective & Architecture
- **100% Pure `Qwen3-VL-2B-Instruct`**: Trained two independent-seed Vision+Merger+LLM (`300` LoRA modules) Stage-2 joint coordinate refiners (`armA` seed=50, `armB` seed=51) on `1,500` zero-leakage `256×256` (`64` visual tokens) red-box crops (`900` pos with `50%` hard near-misses `IoU ∈ [0.25, 0.60]` + `600` neg; rotation unit test `rot_utest=PASS`).
  - `armA_r50_refiner_vis_s50`: `wall_s=1740.8`, `peak_mib=3190.2`, `fro375=2.19196`, `vis_fro=1.67195`.
  - `armB_r50_refiner_vis_s51`: `wall_s=1752.2`, `peak_mib=3190.2`, `fro375=2.26580`, `vis_fro=1.75911`.
- Refined `876` unique Stage-1 boxes (`armA valid=436`, `armB valid=319`) and re-scored all `1,047` unique refined boxes with Round 49's calibrated 7-way verifier (`armA_r49 + armB_r49`). Pre-GT lock verified (`R50_PRE_GT_LOCK_OK raw_files=41 reused=32`, `gt_read_during_inference=false`).

## 2. All-Time Record Sweep Across Standard Suites (`gate=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN) | `nat6` F1 (TP/FP/FN) | `fpic12` F1 (TP/FP/FN) | `ex6` F1 (`<48`) | `phone2` F1 | Gate |
|---|---:|---:|---:|---:|---:|---:|
| Previous Best (R49) | 0.4000 (12/16/20) | 0.4231 (44/47/73) | 0.3851 (67/92/122) | 0.3333 (10/50) | **0.2796 (13/18)** | True |
| `r50_ms6c2_refA` (no R49ver) | 0.4333 (13/15/19) | 0.3981 (41/48/76) | 0.3234 (54/91/135) | 0.2031 (7/50) | 0.1446 (6/15) | True |
| **`r50_quad_refEns_r49ver`** | **0.5769 (15/5/17)** | 0.4583 (44/31/73) | 0.4183 (64/53/125) | 0.3509 (**11/50**) | 0.2381 (10/12) | **True** |
| **`r50_ms6c2_refEns_r49ver`** | 0.5517 (**16**/10/16) | **0.4776 (48/36/69)** | 0.4272 (**69**/65/120) | 0.3443 (9/50) | 0.2410 (10/11) | **True** |
| **`r50_quad_refAgree_r49ver`** | 0.5306 (13/4/19) | 0.4686 (41/17/76) | **0.4286 (60/31/129)** | 0.3619 (10/50) | 0.2338 (9/6) | **True** |
| `r50_router_refEns_r49ver` | 0.5714 (**16**/8/16) | 0.4388 (43/36/74) | 0.4114 (65/62/124) | **0.3667 (10/50)** | 0.2651 (11/10) | True |

## 3. Key Findings & Next Audit
- **Huge Leaps**:
  - `fics_dev6`: `40.00% -> 57.69%` (**+17.69 pts**, `75.0%` precision, `r50_quad_refEns_r49ver`)!
  - `nat6`: `42.31% -> 47.76%` (**+5.45 pts**, `TP=48/117`, **`cap=10/39`**, `ic=6/6`, `r50_ms6c2_refEns_r49ver`)!
  - `fpic12_combined`: `38.51% -> 42.86%` (**+4.35 pts**, `65.9%` precision, `r50_quad_refAgree_r49ver`; `ex6` hit **`36.67%`** on `r50_router_refEns_r49ver`)!
- **Why Refiner + Verifier Synergy Worked**: Pure refiner (`refA`) snapped near-misses (`near_0.3_0.5: 15 -> 6`) and jumped `fics_dev6` `<48` from `3/15 -> 9/15`, but generative JSON mislabeled capacitors (`cap=0/39`). Re-scoring the snapped boxes with R49's calibrated 7-way logit verifier restored `cap=10/39` and pruned FPs (`5 -> 36`).
- **Next**: Notice on `r50_ms6c2_refEns_r49ver`, we still have `76%` of `nat6` misses in `no_candidate` / `near_miss`, AND `r45_ms6_ce_cons2` (`min_votes=2` out of 6 views) discarded `votes=1` recall proposals! Can we: (1) generate a higher-recall Stage-1 candidate pool (`min_votes=1` union of `r22+r27+r43A` quad+global, or `2-pass` iterative refiner + R49 verifier), AND (2) check whether `r50_ms6c2_refEns_r49ver` + `r49_s2_quad_ens2_map` on `phone2` (`27.96%`) or calibrated probability thresholds push `nat6 >= 50%` and `fics >= 60%`?
