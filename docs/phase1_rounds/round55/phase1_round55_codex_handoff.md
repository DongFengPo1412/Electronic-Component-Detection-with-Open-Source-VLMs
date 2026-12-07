# Phase 1 Round 55 Handoff — Self-Mined Hard-Negative Verifier v3 + `6-Ver × 4-Ref` Grand Fusion

## 1. Objective & Architecture
Auditing Round 54 showed R54 Refiner v2 snapped `32/32` (`fics`), `84/117` (`nat6`), `47/72` (`ex6`), and `38/62` (`phone2`) to `IoU >= 0.50`, but synthetic-only verifiers (`R49`, `R52`) left `27` `bg_fp` + `18` `near_0.25_0.5` on `nat6`.

In Round 55, we:
1. **Mined Real Hard Negatives on 48 R22 Training Tiles** (`board_overlap=0`, `r22` `@768` -> `r54 armA` Refiner v2): `pos=153, hard_nm=88, hard_bg=357` (`wall_s=5288.6s`).
2. **Trained Two Vision+Merger+LLM (`300` modules) Verifier v3 Arms** on `2,200` crops (`1,100` pos + `1,100` neg including `491` real mined boxes + RGB channel gain, soft-focus, & 50% JPEG aug applied before the red box):
   - `armA_r55_ver3_vis_s56`: `wall_s=5504.2`, `peak_mib=3126.4`, `fro550=2.90651`, `vis_fro=2.4607`
   - `armB_r55_ver3_vis_s57`: `wall_s=5782.2`, `peak_mib=3126.4`, `fro550=2.88433`, `vis_fro=2.44179`
3. Rescored all `1,919` unique `union10` (`R50 + R54` `P1/P2` + `orig`) boxes (`4-rot TTA`, `wall_s=7338.3s`), synthesized `48` JSONLs (`R55_APPLY_STAGE2_OK files=48`), and verified Pre-GT SHA-256 lock (`R55_PRE_GT_LOCK_OK raw_files=50 reused=24`).

## 2. All-Time Record Sweep (`gate=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN) | `nat6` F1 (TP/FP/FN) | `fpic12` F1 (TP/FP/FN) | `ex6` F1 (`<48`) | `phone2` F1 (TP/FP) | Gate |
|---|---:|---:|---:|---:|---:|---:|
| Previous Best (R51/R54) | **0.6452 (20/10/12)** | 0.5963 (65/36/52) | 0.5647 (96/55/93) | 0.5120 (20/50) | **0.3678 (16/9)** | True |
| `r55_ver3_u10_p2_asym70` (v3 only) | 0.4800 (12/6/20) | 0.6114 (59/17/58) | 0.5686 (87/30/102) | 0.4956 (16/50) | 0.1918 (7/4) | True |
| **`r55_ens6_u10_p2_asym70`** | 0.6207 (18/8/14) | **0.6286 (66/27/51)** | 0.5886 (**98**/46/91) | 0.5203 (20/50) | 0.3133 (13/8) | **True** |
| **`r55_ens6_u8_p2_p55`** | 0.6207 (18/8/14) | 0.6250 (65/26/52) | **0.5933 (97/41/92)** | **0.5378 (20/50)** | 0.3133 (13/8) | **True** |
| `r55_ens6_u10_wbf_asym70` | 0.6316 (18/7/14) | 0.6047 (65/33/52) | 0.5782 (98/52/91) | 0.5323 (**21/50**) | 0.3133 (13/8) | True |

## 3. Key Findings & Next Step
- **>62.8% `nat6`, >59.3% `fpic12`, >53.7% Blind `ex6`**: Self-mined real hard negatives cut `nat6` `near_0.3_0.5` from `15 -> 6` (`ver3`) / `9` (`ens6`) and raised `nat6` precision to **71.0%** (`66/27`), `fpic12` to **70.3%** (`97/41`), and `cap` to **`21/39`**!
- **Next**: Notice `r55_ver3` over-rejected `fics_dev6` & `phone2` (`12/6` & `7/4`), pulling `ens6` slightly below R54's `64.52%` `fics` / `34.88%` `phone2`! A **4-Model / Domain-Aware Verifier Ensemble (`R49 + R52` for `fics`/`phone2` or `0.40*R49 + 0.40*R52 + 0.20*R55` + `fb60` fallback)** + **Multi-Context (`1.8×` + `2.5×`) Dual-Scale Verification** for tiny `<32px` components is a super clean next target.
