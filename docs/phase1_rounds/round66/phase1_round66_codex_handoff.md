# Phase 1 Round 66 Handoff — Teacher-Denoised Hard-CE Tight-Halo (`+2px`) Verifier v8 + Wide-Snap Fast Pareto Student v2 + Non-Overlapping `tta12` Supplement

## 1. Objective & Architecture
- **Hypothesis**:
  1. Auditing R65's 5-Teacher ensemble soft targets strictly on the `2,200` `R22_SCHED` training specs (`board_overlap=0`) revealed `132` noisy positive crops and `135` accidental-component `"none"` negatives. Purging those `267` corrupted specs, topping up with high-alignment GT boxes (`IoU >= 0.70`) and pure PCB/empty background (`IoU < 0.03`), and training **two Hard-Label Cross-Entropy Tight-Halo (`+2px`, `context_scale=2.4, min_crop_side=92px`) Verifier v8 arms** recovers crisp calibration on tight DSLR FICS components without `T=2.0` soft-probability dilution.
  2. Upgrading the fast `fast5_r22` (`5` Stage-1 passes/case) branch with **Wide-Snap Refiner v4 (`armA_r62_ref384v4_vis_s64`, `rot_k=0`)** + Denoised `R66A` pushes the **3-LoRA Fast Pareto Student** even higher across `nat6`, `fpic12`, `fpic_extra6`, and `phone2`.
  3. Supplementing `tta8` with non-overlapping `tta12 (v>=6, max_IoU < 0.35)` captures missed distinct neighbor boxes with zero cross-class duplicate FPs.
- **Execution & Receipts**:
  - `R66_PROTOCOL_OK board_overlap=0 purged=(132,135)` (`2,000` clean crops per arm: `1,120` pos / `880` neg).
  - `refine_fast5_widesnap`: `r62_valid=333/687`, `dual_valid=357/687`, expanded eval box pool to **`4,012`** unique boxes.
  - Denoised Hard-CE Training (`500` steps, `4-bit NF4 QLoRA`, `104/208` visual grads verified, `base_unchanged=True`):
    * `armA_r66_ver384_denoise_s72`: `loss=0.3454`, `fro500=2.61617`, `vis_fro=2.25846`, `peak_mib=3219.2`, `wall_s=4971.589`.
    * `armB_r66_ver384_denoise_s73`: `loss=0.2600`, `fro500=2.77087`, `vis_fro=2.35817`, `peak_mib=3219.2`, `wall_s=4994.628`.
  - Rescored all `4,012` boxes (`single_pass_ms=407.28 ms`, `12869.21s`), locked `48` JSONLs (`R66_PRE_GT_LOCK_OK files=48`, `gt_read_during_inference: false`), and scored on CPU (`R66_SCORING_OK`).

## 2. Verified Pareto Frontier & Full Scoring Results (`gate_pass=True`, `abs=0/0/2/0`, `dup=0`)
### Fast Pareto Tiers (`3-LoRA` vs `XL`)
| Target | Forward Passes / Case | Est. Wall / Case | Speedup vs XL | `fics_dev6` F1 | `nat6` F1 | `fpic12` F1 | `ex6` F1 (`<48`) | `phone2` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `r66_fast_tierS_r62rot0_den1_rot0` | `73.7` | `412.6s` | **`4.07×`** | 0.4688 (15/17) | 0.5641 (55/23) | 0.5206 (82/44) | 0.4500 (`17/50`) | **0.2921** (13/14) |
| **`r66_fast_tierS_r62rot0_den1_tta4`** | `176.8` | `442.8s` | **`3.79×`** | 0.5091 (14/9) | **0.5833 (56/19)** | **0.5355 (83/38)** | **0.4576 (`16/50`)** | 0.2667 (12/16) |
| `r66_fast_tierS2_dualref0_den1_tta2` | `142.4` | `483.5s` | `3.48×` | 0.4444 (12/10) | 0.5612 (55/24) | 0.5079 (80/46) | 0.4202 (`13/50`) | **0.2947** (14/19) |
| `r66_fast_tierM_med10_den2_tta4` | `456.0` | `803.6s` | `2.09×` | **0.5424 (16/11)** | 0.5657 (56/25) | 0.5157 (82/47) | 0.4333 (`12/50`) | 0.2857 (13/16) |

### Controlled Standalone Ablation (`R64 Halo5 Hard-CE` vs `R65 Tight2 Soft-KD` vs `R66 Tight2 Denoised Hard-CE`) & `12-Verifier-Den`
| Target | `fics_dev6` F1 (TP/FP/FN, `<48`) | `nat6` F1 (TP/FP/FN) | `fpic12` F1 (TP/FP/FN) | `ex6` F1 (`<48`) | `phone2` F1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `r64_halo_only_u14_v3_p48` (Halo5 Hard-CE) | 0.5085 (15/12/17, `5/15`) | **0.7130 (77/22/40)** | **0.6706 (115/39/74)** | **0.5984 (`25/50`)** | 0.2222 (11/26) |
| `r65_kd2_only_u14_v3_p48` (Tight2 Soft-KD) | 0.5357 (15/9/17, `8/15`) | 0.6854 (73/23/44) | 0.6291 (106/42/83) | 0.5323 (`20/50`) | 0.1957 (9/21) |
| **`r66_den2_only_u14_v3_p48`** (Tight2 Denoised Hard-CE) | **0.5902 (18/11/14, `8/15`)** | 0.6368 (71/35/46) | 0.5955 (106/61/83) | 0.5263 (`21/50`) | **0.2316 (11/22)** |
| **`r66_ens12den_u14_v3_p48_a65_r58`** | **0.6780 (20/7/12, `8/15`)** | 0.7163 (77/21/40) | 0.6667 (115/41/74) | 0.5846 (`26/50`) | 0.2299 (10/15) |
| `r66_ens12denhr_distinct12_u16strict_v3` | **0.6780 (20/7/12, `8/15`)** | **0.7189 (78/22/39)** | **0.6686 (116/42/73)** | **0.5846 (`26/50`)** | **0.2697 (12/15)** |

## 3. Key Findings & Takeaways for Round 67
1. **3-LoRA Fast Student Jumps Across Every Benchmark**: Swapping `R58B rot0` -> `R62A rot0` + `R66A` lifted `Tier-S` fast inference to **`nat6 0.5833`**, **`fpic12 0.5355`**, **`ex6 0.4576`**, and **`phone2 0.2947`** (`Tier-M` hit **`fics 0.5424`**).
2. **Teacher-Purged Negatives Helped DSLR (`+8.17 pts` FICS) While Removing Hard Near-Miss Negatives Hurt FPIC (`35 FP`)**: Purging `135` negatives where teachers split probability (`P_teach["none"] < 0.30`) removed hard near-miss negatives (`IoU 0.30..0.42`) and replaced them with easy pure `<0.03` background, boosting DSLR `fics_dev6` (`0.5085 -> 0.5902`) and ensemble FICS (`0.6552 -> 0.6780`), while reducing FPIC near-miss rejection (`22 -> 35 FP` standalone).
3. **Clear Prescription for Round 67**: Keep **denoised positives** + **synthetic near-miss (`0.22..0.40`) / half-box (`0.45..0.65×`) negatives** (verified against `<0.42` max GT IoU so ZERO real components enter as `"none"`!), AND solve the **remaining `fics_dev6` (`31/32` localized!) + `phone2` (`@256px` vs `@384px`) bottleneck** via **Prior-Safe Multi-View Voting + Cross-Scale `@256px + @384px` Fast/Full Ensemble + Pure-VLM GT-Free Demo Integration Readiness**!
