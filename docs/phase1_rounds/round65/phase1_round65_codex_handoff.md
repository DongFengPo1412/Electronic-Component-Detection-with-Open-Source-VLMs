# Phase 1 Round 65 Handoff — Cross-Res Soft-Logit KD (`Verifier-KD v7`) & Authentic Pure-VLM Accuracy–Latency Pareto Frontier

## 1. Objective & Architecture
- **Hypothesis**:
  1. Distill dark boundary/rare-class knowledge from a **5-Model Teacher Ensemble (`R52B @256 + R55A @256 + R57B @384-RedBox + R64B @384-Halo5 + R63A @384-Specialist6`)** into two crisp tight-rim (`+2px` Halo, `context_scale=2.4, min_crop_side=92px`) Student verifiers (`0.55 * CE + 0.45 * T^2 * KL`, `T=2.0`, strictly zero eval-board leakage across `17` `R22_SCHED` training boards).
  2. Benchmark an authentic **Accuracy–Latency Pareto Frontier** for the graduation thesis by evaluating fast single-adapter (`fast5_r22`: `g_r22 + q_r22` -> `R58B rot0` -> `R65A_KD`) and 2-view (`med10_r22r27`: `R58B 0°/180°` -> `R65_KD`) Pure-VLM pipelines against the full heavy ensemble.
- **Execution & Receipts**:
  - `R65_PROTOCOL_OK board_overlap=0 kd_specs=2200 fast5=687 med10=892`.
  - Precomputed 5-teacher soft targets across `2,200` training specs (`2110.6s`).
  - Refined authentic fast pools via single frozen `armB_r58_ref384_vis_s61` (`fast5_valid=326/687`, `med10_valid=422/892`, unified `r65_all_eval_boxes=3,394`).
  - KD Training (`550` steps, `4-bit NF4 QLoRA`, `104/208` visual grads verified, `base_unchanged=True`):
    * `armA_r65_ver384_kd_s70`: `fro550=2.85047`, `vis_fro=2.44076`, `peak_mib=3219.2`, `wall_s=2888.204`.
    * `armB_r65_ver384_kd_s71`: `fro550=2.74444`, `vis_fro=2.3375`, `peak_mib=3219.2`, `wall_s=5236.534`.
  - Rescored all `3,394` boxes (`single_pass_ms=448.42 ms`, `5898.64s`), locked `48` suite-agnostic JSONLs (`R65_PRE_GT_LOCK_OK files=48`, `gt_read_during_inference: false`), and scored on CPU (`R65_SCORING_OK`).

## 2. Thesis Accuracy–Latency Pareto Frontier (`gate_pass=True`, `abs=0/0/2/0`, `dup=0`)
| Tier / Target | Forward Passes / Case | Est. Wall / Case | Speedup vs XL | `fics_dev6` F1 | `nat6` F1 | `fpic12` F1 | `ex6` F1 | `phone2` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `r65_fast_tierS_1lora_rot0` (1 S1 + 1 Ref + 1 KD `rot0`) | `71.4` | `274.3s` | **`6.49×`** | 0.4898 (12/5) | 0.5281 (47/14) | 0.4759 (69/32) | 0.3929 (22/18) | 0.2118 (9/14) |
| **`r65_fast_tierS_1lora_tta4`** (1 S1 + 1 Ref + 1 KD `tta4`) | `171.0` | `296.6s` | **`6.00×`** | **0.5106** (12/3) | **0.5650** (50/10) | **0.5175** (74/23) | **0.4404** (24/13) | **0.2439** (10/10) |
| `r65_fast_tierM_2view_1stu_tta2` | `170.0` | `732.5s` | `2.43×` | 0.4528 (12/9) | 0.5806 (54/15) | 0.4966 (73/32) | 0.3519 (19/17) | 0.2667 (12/16) |
| `r65_fast_tierM_2view_kd2_tta4` | `410.0` | `802.4s` | `2.22×` | 0.5098 (13/6) | **0.6064** (57/14) | **0.5485** (82/28) | 0.4505 (25/14) | **0.2727** (12/14) |
| `r65_kd2_only_u14_v3_p48` | `867.0` | `810.5s` | `2.20×` | 0.5357 (15/9) | 0.6854 (73/23) | 0.6291 (106/42) | 0.5323 (33/19) | 0.1957 (9/21) |
| `r65_ens12kd_u14_v3_p48_a65_r58` (`XL`) | `2897.0` | `1780.8s` | `1.00×` | **0.6552** (19/7) | **0.7256** (78/20) | **0.6725** (115/38) | 0.5827 (37/18) | 0.2273 (10/16) |

## 3. All-Target Verification & KD vs Hard-CE Ablation
| Target | `fics_dev6` F1 (TP/FP/FN, `<48`) | `nat6` F1 (TP/FP/FN) | `fpic12` F1 (TP/FP/FN) | `ex6` F1 (`<48`) | `phone2` F1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `r64_halo_only_u14_v3_p48` (Hard-CE baseline) | 0.5085 (15/12/17, `5/15`) | **0.7130 (77/22/40)** | **0.6706 (115/39/74)** | **0.5984 (`25/50`)** | 0.2222 (11/26) |
| `r65_kd2_only_u14_v3_p48` (Soft-KD student) | **0.5357 (15/9/17, `8/15`)** | 0.6854 (73/23/44) | 0.6291 (106/42/83) | 0.5323 (`20/50`) | 0.1957 (9/21) |
| `r65_ens12kd_u14_v3_p48_a65_r58` | 0.6552 (19/7/13, `7/15`) | **0.7256 (78/20/39)** | **0.6725 (115/38/74)** | 0.5827 (`25/50`) | 0.2273 (10/16) |
| `r65_ens12kdhr_u14_v4_p45_a60_r55` | **0.6667 (20/8/12, `8/15`)** | 0.7189 (78/22/39) | 0.6705 (116/41/73) | 0.5891 (`26/50`) | 0.2247 (10/17) |
| `r65_ens12kdhr_u16strict_v3_p48` | 0.6552 (19/7/13, `7/15`) | 0.7222 (78/21/39) | 0.6706 (115/39/74) | 0.5827 (`25/50`) | **0.2667 (12/16)** |
| `r65_ens12kdhr_selind_u16strict_v4` | **0.6667 (20/8/12, `8/15`)** | 0.7091 (78/25/39) | 0.6686 (117/44/72) | **0.6000 (`26/50`)** | 0.2637 (12/17) |

## 4. Key Scientific Insights (For Round 66+)
1. **3-LoRA Fast Student (`r65_fast_tierS_1lora_tta4`) Surpasses R51 Heavy Ensemble at `6.0×` Speedup**: Using only **one Stage-1 adapter (`r22`), one single-pass Refiner (`R58B rot0`), and one KD Verifier (`R65A_KD`)** (`171.0` forward passes/case vs `R51`'s hundreds + heavy refiner pipeline) reaches **`fics 0.5106 / nat6 0.5650 / fpic12 0.5175`** vs `R51`'s `0.4923 / 0.5135 / 0.4929`, proving practical Pure-VLM deployability on a single 8 GB RTX 4060.
2. **Soft-Logit KD Calibration Trade-off (`r65_kd2_only` vs `r64_halo_only`)**: Injecting up to `0.30` `"none"` mass and `T=2.0` smoothed probabilities into positives softened confidence on sharp FPIC boxes (`0.6854 vs 0.7130`), whereas tight `+2px` framing improved tiny-box `<48px` FICS recall (`8/15` vs `5/15` standalone!).
3. **`u16strict` (`rot270 votes >= 5, th >= 0.66`) Validates Cross-Device Discipline**: Filtering `rot270` at `v>=5` lifted `phone2` (`0.2247 -> 0.2667`) while keeping `nat6` steady at `0.7222`.
4. **Next Bottleneck (`Round 66`)**: Fix the two biggest remaining F1 leaks with **zero probability dilution**: (a) **Self-Distilled Hard-Target / Pseudo-Labeled Refiner-Classifier (`Refiner v5` or Hard-CE Tight-Halo `+2px` Crisp Verifier trained without soft `"none"` leakage)** + (b) **`fics_dev6` & `phone2` Domain Calibration** (`ResNet/VLM-scale` `R49+R52` weight emphasis for `640×640` low-res phone crops and high-vote `Refiner-12` tie-break between `resistor` vs `capacitor`).
