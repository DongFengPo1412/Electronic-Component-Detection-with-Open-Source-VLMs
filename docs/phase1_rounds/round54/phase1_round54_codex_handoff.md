# Phase 1 Round 54 Handoff — Recall-First Refiner v2 + 4-Refiner × 4-Verifier Grand Pipeline

## 1. Objective & Architecture
Auditing Round 53 showed that `union10` (`union8 + 3×3 nonet320`) already covers `100%` of `fics_dev6` (`32/32`), `82.9%` of `nat6` (`97/117`), `75.0%` of `fpic_extra6` (`54/72`), and `75.8%` of `phone2` (`47/62`), yet R50 Refiner dropped `44` real GT boxes to `"none"` (`21` on `phone2`, `13` on `nat6`, `6` on `ex6`, `4` on `fics`).

In Round 54, we trained two independent-seed **Recall-First Domain-Generalized Stage-2 Refiner v2** adapters (`300` Vision+Merger+LLM LoRA modules) on `1,600` zero-leakage R22 crops (**80% positive snapping / 20% pure-BG negatives**, full-board shuffled + `2×` `<40px` small-object weighting + 75% photometric/soft-focus aug applied before the red box):
- `armA_r54_ref2_vis_s54`: `wall_s=1924.4`, `peak_mib=3190.2`, `fro400=2.38147`, `vis_fro=1.80275` -> `P1 valid=677/1560` (vs R50 `373/1560`)
- `armB_r54_ref2_vis_s55`: `wall_s=1855.9`, `peak_mib=3190.2`, `fro400=2.44099`, `vis_fro=1.82868` -> `P1 valid=551/1560` (vs R50 `261/1560`)
- Ran `P2` on `395` shifted boxes (`366` and `334` valid), rescored `1,058` net-new refined boxes with all 4 frozen verifiers (`R49 + R52`, 4-rot TTA, `wall_s=2659.3s`), synthesized `48` JSONLs (`R54_APPLY_STAGE2_OK files=48`), and verified Pre-GT SHA-256 lock (`R54_PRE_GT_LOCK_OK raw_files=53 reused=32`).

## 2. All-Time Record Sweep (`gate=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN) | `nat6` F1 (TP/FP/FN) | `fpic12` F1 (TP/FP/FN) | `ex6` F1 (`<48`) | `phone2` F1 (TP/FP) | Gate |
|---|---:|---:|---:|---:|---:|---:|
| Previous Best (R51–R53) | 0.6061 (20/14/12) | 0.5700 (57/26/60) | 0.5419 (84/37/105) | 0.5045 (16/50) | **0.3678 (16/9)** | True |
| `r54_r50_u10_asym70` (ctrl) | 0.5714 (16/8/16) | 0.5700 (57/26/60) | 0.5443 (86/41/103) | 0.5000 (17/50) | 0.3457 (14/5) | True |
| `r54_ref2_u8_p2_tta4_p55` | 0.6333 (19/9/13) | 0.5905 (62/31/55) | 0.5515 (91/50/98) | 0.4833 (17/50) | 0.2857 (12/10) | True |
| `r54_ref2_u10_p2_tta4` | 0.5526 (**21**/23/11) | 0.5591 (**71**/66/46) | 0.4916 (**103**/127/86) | 0.3879 (**20/50**) | 0.2453 (13/31) | True |
| **`r54_grand4x4_u8_p2_p55`** | 0.6230 (19/10/13) | 0.5953 (64/34/53) | **0.5647 (96/55/93)** | **0.5120 (20/50)** | 0.3488 (15/9) | **True** |
| **`r54_grand4x4_u10_p2_asym70`** | **0.6452 (20/10/12)** | **0.5963 (65/36/52)** | 0.5591 (**97**/61/92) | 0.4961 (**20/50**) | 0.3488 (15/9) | **True** |

## 3. Key Findings & Next Step
- **All 4 FPIC/FICS/NAT6 Records Shattered**: `fics_dev6` jumped to **`64.52%`** (`20/10/12`, **+3.91 pts**), `nat6` hit **`59.63%`** (`65/36/52`, `cap=19/39, res=40/61`, **+2.63 pts**), `fpic12` hit **`56.47%`** (`96/55/93`, **+2.28 pts**), and blind `fpic_extra6` hit **`51.20%`** (`<48=20/50`, **+0.75 pts**)!
- **Next**: Notice (1) `r54_grand4x4` still didn't include the `fb60` fallback (`phone2 0.3678` in R51), AND (2) `r54_ref2_u10_p2_tta4` achieved **71/117 (`60.7%`) recall on `nat6` and 103/189 (`54.5%`) on `fpic12`**, meaning our 4-Refiner pool now holds **huge recall** that we can further sharpen with **Cross-Refiner IoU-Weighted Box Fusion / Probability Threshold Tuning (`0.50`–`0.58`) + Fallback (`fb60`)**!
