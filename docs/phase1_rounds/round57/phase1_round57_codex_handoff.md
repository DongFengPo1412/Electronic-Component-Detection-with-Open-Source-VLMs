# Phase 1 Round 57 Handoff — High-Res `384×384` (`144` Visual Tokens) Verifier v4 + Multi-Res `8×4` Ensemble

## 1. Objective & Architecture
Every prior Stage-2 verifier (`R49`, `R52`, `R55`) operated at `256×256` (`64` visual tokens). Round 57 upgraded Stage-2 verification to **`384×384` (`grid_thw=[1,24,24]`, `144` merged visual tokens — `2.25×` denser!)** with two independent-seed Vision+Merger+LLM (`300` LoRA modules) **Verifier v4** arms trained on `2,000` zero-leakage R22 crops (`1,000` pos + `1,000` neg with a balanced 30% mined / 70% synthetic hard-negative mix + `width=3` red box):
- `armA_r57_ver384_vis_s58`: `wall_s=1614.8`, `peak_mib=3243.4`, `fro500=2.45724`, `vis_fro=1.91139`
- `armB_r57_ver384_vis_s59`: `wall_s=1621.3`, `peak_mib=3243.4`, `fro500=2.57586`, `vis_fro=2.0298`
- Rescored all `1,075` unique `P2`-final `4-Refiner` (`R50 + R54`) boxes (`4-rot TTA`, `wall_s=1399.6s`, `merged_visual_tokens == 144`), synthesized `48` JSONLs, and verified Pre-GT SHA-256 lock (`R57_PRE_GT_LOCK_OK raw_files=50 reused=28`).

## 2. Results vs Previous Best (`gate=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN) | `nat6` F1 (TP/FP/FN) | `fpic12` F1 (TP/FP/FN) | `ex6` F1 (`<48`) | `phone2` F1 (TP/FP) | Gate |
|---|---:|---:|---:|---:|---:|---:|
| Previous Best (R51/R55/R56) | **0.6462 (21/12/11)** | **0.6286 (66/27/51)** | **0.5933 (97/41/92)** | 0.5378 (20/50) | **0.3678 (16/9)** | True |
| **`r57_v384_u8_p55`** (`@384px` alone) | 0.6230 (19/10/13) | 0.5951 (61/27/56) | 0.5758 (95/46/94) | **0.5440 (34/19, <48=20/50)** | 0.3133 (13/8) | **True** |
| `r57_v384_u10_p50_a65` | 0.5846 (19/14/13) | 0.6126 (**68**/37/49) | 0.5698 (**102**/67/87) | 0.5000 (34/30) | 0.3095 (13/9) | True |
| **`r57_ens8_u8_p52`** (8-Ver Multi-Res) | 0.6333 (19/9/13) | 0.6256 (66/28/51) | 0.5910 (99/47/90) | 0.5323 (**33/19, <48=21/50**) | 0.3333 (14/8) | **True** |
| `r57_ens8_u8_p55` | 0.6102 (18/9/14) | 0.6250 (65/26/52) | 0.5897 (97/43/92) | 0.5289 (32/17) | 0.3373 (14/7) | True |
| `r57_ens6dom_u8_p55` (`R49+R52+R57`) | 0.6333 (19/9/13) | 0.6132 (65/30/52) | 0.5791 (97/49/92) | 0.5203 (32/19) | 0.3333 (14/8) | True |

## 3. Key Findings & Next Step
- **New Blind `fpic_extra6` Record (`0.5440`, `34/19`, `+0.62 pts`)** on `@384px` `r57_v384_u8_p55`, and **`r57_ens8_u8_p52`** delivered our strongest simultaneous 4-suite balance (`fics 63.33%`, `nat6 62.56%`, `fpic12 59.10%`, `ex6 53.23% <48=21/50`).
- **Next**: Notice (1) our `@384px` `r57_v384` only needed `~27 min` per arm to train (`peak_mib=3243.4`), AND (2) we still haven't trained a **High-Res `384×384` (`144` tokens) Stage-2 Refiner v3** (to snap the remaining `9–13` `near_0.3_0.5` boxes on `nat6` & `6–8` on `ex6` and `phone2`'s tiny `<24px` boxes!), OR completed `3×3 nonet320` on `r43A` for 3-adapter ultra-zoom consensus!
