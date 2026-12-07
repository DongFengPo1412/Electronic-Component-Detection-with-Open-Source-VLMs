# Phase 1 Round 53 Handoff — Pure-VLM `3×3` Nine-Tile `2.4×` Ultra-Zoom (`320->768`) + Incremental Stage-2

## 1. Objective & Pipeline
To surface the tiny `<36px` components missing from `union8`, Round 53 ran **exact unmerged `3×3` Nine-Tile Ultra-Zoom (`320×320 -> 768×768`, `2.40×` zoom on `768×768` / `2.88×` on `640×640` `phone2`)** with our two top pure-CE Stage-1 recall champions (`r22` and `r27`, `180` tiles each):
- `infer_nonet r22`: `180` tiles, `585` boxes (`wall_s=8660.2s`, `t_vis=576`)
- `infer_nonet r27`: `180` tiles, `592` boxes (`wall_s=4915.4s`, `t_vis=576`)
- `build_z_candidates`: clustered per-adapter & cross-adapter (`IoU=0.50`) and deduplicated against R51 `union8` (`max_IoU < 0.55`), yielding **`323` net-new proposals** (`fics=55, nat6=92, ex6=103, phone2=73`; `z_votes={2: 176, 1: 147}`).
- Ran R50 Refiner (`P1 + P2`) + all 4 frozen verifiers (`R49 + R52`, `4-rot TTA`) on the `347` unique `z_new` boxes (`wall_s=1157.9s`), merged with cached R51/R52 `union8` Stage-2 results (`48` JSONLs), and verified Pre-GT SHA-256 lock (`R53_PRE_GT_LOCK_OK raw_files=62 reused=32`, `gt_read_during_inference=false`).

## 2. Results vs Round 52 (`gate=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 (TP/FP/FN) | `nat6` F1 (TP/FP/FN) | `fpic12` F1 (TP/FP/FN) | `ex6` F1 (`<48`) | `phone2` F1 (TP/FP) | Gate |
|---|---:|---:|---:|---:|---:|---:|
| R52 Best (`ens4_p1_rot0` / `ens4w` / `ens4`) | 0.6032 (19/12/13) | **0.5700 (57/26/60)** | **0.5419 (84/37/105)** | **0.5045 (16/50)** | 0.3571 (15/7) | True |
| **`r53_u10_ens4_p1_rot0`** | **0.6061 (20/14/12)** | 0.4569 (53/62/64) | 0.4357 (83/109/106) | 0.4027 (**18/50**) | 0.3297 (15/14) | **True** |
| `r53_u10_ens4_p2_tta4` | 0.5538 (18/15/14) | 0.5398 (**61**/48/56) | 0.4892 (**91**/92/98) | 0.4110 (17/50) | 0.3146 (14/13) | True |
| `r53_u10_ens4w_p2_tta4_p55` | 0.5818 (16/7/16) | 0.5686 (58/29/59) | 0.5333 (88/53/101) | 0.4762 (**18/50**) | 0.3373 (14/7) | True |
| `r53_u10_ens4_p2_tta4_p60` | 0.5283 (14/7/18) | 0.5657 (56/25/61) | 0.5367 (84/40/105) | 0.4870 (16/50) | 0.3038 (12/5) | True |
| `r53_u10_r49_p2_tta4` | 0.4923 (16/17/16) | 0.5198 (59/51/58) | 0.4865 (90/91/99) | 0.4336 (**18/50**) | 0.3636 (16/10) | True |

## 3. Key Findings & Next Step
- **New `fics_dev6` Record (`0.6061`, `TP=20/32`)** and **All-Time Recall Records**: `nat6 TP=61/117` (`cap=19/39, res=37/61`), `fpic12 TP=91/189`, `ex6 <48=18/50`!
- **Precision-Recall Tradeoff on `z_new`**: Because `z_new` boxes are unseen by `union8`, accepting them at the same `P>=0.55` threshold adds `+4–5` TPs alongside `+13` FPs on `fpic12`. Requiring higher confidence specifically on `z_new` (`P_z >= 0.72` while keeping `P_u8 >= 0.55`), plus **Stage-2 Refiner v2** trained with `nonet320` hard crops or **multi-scale `2×` crop context** for tiny `<36px` components, is the cleanest next lever.
