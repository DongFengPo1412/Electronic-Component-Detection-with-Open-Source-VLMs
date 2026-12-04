# Phase 1 Round 45 Handoff — Unmerged `2×2` Quad-Tile Zoom (`448->768`) + Multi-Scale Pure-CE Consensus

## 1. Objective & Scope
- Evaluated exact unmerged `PeftModel` `2×2` overlapping Quad-Tile Zoom (`1.71×` zoom, `vis_tok=576`) across all 4 suites (`fics_dev6`, `nat6`, `fpic_extra6`, `phone2`) for the 3 pure-CE champions (`r22`, `r27`, `r43A`), and fused them with R43/R44 global `@768` predictions via multi-adapter & multi-scale consensus (`ens3_quad448_cons2`, `ms6_ce_cons2/3/4`, `ms_scale_router`).
- Pre-GT SHA-256 lock verified (`R45_PRE_GT_LOCK_OK raw_files=44 reused=24`, `gt_read_during_inference=false`, `unmerged_peft_verified=true`).

## 2. Track 1 (`fics_dev6` & `nat6`) Results
| Target | `fics_dev6` F1 (TP/FP/FN) | `<48` TP | `fics` abs | `nat6` F1 (TP/FP/FN) | `nat6` abs / dup | Gate |
|---|---:|---:|---:|---:|---:|---:|
| `r44_ens3_ce_tok768_cons2` (ref) | 0.2391 (11/49/21) | 7/15 | 0 | 0.4118 (35/18/82) | 0 / 0 | True |
| `r22_unm_quad448` | 0.1732 (11/84/21) | 5/15 | 0 | 0.2746 (39/128/78) | 0 / 0 | True |
| `r27_unm_quad448` | 0.2182 (12/66/20) | 4/15 | 0 | 0.2605 (34/110/83) | 0 / 0 | True |
| `r43A_unm_quad448` | 0.1667 (9/67/23) | 2/15 | 1 | 0.2463 (33/118/84) | 0 / 0 | False |
| `ens3_quad448_cons2` | 0.1982 (11/68/21) | 4/15 | 0 | 0.2992 (38/99/79) | 0 / 0 | True |
| `ms6_ce_cons2` | 0.2013 (**15**/102/17) | 6/15 | 0 | 0.3094 (41/107/76) | 0 / 0 | True |
| `ms6_ce_cons3` | 0.2553 (12/50/20) | 5/15 | 0 | 0.3211 (35/66/82) | 0 / 0 | True |
| `ms6_ce_cons4` | 0.2667 (8/20/24) | 4/15 | 0 | 0.3727 (30/14/87) | 0 / 0 | True |
| `ms_scale_router` | 0.1940 (13/89/19) | 6/15 | 0 | 0.3307 (**42**/95/75) | 0 / 0 | True |

## 3. Complete 4-Suite Benchmark (`fpic12_combined`, `fpic_extra6`, `phone2`)
| Target | `fpic12_combined` F1 (TP/FP/FN) | `ex6` F1 (TP/FP) | `ex6 <48` | `phone2` F1 (TP/FP) | `phone2` abs | Gate |
|---|---:|---:|---:|---:|---:|---:|
| `r44_ens3_ce_tok768_cons2` (ref) | 0.2637 (41/81/148) | 0.0851 (6/63) | 0/50 | 0.0000 (0/19) | 0 | True |
| `r22_unm_quad448` | 0.2259 (55/243/134) | **0.1576 (16/115)** | **10/50** | 0.2044 (14/61) | 0 | True |
| `ens3_quad448_cons2` | 0.2262 (51/211/138) | 0.1320 (13/112) | 7/50 | **0.2131 (13/47)** | **0** | **True** |
| `ms6_ce_cons3` | 0.2448 (47/148/142) | 0.1446 (12/82) | 5/50 | 0.1782 (9/30) | 0 | True |
| **`ms6_ce_cons4`** | **0.2745 (35/31/154)** | 0.1064 (5/17) | 1/50 | 0.0000 (0/2) | 0 | **True** |
| `ms_scale_router` | 0.2263 (**56**/250/133) | 0.1162 (14/155) | 7/50 | 0.1774 (11/51) | 0 | True |

## 4. Key Breakthroughs & Next Audit
- **New `fpic12_combined` All-Time Record (`ms6_ce_cons4`)**: **`27.45%`** (`35/31/154`, **53.0% precision**, `abs=2, dup=0, gate=True`), **+1.08 pts** over R44's `26.37%`.
- **Breakthrough on `phone2` (`0.00% -> 21.31%`) & `fpic_extra6` `<48px` (`0/50 -> 10/50`)**: `ens3_quad448_cons2` hit **`21.31%` on `phone2`** (`13/47`, `abs=0, gate=True`), proving that `0.00%` on `phone2` in Rounds 40–44 was purely a global-resolution bottleneck! On `fpic_extra6`, `r22_unm_quad448` jumped from `0/50` to **`10/50` `<48px` TP** (`15.76%` F1).
- **All-Time Recall Records**: `ms6_ce_cons2` hit `fics_dev6 TP=15/32`, `ms_scale_router` hit `nat6 TP=42/117` and `fpic12 TP=56/189`.
- **Next**: Train 2 more strong pure-CE `ew=1.5` seeds (`r46`) so we have a 5-member pure-CE global `@768` ensemble, AND test sharper multi-scale gating (only accept `quad448` boxes when `max(w,h) < 48px` AND `ens3_quad448_cons2` agrees, or `ms6` with `phone2`-specific quad routing) to keep `phone2 21%` + `ex6 15%` without `quad448` FPs diluting `nat6`!
