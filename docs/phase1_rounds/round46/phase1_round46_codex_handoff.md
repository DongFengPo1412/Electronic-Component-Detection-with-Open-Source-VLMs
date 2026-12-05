# Phase 1 Round 46 Handoff — 5-Seed Pure-CE `ew=1.5` Expansion + 8-View Multi-Scale Consensus

## 1. Objective & Scope
- Trained 2 new independent-seed pure-CE `ew=1.5` adapters (`armA_r46_s2029_ew15` seed=2029, `armB_r46_s2030_ew15` seed=2030) on R22's schedule with shuffled steps, evaluated both at exact unmerged `PeftModel` `@768` `fastcons85` across all 4 suites, and built 5-seed global (`ens5_ce_tok768_cons{2,3,4}`), 8-view multi-scale (`ms8_ce_cons{4,5}`), and resolution-aware unified (`unified_res_cons4`, `unified_res_ce3_q3`) ensembles.
- Pre-GT SHA-256 lock verified (`R46_PRE_GT_LOCK_OK raw_files=36 reused=32`, `gt_read_during_inference=false`, `unmerged_peft_verified=true`).

## 2. Training Summary (`r=16, alpha=32, peak_lr=1.5e-5, min_lr=3.0e-6, warmup=8`)
- `armA_r46_s2029_ew15` (`seed=2029`): `wall_s=508.505`, `peak_mib=4374.2`, `fro128=0.75882`, `base_quantized_weights_unchanged=True`.
- `armB_r46_s2030_ew15` (`seed=2030`): `wall_s=507.883`, `peak_mib=4373.6`, `fro128=0.74466`, `base_quantized_weights_unchanged=True`.

## 3. Track 1 & 4-Suite Benchmark Results
| Target | `fics_dev6` F1 (TP/FP/FN) | `nat6` F1 (TP/FP/FN) | `fpic12` F1 (TP/FP/FN) | `ex6` F1 (`<48`) | `phone2` F1 (TP/FP) | Gate |
|---|---:|---:|---:|---:|---:|---:|
| `r45_ms6_ce_cons4` (ref) | 0.2667 (8/20/24) | 0.3727 (30/14/87) | **0.2745 (35/31/154)** | 0.1064 (1/50) | 0.0000 (0/2) | True |
| `r45_ens3_quad448_cons2` (ref) | 0.1982 (11/68/21) | 0.2992 (38/99/79) | 0.2262 (51/211/138) | 0.1320 (7/50) | **0.2131 (13/47)** | True |
| `r46A_tok768_fc85` | 0.1770 (10/71/22) | 0.3093 (30/47/87) | 0.1923 (35/140/154) | 0.0588 (0/50) | 0.0000 (0/44) | True |
| `r46B_tok768_fc85` | 0.1308 (7/68/25) | 0.2732 (25/41/92) | 0.1802 (30/114/159) | 0.0667 (0/50) | 0.0000 (0/45) | True |
| `ens5_ce_tok768_cons2` | 0.2353 (12/58/20) | 0.3846 (35/30/82) | 0.2412 (41/110/148) | 0.0759 (0/50) | 0.0000 (0/40) | True |
| `ens5_ce_tok768_cons3` | **0.2716 (11/38/21)** | 0.3713 (31/19/86) | 0.2387 (37/84/152) | 0.0839 (0/50) | 0.0000 (0/10) | True |
| **`ms8_ce_cons4`** | 0.2703 (10/32/22) | **0.3832 (32/18/85)** | 0.2708 (39/60/150) | 0.1157 (2/50) | 0.0000 (0/7) | **True** |
| `unified_res_ce3_q3` | 0.2449 (12/54/20) | 0.3598 (34/38/83) | 0.2391 (44/135/145) | 0.1117 (3/50) | 0.1400 (7/31) | True |

## 4. Key Takeaways & Next Audit
- **`ms8_ce_cons4` (`gate=True`)** is the most balanced multi-suite model yet (`fics 27.03%`, `nat6 38.32%`, `fpic12 27.08%`, `abs=0/0/4/0`, `dup=0`).
- **Diagnostic on `unified_res_cons4` (`phone2 0/7`) vs `unified_res_ce3_q3` (`phone2 7/31 = 14.00%`)**: One `phone2` board likely has `max(W,H) <= 1024` so the `> 1024` threshold didn't trigger `ens3_quad448_cons2` on both `phone2` boards! Next audit should inspect `phone2` pixel dimensions and why `r43_ens4_tok768_cons3` (`31.43%` FICS) and `r45_ms6_ce_cons4` (`27.45%` FPIC12) still lead individual suites.
