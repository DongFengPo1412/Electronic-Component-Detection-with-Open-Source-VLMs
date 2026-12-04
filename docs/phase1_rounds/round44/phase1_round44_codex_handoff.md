# Phase 1 Round 44 Handoff — Multi-Objective 6-Adapter `@768` Consensus + 4-Suite Benchmark

## 1. Objective & Scope
- Evaluated 3 additional loss-diverse adapters (`r35B128`, `r41B`, `r42A`) at exact unmerged `PeftModel` `@768` `fastcons85` on Track 1 (`fics_dev6`, `nat6`), and ran complete 4-suite (`fpic_extra6`, `phone2` -> `fpic12_combined`) verification on 5 `@768` singles and 3 `@768` ensembles (`ens3_ce_tok768_cons2`, `ens5_div_tok768_cons2`, `ens5_div_tok768_cons3`).
- Pre-GT SHA-256 lock verified (`R44_PRE_GT_LOCK_OK raw_files=32 reused=30`, `gt_read_during_inference=false`, `unmerged_peft_verified=true`).

## 2. Track 1 (`fics_dev6` & `nat6`) Results
| Target | `fics_dev6` F1 (TP/FP/FN) | `<48` TP | `fics` abs | `nat6` F1 (TP/FP/FN) | `nat6` abs / dup | Gate |
|---|---:|---:|---:|---:|---:|---:|
| `r43_ens4_tok768_cons2` (ref) | 0.2308 (12/60/20) | 8/15 | 0 | **0.4162 (36/20/81)** | 0 / 0 | True |
| `r43_ens4_tok768_cons3` (ref) | **0.3143 (11/27/21)** | 7/15 | 0 | 0.3478 (28/16/89) | 0 / 0 | True |
| `r35B128_tok768_fc85` | 0.1705 (11/86/21) | 8/15 | 0 | 0.2985 (30/54/87) | 0 / 0 | True |
| `r41B_tok768_fc85` | 0.1942 (10/61/22) | 6/15 | 0 | 0.2500 (25/58/92) | 0 / 0 | False |
| `r42A_tok768_fc85` | 0.1684 (8/55/24) | 4/15 | 0 | 0.2857 (29/57/88) | 0 / 0 | True |
| `ens3_ce_tok768_cons2` | 0.2391 (11/49/21) | 7/15 | 0 | 0.4118 (35/18/82) | 0 / 0 | True |
| `ens5_div_tok768_cons2` | 0.2330 (12/59/20) | 8/15 | 0 | 0.3810 (36/36/81) | 0 / 0 | True |
| `ens5_div_tok768_cons3` | 0.2444 (11/47/21) | 7/15 | 0 | 0.3713 (31/19/86) | 0 / 0 | True |
| `ens6_div_tok768_cons3` | 0.2366 (11/50/21) | 7/15 | 0 | 0.3953 (34/21/83) | 0 / 0 | True |

## 3. Complete 4-Suite Benchmark (`fpic12_combined` & `phone2`)
| Target | `fpic12_combined` F1 (TP/FP/FN) | `fpic12` abs / dup | `phone2` F1 (TP/FP/FN) | `phone2` abs | Gate |
|---|---:|---:|---:|---:|---:|
| `r22_unm_fastcons85` (@512) | 0.2420 (38/87/151) | 2 / 0 | 0.0000 (0/27/62) | 0 | True |
| `ens3_unm_cons2` (@512) | 0.2297 (34/73/155) | 2 / 0 | 0.0000 (0/18/62) | 0 | True |
| **`ens3_ce_tok768_cons2`** | **0.2637 (41/81/148)** | **2 / 0** | 0.0000 (0/19/62) | **0** | **True** |
| `ens5_div_tok768_cons2` | 0.2428 (42/115/147) | 5 / 0 | 0.0000 (0/40/62) | 0 | True |
| `ens5_div_tok768_cons3` | 0.2410 (37/81/152) | 2 / 0 | 0.0000 (0/19/62) | 0 | True |
| `r43A_tok768_fc85` | 0.2077 (35/113/154) | 6 / 0 | 0.0202 (1/36/61) | 0 | True |

## 4. Key Takeaways & Next Audit
- **New `fpic12_combined` All-Time Record**: `ens3_ce_tok768_cons2` (`r22+r27+r43A` pure-CE @768, `votes>=2`) hit **`26.37%` `fpic12_combined` F1** (`41/81/148`, `abs=2`, `dup=0`, `gate=True`), **+2.17 pts** over R40's `24.20%`, while holding `41.18%` on `nat6` (`35/18/82`, `66.0%` precision) and `23.91%` on `fics_dev6`.
- **Pure-CE (`r22`, `r27`, `r43A`) > Token-Weighted (`r35B128`, `r41B`, `r42A`) at `@768`**: Every pure-CE member scored `>30%` on `nat6` (`34.31% / 32.35% / 30.37%`), whereas the weighted arms scored `29.85% / 25.00% / 28.57%` and diluted consensus.
- **Next**: Train 1–2 more strong independent-seed pure-CE `ew=1.5` adapters (matching `r27`/`r43A`) to build a **4- or 5-member pure-CE `@768` ensemble** (`ens4_ce` / `ens5_ce`) and push BOTH `fics_dev6 >= 32%`, `nat6 >= 42%`, and `fpic12_combined >= 27%` simultaneously.
