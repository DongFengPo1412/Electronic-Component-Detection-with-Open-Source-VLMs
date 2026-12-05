# Phase 1 Round 47 Handoff — Unmerged Liberation of Pre-R39 Schedule-Diverse Adapters + In-Distribution `0°+180°` Dual-Scan

## 1. Objective & Scope
- Evaluated 4 pre-R39 schedule-diverse checkpoints (`r38A`, `r38B` `rot180 ga4`; `r28A` `ew125`; `r23` `clean320`) with exact unmerged `PeftModel` `@768` `fastcons85` on Track 1 (`fics_dev6`, `nat6`), plus in-distribution `0°+180°` `six_class` dual-scan on `r38A`/`r38B` and 8 schedule-diverse ensembles.
- Pre-GT SHA-256 lock verified (`R47_PRE_GT_LOCK_OK raw_files=32 reused=23`, `gt_read_during_inference=false`, `unmerged_peft_verified=true`).

## 2. Track 1 (`fics_dev6` & `nat6`) Results
| Target | `fics_dev6` F1 (TP/FP/FN) | `<48` TP | `fics` abs | `nat6` F1 (TP/FP/FN) | `nat6` abs / dup | Gate |
|---|---:|---:|---:|---:|---:|---:|
| `r43_ens4_tok768_cons2` (ref) | 0.2308 (12/60/20) | 8/15 | 0 | **0.4162 (36/20/81)** | 0 / 0 | True |
| `r43_ens4_tok768_cons3` (ref) | **0.3143 (11/27/21)** | 7/15 | 0 | 0.3478 (28/16/89) | 0 / 0 | True |
| `r38A_tok768_fc85` | 0.2034 (12/74/20) | 8/15 | 0 | 0.2772 (28/57/89) | 0 / 0 | True |
| `r38B_tok768_fc85` | 0.1455 (8/70/24) | 5/15 | 0 | 0.1659 (18/82/99) | 0 / 0 | False |
| `r28A_tok768_fc85` | 0.1569 (8/62/24) | 5/15 | 0 | 0.2775 (29/63/88) | 0 / 0 | True |
| `r23_tok768_fc85` | 0.1308 (7/68/25) | 4/15 | 0 | 0.2587 (26/58/91) | 0 / 0 | True |
| `r38A_tok768_rotcons2` | 0.0000 (0/7/32) | 0/15 | 0 | 0.2953 (22/10/95) | 0 / 0 | False |
| `r38_rot4v_cons2` | 0.1429 (7/59/25) | 3/15 | 0 | 0.3146 (28/33/89) | 0 / 0 | True |
| **`ens4_upright_div_cons2`** | 0.1649 (8/57/24) | 4/15 | 0 | **0.4000 (35/23/82)** | 0 / 0 | **True** |
| `ens6_grand_cons3` | 0.2174 (10/50/22) | 6/15 | 0 | 0.3911 (35/27/82) | 0 / 0 | True |
| `ens7_grand_rot_cons3` | 0.2105 (10/53/22) | 6/15 | 0 | 0.3867 (35/29/82) | 0 / 0 | True |

## 3. Key Takeaways & Next Audit
- **R22 Dense 256-Sample Schedule Dominance Confirmed**: Every R22-schedule pure-CE adapter (`r22 34.31%`, `r27 32.35%`, `r43A 30.37%`, `r46A 30.93%` on `nat6`) outperformed the non-R22 schedules (`r28A 27.75%`, `r38A 27.72%`, `r23 25.87%`, `r38B 16.59%`).
- **`ens4_upright_div_cons2` (`gate=True`)** hit **`40.00%` `nat6` F1** (`35/23/82`, `abs=0, dup=0`), confirming cross-schedule ensembling still reaches `40%`, though R22-schedule ensembles (`r43_ens4_tok768_cons2` `41.62%` / `cons3` `31.43%` FICS) remain higher.
- **Next**: Pivot from inference-only ensembling to **attacking the root training-data bottleneck**: why is `nat6` capped around ~41%, `fics_dev6` around ~31%, and `fpic_extra6` around ~15%? Inspect per-class FN/FP (`capacitor` recall `4/39` on `nat6`, `diode`/`inductor`/`transistor` `0/11` on `nat6`, `bg_lt_0.1` FPs) and design a targeted Phase 1 training/data-recipe experiment for Round 48!
