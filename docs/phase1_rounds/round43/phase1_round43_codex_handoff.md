# Phase 1 Round 43 Handoff — Independent-Seed Diversity + Unmerged `@768` Decode Headroom

## 1. Objective & Hypothesis
- **Goal**: Break the `512`-token truncation ceiling on dense `six_class` boards while pruning late-sequence FPs via independent-seed diversity (`seed=2027` & `seed=2028` with shuffled step order) + exact unmerged `PeftModel` `@768` `fastcons85` inference.
- **Hypothesis**: Giving `six_class` `max_new_tokens=768` recovers truncated TPs on dense boards, and multi-seed consensus (`cons2` / `cons3`) filters uncorrelated late-sequence FPs.

## 2. Training Summary (`r=16, alpha=32, peak_lr=1.5e-5, min_lr=3.0e-6, warmup=8`)
- **`armA_r43_s2027_ew15`** (`seed=2027`, `ew=1.5`, shuffled steps): `wall_s=376.95`, `peak_mib=4374.3`, `fro128=0.75453`, `base_quantized_weights_unchanged=True`.
- **`armB_r43_s2028_ew10`** (`seed=2028`, `ew=1.0`, shuffled steps): `wall_s=385.747`, `peak_mib=4373.6`, `fro128=0.75715`, `base_quantized_weights_unchanged=True`.
- Distinct initial adapter SHA-256 verified in `phase1_round43_pre_gt_lock.json` (`raw_files=14`, `reused=17`, `gt_read_during_inference=false`).

## 3. Track 1 Results (`fics_dev6` & `nat6`)
| Target | `fics_dev6` F1 (TP/FP/FN) | `<48` TP | `fics` abs | `nat6` F1 (TP/FP/FN) | `nat6` abs / dup | Gate |
|---|---:|---:|---:|---:|---:|---:|
| `r39_r22_unm_fastcons85` (@512) | 0.1860 (8/46/24) | 5/15 | 0 | 0.3556 (32/31/85) | 0 / 0 | True |
| `r39_r27_unm_fastcons85` (@512) | 0.2727 (12/44/20) | 9/15 | 0 | 0.3146 (28/33/89) | 0 / 0 | True |
| `r22_tok768_fc85` | 0.1698 (9/65/23) | 5/15 | 0 | 0.3431 (35/52/82) | 0 / 0 | True |
| `r27_tok768_fc85` | 0.2453 (13/61/19) | 9/15 | 0 | 0.3235 (33/54/84) | 0 / 0 | True |
| `armA_tok768_fc85` | 0.2075 (11/63/21) | 8/15 | 1 | 0.3037 (29/45/88) | 0 / 0 | True |
| `armB_tok768_fc85` | 0.1667 (10/78/22) | 6/15 | 0 | 0.1896 (20/74/97) | 0 / 0 | False |
| **`ens4_tok768_cons2`** | 0.2308 (12/60/20) | 8/15 | 0 | **0.4162 (36/20/81)** | 0 / 0 | **True** |
| **`ens4_tok768_cons3`** | **0.3143 (11/27/21)** | 7/15 | 0 | 0.3478 (28/16/89) | 0 / 0 | **True** |
| `ens2_r22_r27_tok768_cons2` | 0.1818 (7/38/25) | 4/15 | 0 | 0.3804 (31/15/86) | 0 / 0 | True |

## 4. Key Takeaways & Next Audit
- **All-Time Records Broken**:
  - `ens4_tok768_cons2` hit **`41.62%` `nat6` F1** (`36/20/81`, **64.3% precision**, `abs=0, dup=0`, `gate=True`) — **+6.06 pts** over R39's `35.56%`!
  - `ens4_tok768_cons3` hit **`31.43%` `fics_dev6` F1** (`11/27/21`, `<48=7/15`, `abs=0, dup=0`, `gate=True`) — **+4.16 pts** over R39's `27.27%`!
- **Next**: Verify `ens4_tok768_cons2` & `ens4_tok768_cons3` on the full 4-suite benchmark (`fpic_extra6` + `phone2`) and test whether adding `r35B128` (`tok768`) or replacing weaker `armB` (`ew=1.0` hurt precision/recall) with a 4th `ew=1.5` or `sem25` adapter pushes both `fics_dev6` and `nat6` higher.
