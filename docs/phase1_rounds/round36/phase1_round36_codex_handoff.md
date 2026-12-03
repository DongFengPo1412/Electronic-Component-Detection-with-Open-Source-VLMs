# Phase 1 Round 36 (`phase1_round36`) Handoff

## 1. Executive Summary
Round 36 evaluated **100% Pure-VLM Coarse-to-Fine Multi-Scale Quad-Tile Inference (`Global 768 + 2×2 Zoom + WBF/NMS`)** on our top frozen merged checkpoints (`r28`, `r22`, `r27`) plus a single-pass check of `r35_armB_step96_ng24` (`fro=0.73469`).

### Key Breakthroughs
1. **All-Time Recall Records on BOTH Suites (Zero Retraining, Pure `Qwen3-VL-2B`)**:
   - `r27_quad512_wbf`: **`fics_dev6 TP = 15/32` (`46.9%` recall, ALL-TIME RECORD)** vs `12/32` single-pass (`capacitor 2 -> 5`, `ic 0/2 -> 2/2`), `fics_dev6 present F1 = 17.1%` (up from `13.1%`), `nat6 present F1 = 11.4%` (`4×` up from `2.9%`), `nat6 abs=0, dup=0`.
   - `r28_quad448_wbf`: **`nat6 TP = 39/117` (`33.3%` recall, ALL-TIME RECORD)** vs `24/117` single-pass (`+62.5%` TP: `resistor 18 -> 29`, `capacitor 3 -> 5`, `ic 3 -> 4`, `diode 0 -> 1`), lifting `nat6 F1` (`26.37% -> 26.90%`) even with 134 FPs.
   - `r28_quad512_wbf`: Lifted `fics_dev6 F1` (`18.18% -> 19.64%`, `11 TP`, `<48=6/15`, `ic 2/2`), `nat6 abs=0, dup=0`, `nat6 present F1 = 11.0%`.
   - `r22_quad512_wbf`: Lifted `fics_dev6 TP` (`8 -> 12`, `<48=7/15`, `ic 2/2`), `nat6 present F1` (`6.1% -> 12.8%`, `>2×`), `nat6 abs=0, dup=0`.
   - **`fics_dev6 ic` hit `2/2` (`100%` recall)** on all four tiled targets (vs `0/2` single-pass), and **`nat6 dups` dropped to `0`** across all four tiled targets.
2. **Exact Remaining Precision/Absent Flaw Diagnosed**:
   - Keeping **all uncorroborated single-tile (`votes=1`) boxes** across 4 tiles inflated FPs `~3×` (`33–41 -> 109–134` on `nat6`, `46–48 -> 66–92` on `fics_dev6`), depressing `nat6 F1` on `quad512` (`35.16% -> 20.63%`) despite higher recall.
   - When `s29_dev_w2__absent__transistor` emitted `1` global FP, entering 4 tiles accumulated `7–9` single-tile boxes (`fics abs: 2–4 -> 11–12`).
   - Meanwhile, on `pcb_32f_cc_12_w1__absent__diode` (`g=14`), `quad512` tiles cleanly vetoed all `14 -> 0` FPs (`nat6 abs=0` on all three `quad512` targets!).
3. **`r35_armB_step96_ng24` (`fro=0.73469`)**:
   - `fics_dev6 17.07%` (`7/43/25`, `<48=3/15`, `abs=3`), `nat6 26.14%` (`23/36/94`, `abs=0`, `dup=5`), `gate=False` (still 1 `absent__transistor` box over gate).

## 2. Verified Scoreboard (`phase1_round36_qwen3_scored.json`)

| Model | `fics_dev6` F1 (`TP/FP/FN`) | `<48` | `abs` | `pres F1` | `nat6` F1 (`TP/FP/FN`) | `abs` | `dups` | `pres F1` | Gate |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `bf16_base` | `9.43%` (`5/69/27`) | `1/15` | `26` | `12.8%` | `25.13%` (`24/50/93`) | `62` | `0` | `4.4%` | `False` |
| `r17_armB_step128` | `13.46%` (`7/65/25`) | `5/15` | `1` | `18.2%` | `27.55%` (`27/52/90`) | `0` | `1` | `6.1%` | **`True`** |
| `r22_armA_step128_ng24` | `18.39%` (`8/47/24`) | `5/15` | `4` | `14.3%` | **`35.16%`** (`32/33/85`) | `0` | `2` | `6.1%` | `False` |
| `r27_armA_step128_ng24` | **`26.67%`** (`12/46/20`) | **`9/15`** | `4` | `13.1%` | `30.60%` (`28/38/89`) | `0` | `6` | `2.9%` | `False` |
| `r28_armA_step128_ng24` | `18.18%` (`8/48/24`) | `5/15` | `2` | `9.8%` | `26.37%` (`24/41/93`) | `0` | `2` | `9.0%` | **`True`** |
| `r36 r28_quad512_wbf` | `19.64%` (`11/69/21`) | `6/15` | `12` | `7.9%` | `20.07%` (`27/125/90`) | `0` | `0` | `11.0%` | `False` |
| `r36 r28_quad448_wbf` | `11.43%` (`6/67/26`) | `0/15` | `11` | `7.6%` | `26.90%` (**`39`**`/134/78`) | `4` | `0` | `7.2%` | `False` |
| `r36 r22_quad512_wbf` | `17.65%` (`12/92/20`) | `7/15` | `12` | `8.2%` | `20.63%` (`26/109/91`) | `0` | `0` | **`12.8%`** | `False` |
| `r36 r27_quad512_wbf` | `26.55%` (**`15`**`/66/17`) | `7/15` | `11` | `17.1%` | `20.66%` (`28/126/89`) | `0` | `0` | `11.4%` | `False` |
| `r36 r35_armB_step96_ng24` | `17.07%` (`7/43/25`) | `3/15` | `3` | `14.5%` | `26.14%` (`23/36/94`) | `0` | `5` | `5.6%` | `False` |

## 3. Integrity & Lock Verification
- Pre-GT Lock (`phase1_round36_pre_gt_lock.json`): `R36_PRE_GT_LOCK_OK raw_files=10 reused=11`, `gt_read_during_inference: false`, every forward pass verified `merged_visual_tokens == 576`.
- Scorer: `R36_SCORING_OK`.
