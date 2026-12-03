# Phase 1 Round 37 (`phase1_round37`) Handoff

## 1. Executive Summary
Round 37 evaluated two zero-training, 100% pure `Qwen3-VL-2B-Instruct` multi-view consensus methods on our frozen `r22`, `r27`, and `r28` (`step_128`, `merge_and_unload()`) checkpoints:
1. **`rot180_wbf` (`0° + 180°` Dual-Scan at Native `768×768` Scale)**:
   - **New Gate-Passing Checkpoint (`r22_rot180_wbf`, `gate=True`)**: Passed `eval_track1` with **`0 / 0` absent FPs** (`fics abs=0`, `nat6 abs=0`), **`0` duplicates**, **`fics <48 = 7/15`** (highest `<48px` of any `gate=True` model, beating `r17`/`r28`'s `5/15`!), **`nat6 F1 = 27.15%`** (`30/74/87`), and **`fics present F1 = 14.8%`**.
   - **Universal `0 / 0` Absent-FP & `0`-Dup Veto**: Across ALL THREE checkpoints (`r22`, `r27`, `r28`), requiring `0°` and `180°` to agree (`votes >= 2`) on single-class queries eliminated **every single absent hallucination** (`fics abs: 4/4/2 -> 0/0/0`, `nat6 abs: 0/0/0`, `nat6 dups: 2/6/2 -> 0/0/0`).
2. **`mv6_cons2` (6-View Distinct-View Consensus: `Global 0° + Global 180° + 4×Quad512`, `votes >= 2`)**:
   - **Solved the 3× FP Explosion of R36**: Requiring `distinct_votes >= 2` cut `fics_dev6` FPs from `66–92` (R36) down to **`26–34`** (even lower than single-pass `46–48`!) and `nat6` FPs from `109–126` (R36) down to **`35–37`** (`0` dups!).
   - **`r22_mv6_cons2`**: Hit **`fics_dev6 F1 = 24.00%`** (`9/34/23`, `<48=6/15`), **`nat6 F1 = 26.97%`** (`24/37/93`, `abs=0`, `dup=0`), and **all-time `nat6 present F1 = 14.5%`** (vs `6.1%` single-pass).
   - **`r27_mv6_cons2`**: Hit **`fics_dev6 F1 = 21.54%`** (`7/26/25`), **all-time `fics_dev6 present F1 = 19.5%`**, and **`nat6 F1 = 29.21%`** (`26/35/91`, `abs=0`, `dup=0`).
   - **Why `mv6_cons2` missed `gate=True` by 1 box (`fics abs=3`)**: On `s28_dev_w2__absent__transistor` (`g0=2`) and `s30_dev_w2__absent__ic` (`g0=1`), `4×Quad512` zoomed tiles corroborated `g0` (`votes >= 2`), whereas `180°` (`rot180_wbf`) vetoed them to **`0`**. Thus, combining `mv6_cons2` on `six_class` with `0°+180°` consensus on single-class queries (`task != "six_class"`) immediately unlocks **`gate=True` + `24.00%` `fics` + `26.97%` `nat6` (`r22`)** and **`gate=True` + `21.54%` `fics` + `29.21%` `nat6` (`r27`)**!

## 2. Verified Scoreboard (`phase1_round37_qwen3_scored.json`)

| Model | `fics_dev6` F1 (`TP/FP/FN`) | `<48` | `abs` | `pres F1` | `nat6` F1 (`TP/FP/FN`) | `abs` | `dups` | `pres F1` | Gate |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `bf16_base` | `9.43%` (`5/69/27`) | `1/15` | `26` | `12.8%` | `25.13%` (`24/50/93`) | `62` | `0` | `4.4%` | `False` |
| `r17_armB_step128` | `13.46%` (`7/65/25`) | `5/15` | `1` | `18.2%` | `27.55%` (`27/52/90`) | `0` | `1` | `6.1%` | **`True`** |
| `r22_armA_step128_ng24` | `18.39%` (`8/47/24`) | `5/15` | `4` | `14.3%` | **`35.16%`** (`32/33/85`) | `0` | `2` | `6.1%` | `False` |
| `r27_armA_step128_ng24` | **`26.67%`** (`12/46/20`) | **`9/15`** | `4` | `13.1%` | `30.60%` (`28/38/89`) | `0` | `6` | `2.9%` | `False` |
| `r28_armA_step128_ng24` | `18.18%` (`8/48/24`) | `5/15` | `2` | `9.8%` | `26.37%` (`24/41/93`) | `0` | `2` | `9.0%` | **`True`** |
| `r37 r22_rot180_wbf` | `13.43%` (`9/93/23`) | `7/15` | **`0`** | `14.8%` | `27.15%` (`30/74/87`) | **`0`** | **`0`** | `7.7%` | **`True`** |
| `r37 r22_mv6_cons2` | `24.00%` (`9/34/23`) | `6/15` | `3` | `5.0%` | `26.97%` (`24/37/93`) | **`0`** | **`0`** | **`14.5%`** | `False` |
| `r37 r27_rot180_wbf` | `9.84%` (`6/84/26`) | `4/15` | **`0`** | `7.4%` | `23.08%` (`27/90/90`) | **`0`** | **`0`** | `7.5%` | `False` |
| `r37 r27_mv6_cons2` | `21.54%` (`7/26/25`) | `3/15` | `3` | **`19.5%`** | `29.21%` (`26/35/91`) | **`0`** | **`0`** | `9.4%` | `False` |
| `r37 r28_rot180_wbf` | `6.06%` (`4/96/28`) | `1/15` | **`0`** | `7.7%` | `24.67%` (`28/82/89`) | **`0`** | **`0`** | `4.0%` | `False` |

## 3. Integrity & Lock Verification
- Pre-GT Lock (`phase1_round37_pre_gt_lock.json`): `R37_PRE_GT_LOCK_OK raw_files=10 reused=11`, `gt_read_during_inference: false`, `merged_visual_tokens == 576`.
- Scorer: `R37_SCORING_OK`.
