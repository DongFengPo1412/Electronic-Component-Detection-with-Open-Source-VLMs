# Phase 1 Round 39 (`phase1_round39`) Handoff

## 1. Executive Summary — Root-Cause Discovery & Historic Breakthrough
Direct numerical inspection of `r27`'s `step_128` adapter revealed that calling `model.merge_and_unload()` in `bfloat16` (7-bit mantissa) destroyed **82.9%** of the low-norm LoRA update (`deltaW_fro ≈ 0.745`) and **completely zeroed 83.3%** of all `ΔW` entries (`float_bf16(W + BA) == W`).

Running **exact unmerged `PeftModel`** (`isinstance(model, PeftModel)`) with our `1.3×` **`fastcons85`** protocol (`six_class`: single-pass `0°` + `dedup_iou85`; single-class: `0°+180°` consensus `votes >= 2`):
1. **Bit-for-Bit Reproduction**: `r22_unm_ng24` reproduced `r22_armA_step128_ng24` (`18.39%` `fics` / `35.16%` `nat6`) and `r27_unm_ng24` reproduced `r27_armA_step128_ng24` (`26.67%` `fics` / `30.60%` `nat6`) **100% identically**.
2. **New All-Time `gate=True` FICS & `<48px` Champion — `r27_unm_fastcons85`**:
   - **`fics_dev6 F1 = 27.27%`** (`12/44/20`, **`<48 = 9/15`**, **`abs = 0`**, `present = 13.3%`) — **`+9.09` F1 points** over previous `gate=True` record (`r28` `18.18%`) and new overall all-time `fics_dev6` record!
   - **`nat6 F1 = 31.46%`** (`28/33/89`, **`abs = 0`**, **`dup = 0`**) — **`+5.09` F1 points** over `r28` (`26.37%`).
   - **`gate_pass = True`**.
3. **New All-Time `gate=True` `nat6` Champion — `r22_unm_fastcons85`**:
   - **`fics_dev6 F1 = 18.60%`** (`8/46/24`, `<48 = 5/15`, **`abs = 0`**).
   - **`nat6 F1 = 35.56%`** (`32/31/85`, **`abs = 0`**, **`dup = 0`**) — **`+8.01` F1 points** over previous `gate=True` `nat6` record (`r17` `27.55%`) and new overall all-time `nat6` record!
   - **`gate_pass = True`**.
4. **R35 `coord15 + trans25` (`r35B128_unm_fastcons85`) Vindicated (`gate=True`)**:
   - Unmerged evaluation revealed R35 Arm B actually hit **`fics_dev6 F1 = 22.45%`** (`11/55/21`, **`<48 = 8/15`**, **`abs = 0`**) and **`nat6 F1 = 30.51%`** (`27/33/90`, **`abs = 0`**, **`dup = 0`**, `present = 8.2%`), beating `r22` on FICS (`+4.06%`) and `r28` on BOTH suites (`+4.27% / +4.14%`)! Its true performance had been hidden by `bfloat16 merge_and_unload()` in R35.
5. **R38 `rot180_ga4` (`r38A96_unm`, `r38B96_unm`)**:
   - `180°`-rotation augmentation in training boosted `fics_dev6` (`18.75%`, `<48=7/15`, `abs=0`) at `step_96`, but diluted `nat6` (`19.19%`), confirming upright-canonical training (`r22`/`r27`/`r35B`) is stronger for `nat6`.

## 2. Verified Scoreboard (`phase1_round39_qwen3_scored.json`)

| Model | `fics_dev6` F1 (`TP/FP/FN`) | `<48` | `abs` | `pres F1` | `nat6` F1 (`TP/FP/FN`) | `abs` | `dups` | `pres F1` | Gate |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `bf16_base` | `9.43%` (`5/69/27`) | `1/15` | `26` | `12.8%` | `25.13%` (`24/50/93`) | `62` | `0` | `4.4%` | `False` |
| `r17_armB_step128` | `13.46%` (`7/65/25`) | `5/15` | `1` | `18.2%` | `27.55%` (`27/52/90`) | `0` | `1` | `6.1%` | `True` |
| `r28_armA_step128_ng24` | `18.18%` (`8/48/24`) | `5/15` | `2` | `9.8%` | `26.37%` (`24/41/93`) | `0` | `2` | `9.0%` | `True` |
| `r22_unm_ng24` | `18.39%` (`8/47/24`) | `5/15` | `4` | `14.3%` | `35.16%` (`32/33/85`) | `0` | `2` | `6.1%` | `False` |
| **`r22_unm_fastcons85`** | `18.60%` (`8/46/24`) | `5/15` | **`0`** | `8.3%` | **`35.56%`** (`32/31/85`) | **`0`** | **`0`** | `4.3%` | **`True`** |
| `r27_unm_ng24` | `26.67%` (`12/46/20`) | `9/15` | `4` | `13.1%` | `30.60%` (`28/38/89`) | `0` | `6` | `2.9%` | `False` |
| **`r27_unm_fastcons85`** | **`27.27%`** (`12/44/20`) | **`9/15`** | **`0`** | `13.3%` | `31.46%` (`28/33/89`) | **`0`** | **`0`** | `4.3%` | **`True`** |
| `r38A96_unm_ng24` | `18.18%` (`9/58/23`) | `7/15` | `2` | `16.3%` | `19.19%` (`19/62/98`) | `0` | `0` | `5.2%` | `False` |
| `r38A96_unm_fastcons85` | `18.75%` (`9/55/23`) | `7/15` | **`0`** | `6.9%` | `19.19%` (`19/62/98`) | **`0`** | **`0`** | `4.0%` | `False` |
| `r38B96_unm_ng24` | `17.02%` (`8/54/24`) | `4/15` | `1` | `19.1%` | `18.18%` (`17/53/100`) | `0` | `6` | `5.7%` | `False` |
| `r38B96_unm_fastcons85` | `17.98%` (`8/49/24`) | `4/15` | **`0`** | `6.9%` | `18.48%` (`17/50/100`) | **`0`** | **`0`** | `8.3%` | `False` |
| `r35B128_unm_ng24` | `22.45%` (`11/55/21`) | `8/15` | `4` | `18.2%` | `29.51%` (`27/39/90`) | `0` | `7` | `5.6%` | `False` |
| **`r35B128_unm_fastcons85`** | `22.45%` (`11/55/21`) | `8/15` | **`0`** | `0.0%` | `30.51%` (`27/33/90`) | **`0`** | **`0`** | `8.2%` | **`True`** |

## 3. Integrity & Lock Verification
- Pre-GT Lock (`phase1_round39_pre_gt_lock.json`): `R39_PRE_GT_LOCK_OK raw_files=20 reused=11`, `gt_read_during_inference: false`, `unmerged_peft_verified: true`, `merged_visual_tokens == 576`.
- Scorer: `R39_SCORING_OK`.
