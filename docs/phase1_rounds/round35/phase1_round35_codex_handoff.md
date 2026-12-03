# Phase 1 Round 35 (`phase1_round35`) Handoff

## 1. Executive Summary
Round 35 tested three targeted hypotheses on **R22's exact untouched `clean256_dense` schedule** (`128` updates, `256` micro-steps, `576` visual tokens, `r=16, alpha=32`, `merge_and_unload()` fast inference):
1. **`armA_r35_ew10_trans25`** (`empty_transistor_weight=2.5`, `empty_other_weight=1.0`, `coord_digit_weight=1.0`, `fro=0.74257`, `peak_mib=5566.9 MiB`):
   - **Result**: Skewing ONLY the 11 `transistor` empties to `2.5×` while leaving the other 53 empties at `1.0×` hurt `fics_dev6` (`10.87%`, `abs=5`) and `nat6` (`28.73%`, `abs=14` via `absent__diode`). Selective empty-class upweighting without raising `empty_other_weight` destabilizes `diode` refusal.
2. **`armB_r35_coord15_trans25`** (`coord_digit_weight=1.5` on `19,799` coordinate-digit tokens inside `bbox_2d: [...]`, `empty_other_weight=1.3`, `empty_transistor_weight=2.5`, `fro=0.77079`, `peak_mib=4372.9 MiB`):
   - **Result**: Preserved **`nat6 abs=0`** (`dup=3`, `26.67%`), matched `r28`'s `fics_dev6` (`17.98%`, `8 TP`, `<48=4/15`, `present F1=14.29%`), and cut `fics_dev6 abs` from `4 -> 3` (missing `gate=True` by 1 `absent__transistor` box). Note: `sel_logits` extraction avoided materializing full-sequence fp32 logits, cutting peak training VRAM by **~1.2 GB** (`5566.9 -> 4372.9 MiB`). However, `coord15` + `empty=1.3/2.5` raised `fro` to `0.77079` (slightly past the `0.745` sweet spot; `step_96` is `0.73469`).
3. **Zero-training `no_repeat_ngram_size=18` controls (`r27_armA_step128_ng18`, `r22_armA_step128_ng18`)**:
   - **Result**: **Decisively worse**. An 18-token n-gram collides with normal JSON object prefixes (`"label": "..."},\n\t{"bbox_2d": [`), truncating valid boxes and breaking `nat6` `absent__diode` (`0 -> 14` on R27, `0 -> 4` on R22), cutting F1 roughly in half (`26.67% -> 11.76%` on R27, `35.16% -> 18.42%` on R22). **`ng=24` remains strictly optimal.**

## 2. Verified Scoreboard (`phase1_round35_qwen3_scored.json`)
Gate criteria (`eval_track1`): `fics <48 > 1`, `fics F1 > 9.43%`, `fics abs <= 2`, `nat6 F1 >= 25.13%`, `nat6 abs <= 2`, `nat6 dups <= 5`.

| Model | `fics_dev6` F1 (`TP/FP/FN`) | `fics <48` | `fics abs` | `fics near(0.3-0.5)` | `nat6` F1 (`TP/FP/FN`) | `nat6 abs` | `nat6 dups` | `nat6 near(0.3-0.5)` | Gate |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `bf16_base` | `9.43%` (`5/69/27`) | `1/15` | `26` | `8` | `25.13%` (`24/50/93`) | `62` | `0` | `7` | `False` |
| `r17_armB_step128` | `13.46%` (`7/65/25`) | `5/15` | `1` | `9` | `27.55%` (`27/52/90`) | `0` | `1` | `10` | **`True`** |
| `r22_armA_step128_ng24` | `18.39%` (`8/47/24`) | `5/15` | `4` | `7` | **`35.16%`** (`32/33/85`) | `0` | `2` | `6` | `False` |
| `r27_armA_step128_ng24` | **`26.67%`** (`12/46/20`) | **`9/15`** | `4` | `6` | `30.60%` (`28/38/89`) | `0` | `6` | `9` | `False` |
| `r28_armA_step128_ng24` | `18.18%` (`8/48/24`) | `5/15` | `2` | `4` | `26.37%` (`24/41/93`) | `0` | `2` | `7` | **`True`** |
| `r35 armA_step128_ng24` | `10.87%` (`5/55/27`) | `3/15` | `5` | `5` | `28.73%` (`26/38/91`) | `14` | `3` | `11` | `False` |
| `r35 armB_step128_ng24` | `17.98%` (`8/49/24`) | `4/15` | `3` | `5` | `26.67%` (`24/39/93`) | `0` | `3` | `10` | `False` |
| `r35 r27_step128_ng18` | `11.76%` (`4/32/28`) | `3/15` | `4` | `4` | `21.69%` (`18/31/99`) | `14` | `3` | `10` | `False` |
| `r35 r22_step128_ng18` | `9.09%` (`3/31/29`) | `2/15` | `4` | `3` | `18.42%` (`14/21/103`) | `4` | `1` | `8` | `False` |

## 3. Integrity & Resource Checks
- Pre-GT Lock (`phase1_round35_pre_gt_lock.json`): `R35_PRE_GT_LOCK_OK raw_files=8 reused=11`, `gt_read_during_inference: false`.
- Training receipts:
  - `armA_r35_ew10_trans25`: `wall_s=398.6`, `peak_mib=5566.9`, `fro(step_96)=0.70969`, `fro(step_128)=0.74257`, `base_quantized_weights_unchanged=True`.
  - `armB_r35_coord15_trans25`: `wall_s=402.238`, `peak_mib=4372.9`, `coord_tok=19799`, `fro(step_96)=0.73469`, `fro(step_128)=0.77079`, `base_quantized_weights_unchanged=True`.
- Merged inference (`merge_and_unload()`): ~24s per 512-token sample across all 4 targets.
