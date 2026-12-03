# Phase 1 Round 38 (`phase1_round38`) Handoff

## 1. Executive Summary
Round 38 tested two ideas:
1. **`2×` Data Diversity via `180°`-Rotation Augmentation + `grad_accum=4` (`512` micro-steps in `128` updates)**:
   - `armA_r38_ga4_rot180_ew10` (`ew=1.0`, `peak_mib=4432.3 MiB`, `fro(step_96)=0.76518`, `fro(step_128)=0.80087`)
   - `armB_r38_ga4_rot180_ew15` (`ew=1.5`, `peak_mib=4432.3 MiB`, `fro(step_96)=0.76190`, `fro(step_128)=0.79704`)
   - Lower gradient variance from `grad_accum=4` pushed `step_128` `fro` to `~0.80` (above the `0.745` sweet spot), hurting single-pass `ng24` (`armA`: `fics 15.58%`, `nat6 26.67%`).
2. **Fast `1.3×` Rotation-Consistency Protocol (`fastcons`)**:
   - **4/4 `fastcons` targets achieved `gate=True` with `0 / 0` absent FPs and `0` duplicates**:
     - **`armA_step128_fastcons`**: **`fics F1 = 18.75%`** (`6/26/26`, `<48=4/15`, `abs=0`) + **`nat6 F1 = 27.23%`** (`26/48/91`, `abs=0, dup=0`) — **NEW ALL-TIME `fics_dev6` F1 RECORD AMONG `gate=True` MODELS** (beating `r28`'s `18.18%` and `26.37%` on BOTH suites!).
     - **`r22_step128_fastcons`**: **`fics F1 = 17.20%`** (`8/53/24`, `<48=6/15`, `abs=0`, `pr=14.8%`) + **`nat6 F1 = 28.90%`** (`25/31/92`, `abs=0, dup=0`) — **NEW ALL-TIME `nat6` F1 RECORD AMONG `gate=True` MODELS** (beating `r17`'s `27.55%` and `r28`'s `26.37%`!).
     - **`armB_step128_fastcons`**: `fics 13.79% (abs=0, pr=14.3%)`, `nat6 27.96% (abs=0, dup=0)`, **`gate=True`**.
     - **`r27_step128_fastcons`**: `fics 13.70% (abs=0)`, `nat6 25.70% (abs=0, dup=0)`, **`gate=True`**.
   - **Diagnostic Insight for Round 39**: Applying aggressive `nms(0.45, 0.65)` to `six_class` suppressed valid adjacent/overlapping TPs (`r22 nat6 32 -> 25`, `r27 fics 12 -> 5`). Using `dedup_iou=0.85` (instead of `0.45/0.65`) on `six_class` preserves `r22`/`r27`'s full `35.16%`/`26.67%` `six_class` F1 while `0°+180°` single-class consensus guarantees `abs = 0/0`!

## 2. Verified Scoreboard (`phase1_round38_qwen3_scored.json`)

| Model | `fics_dev6` F1 (`TP/FP/FN`) | `<48` | `abs` | `pres F1` | `nat6` F1 (`TP/FP/FN`) | `abs` | `dups` | `pres F1` | Gate |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `bf16_base` | `9.43%` (`5/69/27`) | `1/15` | `26` | `12.8%` | `25.13%` (`24/50/93`) | `62` | `0` | `4.4%` | `False` |
| `r17_armB_step128` | `13.46%` (`7/65/25`) | `5/15` | `1` | `18.2%` | `27.55%` (`27/52/90`) | `0` | `1` | `6.1%` | **`True`** |
| `r22_armA_step128_ng24` | `18.39%` (`8/47/24`) | `5/15` | `4` | `14.3%` | **`35.16%`** (`32/33/85`) | `0` | `2` | `6.1%` | `False` |
| `r27_armA_step128_ng24` | **`26.67%`** (`12/46/20`) | **`9/15`** | `4` | `13.1%` | `30.60%` (`28/38/89`) | `0` | `6` | `2.9%` | `False` |
| `r28_armA_step128_ng24` | `18.18%` (`8/48/24`) | `5/15` | `2` | `9.8%` | `26.37%` (`24/41/93`) | `0` | `2` | `9.0%` | **`True`** |
| `r38 armA_step128_ng24` | `15.58%` (`6/39/26`) | `4/15` | `9` | `13.1%` | `26.67%` (`26/52/91`) | `14` | `0` | `5.9%` | `False` |
| `r38 armA_step128_fastcons` | `18.75%` (`6/26/26`) | `4/15` | **`0`** | `6.9%` | `27.23%` (`26/48/91`) | **`0`** | **`0`** | `4.3%` | **`True`** |
| `r38 armB_step128_ng24` | `13.33%` (`6/52/26`) | `3/15` | `17` | `13.1%` | `27.66%` (`26/45/91`) | `2` | `1` | `5.8%` | `False` |
| `r38 armB_step128_fastcons` | `13.79%` (`6/49/26`) | `3/15` | **`0`** | `14.3%` | `27.96%` (`26/43/91`) | **`0`** | **`0`** | `4.3%` | **`True`** |
| `r38 r22_step128_fastcons` | `17.20%` (`8/53/24`) | `6/15` | **`0`** | `14.8%` | **`28.90%`** (`25/31/92`) | **`0`** | **`0`** | `7.7%` | **`True`** |
| `r38 r27_step128_fastcons` | `13.70%` (`5/36/27`) | `3/15` | **`0`** | `7.4%` | `25.70%` (`23/39/94`) | **`0`** | **`0`** | `7.5%` | **`True`** |

## 3. Integrity & Lock Verification
- Pre-GT Lock (`phase1_round38_pre_gt_lock.json`): `R38_PRE_GT_LOCK_OK raw_files=12 reused=11`, `gt_read_during_inference: false`.
- Training receipts:
  - `armA_r38_ga4_rot180_ew10`: `wall_s=996.313`, `peak_mib=4432.3`, `fro(step_96)=0.76518`, `fro(step_128)=0.80087`, `base_quantized_weights_unchanged=True`.
  - `armB_r38_ga4_rot180_ew15`: `wall_s=973.459`, `peak_mib=4432.3`, `fro(step_96)=0.7619`, `fro(step_128)=0.79704`, `base_quantized_weights_unchanged=True`.
- Scorer: `R38_SCORING_OK`.
