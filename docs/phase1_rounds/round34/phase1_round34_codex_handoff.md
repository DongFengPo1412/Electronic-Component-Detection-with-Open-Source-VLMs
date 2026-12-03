# Phase 1 Round 34 Codex Handoff

## Scope & Protocol
- **Schedule**: `train_schedule_qwen3_r34_r22six_all6.json` (`128` updates, `256` micro-steps: exact R22 `64 fics_six + 64 fpic_six`, all-6-class `64 target` [`cap=12, res=12, ic=11, trans=11, diode=10, ind=8`], all-6-class `64 empty` [`trans=14, diode=12, ind=11, ic=11, cap=9, res=7`], strictly `"[]"` empty format, exact R22 cross-domain step pairing).
- **Training (`576` visual tokens, `r=16, alpha=32`, LLM Full-7)**:
  - `armA_r34_all6_ew10` (`ew=1.0`): `wall=423.234s, peak=5566.9 MiB, s96_fro=0.66847, s128_fro=0.70247`.
  - `armB_r34_all6_ew13` (`ew=1.3`): `wall=401.235s, peak=5566.9 MiB, s96_fro=0.66662, s128_fro=0.7003`.
- **Fast Merged Inference (`merge_and_unload()`, `ng24` @512)**: `~24s` per 512 tokens (~17× faster than unmerged WDDM spill).

## Verified 2-Suite Results (`phase1_round34_qwen3_scored.json`)

| Model | `fics_dev6` TP/FP/FN | `fics_dev6` F1 | `<48px` | `fics_dev6` abs_fp / dups | `nat6` TP/FP/FN | `nat6` F1 | `nat6` abs_fp / dups | `gate_pass` |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `bf16_base` | `5/69/27` | `9.43%` | `1/15` | `26 / 0` | `24/50/93` | `25.13%` | `62 / 0` | `False` |
| `r17_armB_step128` | `7/65/25` | `13.46%` | `5/15` | `1 / 8` | `27/52/90` | `27.55%` | `0 / 1` | `True` |
| `r28_armA_step128_ng24` | `8/48/24` | `18.18%` | `5/15` | `2 / 1` | `24/41/93` | `26.37%` | `0 / 2` | **`True`** |
| `r22_armA_step128_ng24` | `8/47/24` | `18.39%` | `5/15` | `4 / 1` | **`32/33/85`** | **`35.16%`** | `0 / 2` | `False` |
| `r27_armA_step128_ng24` | **`12/46/20`** | **`26.67%`** | **`9/15`** | `4 / 2` | `28/38/89` | `30.60%` | `0 / 6` | `False` |
| `armA_step128_ng24` (`ew=1.0`) | `5/54/27` | `10.99%` | `3/15` | `20 / 19` | `22/45/95` | `23.91%` | `29 / 2` | `False` |
| `armB_step128_ng24` (`ew=1.3`) | `5/55/27` | `10.87%` | `2/15` | `20 / 6` | `24/42/93` | `26.23%` | `29 / 1` | `False` |
| `armA_step96_ng24` | `6/50/26` | `13.64%` | `2/15` | `19 / 7` | `24/47/93` | `25.53%` | `29 / 0` | `False` |
| `armB_step96_ng24` | `6/48/26` | `13.95%` | `2/15` | `10 / 7` | `21/50/96` | `22.34%` | `29 / 1` | `False` |

## Key Findings
1. **Unifying `"[]"` & Cross-Domain Pairing Fixed Gradient Explosion**: `gn` dropped from `8.812` (R33) back to normal `0.547` (R34).
2. **`merge_and_unload()` Eliminated WDDM Spill**: 4-target inference completed in ~33m total (`~24s` per 512 tokens vs `~418s` unmerged).
3. **Underfit `fro=0.702` & `diode` Empty Deficit**: Because rare-class `target` samples are shorter, `step_128` reached only `fro=0.702` (below `0.73–0.75`), and `nat6` `absent__diode` (`pcb_32f_cc_12_w1` + `pcb_4f_cc_10_w1`) accounted for `28/29` absent FPs.

## Verification & Artifacts
- Pre-GT Lock: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round34-20261129\phase1_round34_pre_gt_lock.json` (`R34_PRE_GT_LOCK_OK raw_files=8 reused=11`)
- Scored JSON: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round34-20261129\phase1_round34_qwen3_scored.json` (`R34_SCORING_OK`)
- Workspace `git status --short`: clean (empty).
