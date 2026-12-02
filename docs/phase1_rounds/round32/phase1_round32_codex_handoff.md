# Phase 1 Round 32 Codex Handoff

## Scope & Protocol
- **Track 1 (`1024`-Token Matched QLoRA Training on R22 `clean256_dense`, `ng24` @512)**:
  - `armA_r32_vis1024_ew10`: `merged_visual_tokens=1024`, `ew=1.0`, `wall=1379.01s, peak=6994.1 MiB, s96_fro=0.72277, s128_fro=0.7561`.
  - `armB_r32_vis1024_ew15`: `merged_visual_tokens=1024`, `ew=1.5` (`empty_weighted_count=64, pos_weighted_count=192`), `wall=1581.553s, peak=6994.1 MiB, s96_fro=0.72186, s128_fro=0.7548`.
  - Shared `init_adapter_sha256`, `base_quantized_weights_unchanged=True`.
- **Track 2 (Zero-Training `1024`-Token Controls, `ng24` @512)**:
  - `bf16_base_ng24_vis1024`, `r22_armA_step128_ng24_vis1024` (all `merged_visual_tokens == 1024` verified).

## Verified 2-Suite Results (`phase1_round32_qwen3_scored.json`)

| Model | `fics_dev6` TP/FP/FN | `fics_dev6` F1 | `<48px` | `fics_dev6` abs_fp / dups | `nat6` TP/FP/FN | `nat6` F1 | `nat6` abs_fp / dups | `gate_pass` |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `bf16_base` (`@576`) | `5/69/27` | `9.43%` | `1/15` | `26 / 0` | `24/50/93` | `25.13%` | `62 / 0` | `False` |
| `r17_armB_step128` (`@576`) | `7/65/25` | `13.46%` | `5/15` | `1 / 8` | `27/52/90` | `27.55%` | `0 / 1` | `True` |
| `r28_armA_step128_ng24` (`@576`) | `8/48/24` | `18.18%` | `5/15` | `2 / 1` | `24/41/93` | `26.37%` | `0 / 2` | **`True`** |
| `r22_armA_step128_ng24` (`@576`) | `8/47/24` | `18.39%` | `5/15` | `4 / 1` | **`32/33/85`** | **`35.16%`** | `0 / 2` | `False` |
| `r27_armA_step128_ng24` (`@576`) | **`12/46/20`** | **`26.67%`** | **`9/15`** | `4 / 2` | `28/38/89` | `30.60%` | `0 / 6` | `False` |
| `armA_step128_ng24` (`@1024, ew=1.0`) | `9/49/23` | `20.00%` | `3/15` | `4 / 0` | `22/47/95` | `23.66%` | `0 / 0` | `False` |
| `armB_step128_ng24` (`@1024, ew=1.5`) | `8/43/24` | `19.28%` | `3/15` | `4 / 4` | `23/54/94` | `23.71%` | `0 / 0` | `False` |
| `bf16_base_ng24_vis1024` (`@1024`) | `6/57/26` | `12.63%` | `2/15` | `8 / 17` | `17/58/100` | `17.71%` | `51 / 16` | `False` |
| `r22_armA_step128_ng24_vis1024` (`@1024`) | `7/44/25` | `16.87%` | `3/15` | `4 / 4` | `22/52/95` | `23.04%` | `0 / 22` | `False` |

## Key Findings
1. **`576` Visual Tokens Confirmed Optimal for `768×768` Crops**: Increasing `Qwen3-VL-2B` from `576` (`24×24`) to `1024` (`32×32`) visual tokens improved `fics_dev6` slightly (`9.43% -> 12.63%` zero-shot; `18.39% -> 20.00%` matched `ew=1.0`), but degraded `nat6` (`35.16% -> 23.66%`) and `<48px` (`5–9/15 -> 3/15`) at ~2.7× compute cost.

## Verification & Artifacts
- Pre-GT Lock: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round32-20261129\phase1_round32_pre_gt_lock.json` (`R32_PRE_GT_LOCK_OK raw_files=8 reused=11`)
- Scored JSON: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round32-20261129\phase1_round32_qwen3_scored.json` (`R32_SCORING_OK`)
- Workspace `git status --short`: clean (empty).
