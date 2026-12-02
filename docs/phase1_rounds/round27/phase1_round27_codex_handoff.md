# Phase 1 Round 27 Codex Handoff

## Scope & Protocol
- **Track 1 (`empty_loss_weight` A/B on exact R22 schedule)**:
  - Schedule: `C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json` (`128` updates, `256` micro-steps: `128 six + 64 target + 64 empty`, `pcb_2` purged).
  - `armA_r27_ew15`: `empty_loss_weight=1.5` (`empty_weighted_count=64`, `pos_weighted_count=192`), `wall=423.53s`, `peak=5971.4 MiB`, `s96_fro=0.71139`, `s128_fro=0.74474`.
  - `armB_r27_ew20`: `empty_loss_weight=2.0` (`empty_weighted_count=64`, `pos_weighted_count=192`), `wall=421.734s`, `peak=5971.4 MiB`, `s96_fro=0.71066`, `s128_fro=0.74336`.
  - Shared `init_adapter_sha256`, `base_quantized_weights_unchanged=True`.
- **Track 2 (`r22_armA_step96_ng24`)**:
  - Frozen R22 `step_96` adapter (`fro=0.71315`) evaluated with `no_repeat_ngram_size=24`.

## Verified Results (`phase1_round27_qwen3_scored.json`)

| Model | `fics_dev6` TP/FP/FN | `fics_dev6` F1 | `<48px` | `fics_dev6` abs_fp / dups | `nat6` TP/FP/FN | `nat6` F1 | `nat6` abs_fp / dups | `gate_pass` |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `bf16_base` | `5/69/27` | `9.43%` | `1/15` | `26 / 0` | `24/50/93` | `25.13%` | `62 / 0` | `False` |
| `r17_armB_step128` | `7/65/25` | `13.46%` | `5/15` | `1 / 8` | `27/52/90` | `27.55%` | `0 / 1` | `True` |
| `r22_armA_step128` | `8/53/24` | `17.20%` | `5/15` | `4 / 6` | `32/43/85` | `33.33%` | `0 / 31` | `False` |
| `r22_armA_step128_ng24` | `8/47/24` | `18.39%` | `5/15` | `4 / 1` | `32/33/85` | **`35.16%`** | `0 / 2` | `False` |
| `armA_step128` (`ew=1.5`) | `12/53/20` | `24.74%` | `9/15` | `4 / 24` | `28/43/89` | `29.79%` | `0 / 25` | `False` |
| **`armA_step128_ng24` (`ew=1.5 + ng24`)** | **`12/46/20`** | **`26.67%`** | **`9/15`** | `4 / 2` | `28/38/89` | `30.60%` | `0 / 6` | `False` |
| `armB_step128` (`ew=2.0`) | `6/55/26` | `12.90%` | `4/15` | `4 / 16` | `23/51/94` | `24.08%` | `0 / 28` | `False` |
| `armB_step128_ng24` (`ew=2.0 + ng24`) | `7/54/25` | `15.05%` | `4/15` | `4 / 0` | `23/41/94` | `25.41%` | `0 / 1` | `False` |
| `r22_armA_step96_ng24` | `7/52/25` | `15.38%` | `3/15` | `2 / 7` | `26/44/91` | `27.81%` | `0 / 3` | **`True`** |

## Key Findings
1. **`ew=1.5 + ng24` (`armA_step128_ng24`) set an all-time `fics_dev6` record**: `12/46/20` (**`F1=26.67%`**, **`<48px=9/15`** vs `r22_armA_step128_ng24` `18.39%` / `5/15`), while `nat6` stayed strong at `30.60%` (`abs_fp=0`, `dups=6`).
2. **`ew=2.0` over-regularized**: `armB_step128_ng24` collapsed both suites (`15.05%` / `25.41%`) and still had `abs_fp=4` on `fics_dev6`.
3. **`r22_armA_step96_ng24` achieved `gate_pass=True`**: `fics_dev6` `15.38%` (`abs_fp=2`), `nat6` `27.81%` (`abs_fp=0`).

## Verification & Artifacts
- Pre-GT Lock: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round27-20261129\phase1_round27_pre_gt_lock.json` (`R27_PRE_GT_LOCK_OK raw_files=10 reused=9`)
- Scored JSON: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round27-20261129\phase1_round27_qwen3_scored.json` (`R27_SCORING_OK`)
- Workspace `git status --short`: clean (empty).
