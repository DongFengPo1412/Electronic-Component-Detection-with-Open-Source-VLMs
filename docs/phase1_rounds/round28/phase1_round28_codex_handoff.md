# Phase 1 Round 28 Codex Handoff

## Scope & Protocol
- **Track 1 (Training, 128 updates, `ng24` @512)**:
  - `armA_r28_ew125`: R22 schedule (`train_schedule_qwen3_r22_clean256_dense.json`), `empty_loss_weight=1.25` (`empty_weighted_count=64`, `pos_weighted_count=192`), `wall=421.289s`, `peak=5971.4 MiB`, `s96_fro=0.71215`, `s128_fro=0.74493`.
  - `armB_r28_rebal_ew15`: R25 schedule (`train_schedule_qwen3_r25_rebal256.json`), `empty_loss_weight=1.5` (`empty_weighted_count=64`, `pos_weighted_count=192`), `wall=391.674s`, `peak=5971.4 MiB`, `s96_fro=0.72175`, `s128_fro=0.74922`.
  - Shared `init_adapter_sha256=68aef9ff25fa670b98b9f4f017de592e2408b3329d9bf113e1ae4ff19a210ed7`, `base_quantized_weights_unchanged=True`.
- **Track 2 (Zero-Training Frozen Checkpoints, `ng24`)**:
  - `r27_armA_step128_ng24_ext` (`fpic_extra6` + `phone2`) -> full 4-suite benchmark for `r27_armA_step128_ng24`.
  - `r27_armA_step96_ng24` (`fics_dev6` + `nat6`).
  - `r25_armB_step128_ng24` (`fics_dev6` + `nat6`).

## Verified 2-Suite Results (`phase1_round28_qwen3_scored.json` -> `track1_2suite`)

| Model | `fics_dev6` TP/FP/FN | `fics_dev6` F1 | `<48px` | `fics_dev6` abs_fp / dups | `nat6` TP/FP/FN | `nat6` F1 | `nat6` abs_fp / dups | `gate_pass` |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `bf16_base` | `5/69/27` | `9.43%` | `1/15` | `26 / 0` | `24/50/93` | `25.13%` | `62 / 0` | `False` |
| `r17_armB_step128` | `7/65/25` | `13.46%` | `5/15` | `1 / 8` | `27/52/90` | `27.55%` | `0 / 1` | `True` |
| `r22_armA_step96_ng24` | `7/52/25` | `15.38%` | `3/15` | `2 / 7` | `26/44/91` | `27.81%` | `0 / 3` | `True` |
| **`armA_step128_ng24` (`ew=1.25`)** | **`8/48/24`** | **`18.18%`** | **`5/15`** | **`2 / 1`** | `24/41/93` | `26.37%` | **`0 / 2`** | **`True`** |
| `armB_step128_ng24` (`rebal ew=1.5`) | `7/53/25` | `15.22%` | `4/15` | `3 / 12` | `24/47/93` | `25.53%` | `0 / 1` | `False` |
| `r22_armA_step128_ng24` (`ew=1.0`) | `8/47/24` | `18.39%` | `5/15` | `4 / 1` | **`32/33/85`** | **`35.16%`** | `0 / 2` | `False` |
| `r27_armA_step128_ng24` (`ew=1.5`) | **`12/46/20`** | **`26.67%`** | **`9/15`** | `4 / 2` | `28/38/89` | `30.60%` | `0 / 6` | `False` |
| `r27_armA_step96_ng24` | `10/52/22` | `21.28%` | `7/15` | `4 / 0` | `25/45/92` | `26.74%` | `0 / 12` | `False` |
| `r25_armB_step128_ng24` | `7/58/25` | `14.43%` | `4/15` | `3 / 5` | `28/42/89` | `29.95%` | `0 / 3` | `False` |

## Verified 4-Suite Benchmark (`suite4_benchmark`)
- `r22_armA_step128_ng24` (`ew=1.0`): `fics_dev6` `18.39%`, `nat6` **`35.16%`**, `fpic12_combined` **`23.97%` (`38/90/151`, `abs_fp=4`, `dups=3`)**, `phone2` `0.00%`.
- `r27_armA_step128_ng24` (`ew=1.5`): `fics_dev6` **`26.67%` (`<48px=9/15`)**, `nat6` `30.60%`, `fpic12_combined` `20.86%` (`34/103/155`, `abs_fp=15`, `dups=6`), `phone2` `0.00%`.
- `r17_armB_step128`: `fics_dev6` `13.46%`, `nat6` `27.55%`, `fpic12_combined` `19.53%` (`33/116/156`, `abs_fp=14`, `dups=24`), `phone2` `0.00%`.

## Verification & Artifacts
- Pre-GT Lock: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round28-20261129\phase1_round28_pre_gt_lock.json` (`R28_PRE_GT_LOCK_OK raw_files=10 reused=16`)
- Scored JSON: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round28-20261129\phase1_round28_qwen3_scored.json` (`R28_SCORING_OK`)
- Workspace `git status --short`: clean (empty).
