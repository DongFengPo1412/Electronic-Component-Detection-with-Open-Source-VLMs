# Phase 1 Round 31 Codex Handoff

## Scope & Protocol
- **Track 1 (`r=32, alpha=64` LR-Bracket on R22 `clean256_dense`, `ng24` @512)**:
  - `armA_r31_r32_lr10e5`: `peak_lr=1.0e-5->2.0e-6`, `wall=561.956s, peak=6040.2 MiB, s96_fro=0.64222, s128_fro=0.67302`.
  - `armB_r31_r32_lr12e5`: `peak_lr=1.2e-5->2.4e-6`, `wall=571.169s, peak=6040.2 MiB, s96_fro=0.71739, s128_fro=0.75191`.
  - Shared `init_adapter_sha256`, `base_quantized_weights_unchanged=True`.
- **Track 2 (Trust-Region Controls on Frozen R30 Checkpoints, `ng24` @512)**:
  - `wise082_r30_r32_step128_ng24`: `scale=0.82`, `merged=196`, `wise_deltaW_fro=0.72212`.
  - `r30_armB_step192_ng24`: R30 2-epoch `step_192` (`fro=0.78976`).

## Verified 2-Suite Results (`phase1_round31_qwen3_scored.json`)

| Model | `fics_dev6` TP/FP/FN | `fics_dev6` F1 | `<48px` | `fics_dev6` abs_fp / dups | `nat6` TP/FP/FN | `nat6` F1 | `nat6` abs_fp / dups | `gate_pass` |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `bf16_base` | `5/69/27` | `9.43%` | `1/15` | `26 / 0` | `24/50/93` | `25.13%` | `62 / 0` | `False` |
| `r17_armB_step128` | `7/65/25` | `13.46%` | `5/15` | `1 / 8` | `27/52/90` | `27.55%` | `0 / 1` | `True` |
| `r28_armA_step128_ng24` | `8/48/24` | `18.18%` | `5/15` | `2 / 1` | `24/41/93` | `26.37%` | `0 / 2` | **`True`** |
| `r22_armA_step128_ng24` | `8/47/24` | `18.39%` | `5/15` | `4 / 1` | **`32/33/85`** | **`35.16%`** | `0 / 2` | `False` |
| `r27_armA_step128_ng24` | **`12/46/20`** | **`26.67%`** | **`9/15`** | `4 / 2` | `28/38/89` | `30.60%` | `0 / 6` | `False` |
| `r30_armA_step128_ng24` (`r=32, 1.5e-5`) | `10/53/22` | `21.05%` | `7/15` | `0 / 0` | `18/62/99` | `18.27%` | `0 / 0` | `False` |
| `armA_step128_ng24` (`r=32, 1.0e-5`) | `10/55/22` | `20.62%` | `6/15` | `3 / 4` | `21/54/96` | `21.88%` | `0 / 0` | `False` |
| `armB_step128_ng24` (`r=32, 1.2e-5`) | `10/54/22` | `20.83%` | `7/15` | `2 / 0` | `21/44/96` | `23.08%` | `0 / 0` | `False` |
| `wise082_r30_r32_step128_ng24` | `8/50/24` | `17.78%` | `6/15` | `9 / 10` | `24/43/93` | `26.09%` | `32 / 3` | `False` |
| `r30_armB_step192_ng24` (`2-ep s192`) | `9/44/23` | `21.18%` | `5/15` | `2 / 1` | `23/45/94` | `24.86%` | `0 / 1` | `False` |

## Key Findings
1. **`r=32` vs `r=16` Verdict**: Even at `fro=0.75191` (`armB_step128_ng24`, `dups=0/0`, `abs_fp=2/0`, `fics_dev6=20.83%`, `<48px=7/15`), `r=32` still trails `r=16` (`r22` `35.16%`, `r27` `30.60%`) on `nat6` (`23.08%`). **`r=16, alpha=32` is confirmed optimal**.
2. **Post-Hoc WiSE Weight Scaling Closed**: `wise082` (`fro=0.72212`) broke absent refusal (`abs_fp=9/32`), confirming R20's finding.

## Verification & Artifacts
- Pre-GT Lock: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round31-20261129\phase1_round31_pre_gt_lock.json` (`R31_PRE_GT_LOCK_OK raw_files=8 reused=13`)
- Scored JSON: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round31-20261129\phase1_round31_qwen3_scored.json` (`R31_SCORING_OK`)
- Workspace `git status --short`: clean (empty).
