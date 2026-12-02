# Phase 1 Round 24 Handoff — Regularized R22 Clean-256 + 4-Suite Benchmark

## 1. Execution & Pre-GT Lock Verification
- **Protocol**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round24-20261129\phase1_round24_frozen_protocol.json` (`R24_PROTOCOL_OK`)
- **Pre-GT Lock**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round24-20261129\phase1_round24_pre_gt_lock.json` (`R24_PRE_GT_LOCK_OK raw_files=8 reused=10`, `gt_read_during_inference=false`)
- **Training Receipts**:
  - `armA_r8_clean256_lr15e5` (`r=8, alpha=16`, `8,716,288` params, `lr=1.5e-5 -> 3e-6`, `wd=0.02`): `wall_seconds=414.393`, `peak_cuda_allocated_mib=5921.5`, `deltaW_fro`: `step_96=0.63697`, `step_128=0.66856`.
  - `armB_r16_clean256_lr18e5_wd005` (`r=16, alpha=32`, `17,432,576` params, `lr=1.8e-5 -> 3e-6`, `wd=0.05`): `wall_seconds=423.546`, `peak_cuda_allocated_mib=5971.4`, `deltaW_fro`: `step_96=0.8049`, `step_128=0.8366`.
- **Scorer Output**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round24-20261129\phase1_round24_qwen3_scored.json` (`R24_SCORING_OK`)
- **Workspace Cleanliness**: `git -C C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs status --short` is empty.

## 2. Track 1 + `r22_armA_step96` Results (`@512`, 2-Suite)

| Model | `fics_dev6` Six TP/FP/FN (F1, `<48px`, Dups) | `fics_dev6` Pres F1 / Abs FP | `nat6` Six TP/FP/FN (F1, `<48px`, Dups, Trunc) | `nat6` Pres F1 / Abs FP | Gate |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `bf16_base` | `5/69/27` (`9.43%`, `1/15`, `0`) | `12.82%` / `26` | `24/50/93` (`25.13%`, `2/60`, `0`, `6`) | `4.40%` / `62` | — |
| `r17_armB_step128` | `7/65/25` (`13.46%`, `5/15`, `8`) | **`18.18%`** / **`1`** | `27/52/90` (`27.55%`, **`3/60`**, `1`, `6`) | `6.06%` / **`0`** | **PASS** |
| `r22_armA_step96` | `7/63/25` (`13.73%`, `3/15`, `54`) | `14.81%` / `2` | `26/48/91` (`27.23%`, `0/60`, `18`, `5`) | **`9.23%`** / **`0`** | FAIL |
| `r22_armA_step128` | `8/53/24` (`17.20%`, `5/15`, `6`) | `14.29%` / `4` | **`32/43/85` (`33.33%`, `2/60`, `31`, `6`)** | `6.06%` / **`0`** | FAIL |
| `armA_step128` (`r=8`) | `6/66/26` (`11.54%`, `4/15`, **`0`**) | `14.29%` / `18` | `26/50/91` (`26.94%`, `2/60`, `28`, `6`) | `2.53%` / `28` | FAIL |
| `armB_step128` (`r=16, wd=0.05`) | **`9/54/23` (`18.95%`, `6/15`, `17`)** | `17.54%` / `4` | `26/48/91` (`27.23%`, `0/60`, `17`, `5`) | `8.96%` / **`0`** | FAIL |

## 3. Broad 4-Suite + `fpic12_combined` Comparison (`r22_armA_step128` vs `r17_armB_step128`)

| Model | `fics_dev6` F1 (`<48px`) | `nat6` F1 | `fpic_extra6` F1 | `fpic12_combined` TP/FP/FN (F1, Abs FP) | `phone2` F1 (Pres F1) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `bf16_base` | `9.43%` (`1/15`) | `25.13%` | **`11.92%`** | `33/120/156` (`19.30%`, `90`) | `2.22%` (`1.96%`) |
| `r17_armB_step128` | `13.46%` (`5/15`) | `27.55%` | `8.45%` | `33/116/156` (`19.53%`, **`14`**) | `0.00%` (`1.98%`) |
| `r22_armA_step128` | **`17.20%`** (`5/15`) | **`33.33%`** | `8.51%` | **`38/106/151` (`22.82%`, `14`)** | `0.00%` (`2.02%`) |

## 4. Key Findings
1. **`r22_armA_step128` Leads on Full 36-Case `fpic12_combined` (`22.82%`)**: Beats `r17_armB_step128` (`19.53%`) by `+3.29%` and `bf16_base` (`19.30%`) by `+3.52%`, while cutting `abs_fp` from `90` to `14`.
2. **`r=8` Underfits Absent Refusal; `r=16, wd=0.05` (`armB`) Boosts `fics_dev6` (`18.95%`, `<48px=6/15`)**: `r=8` degraded absent refusal (`abs_fp=18/28`), confirming `r=16` is needed.
3. **`r17_armB_step128` Remains Sole Multi-Family Gate-Passer (`PASS`)**.
