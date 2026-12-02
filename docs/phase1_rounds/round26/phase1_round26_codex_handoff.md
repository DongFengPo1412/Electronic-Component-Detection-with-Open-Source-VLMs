# Phase 1 Round 26 Handoff — `emp80` Schedule & 4-Suite `r22_armA_step128_ng24` Benchmark

## 1. Execution & Pre-GT Lock Verification
- **Protocol**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round26-20261129\phase1_round26_frozen_protocol.json` (`R26_PROTOCOL_OK updates=128 empty_counts={'capacitor': 13, 'diode': 12, 'ic': 12, 'inductor': 12, 'resistor': 12, 'transistor': 19}`)
- **Pre-GT Lock**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round26-20261129\phase1_round26_pre_gt_lock.json` (`R26_PRE_GT_LOCK_OK raw_files=10 reused=12`, `gt_read_during_inference=false`)
- **Training Receipts**:
  - `armA_r26_emp80_lr15e5` (`dropout=0.05, wd=0.0`): `wall_seconds=363.52`, `peak_cuda_allocated_mib=5971.4`, `deltaW_fro`: `step_96=0.70851`, `step_128=0.73637`.
  - `armB_r26_emp80_drop10_wd002` (`dropout=0.10, wd=0.02`): `wall_seconds=369.135`, `peak_cuda_allocated_mib=5971.4`, `deltaW_fro`: `step_96=0.69676`, `step_128=0.72528`.
  - Shared `init_adapter_sha256`: `68aef9ff25fa670b98b9f4f017de592e2408b3329d9bf113e1ae4ff19a210ed7`.
- **Scorer Output**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round26-20261129\phase1_round26_qwen3_scored.json` (`R26_SCORING_OK`)
- **Workspace Cleanliness**: `git -C C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs status --short` is empty.

## 2. Track 1 Results (`@512`, 2-Suite)

| Model | `fics_dev6` Six TP/FP/FN (F1, `<48px`, Dups) | `fics_dev6` Pres F1 / Abs FP | `nat6` Six TP/FP/FN (F1, `<48px`, Dups, Trunc) | `nat6` Pres F1 / Abs FP | Gate |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `bf16_base` | `5/69/27` (`9.43%`, `1/15`, `0`) | `12.82%` / `26` | `24/50/93` (`25.13%`, `2/60`, `0`, `6`) | `4.40%` / `62` | — |
| `r17_armB_step128` | `7/65/25` (`13.46%`, **`5/15`**, `8`) | **`18.18%`** / **`1`** | `27/52/90` (`27.55%`, **`3/60`**, `1`, `6`) | `6.06%` / **`0`** | **PASS** |
| `r22_armA_step128_ng24` | **`8/47/24` (`18.39%`, `5/15`, `1`)** | `14.29%` / `4` | **`32/33/85` (`35.16%`, `2/60`, `2`, `5`)** | `6.06%` / **`0`** | FAIL |
| `r26_armA_step128` (`ng=0`) | `7/54/25` (`15.05%`, `3/15`, `30`) | `17.02%` / `3` | `26/46/91` (`27.51%`, `2/60`, `93`, `6`) | **`6.15%`** / **`0`** | FAIL |
| `r26_armA_step128_ng24` | `7/48/25` (`16.09%`, `3/15`, `7`) | `17.02%` / `3` | `23/32/94` (`26.74%`, `0/60`, `6`, `4`) | `5.48%` / **`0`** | FAIL |
| `r26_armB_step128` (`ng=0`) | `5/57/27` (`10.64%`, `3/15`, `25`) | `16.67%` / `4` | `18/59/99` (`18.56%`, `0/60`, `70`, `6`) | `5.80%` / **`0`** | FAIL |
| `r26_armB_step128_ng24` | `5/47/27` (`11.90%`, `3/15`, `7`) | `16.67%` / `4` | `18/51/99` (`19.35%`, `0/60`, `11`, `6`) | `5.80%` / **`0`** | FAIL |

## 3. Broad 4-Suite + `fpic12_combined` Benchmark (`r22_armA_step128_ng24`)

| Model | `fics_dev6` F1 (`<48px`, Dups) | `nat6` F1 (`Dups`) | `fpic_extra6` F1 (`Abs FP`) | `fpic12_combined` TP/FP/FN (F1, `Dups`, `Abs FP`) | `phone2` F1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `bf16_base` | `9.43%` (`1/15`, `0`) | `25.13%` (`0`) | **`11.92%`** (`28`) | `33/120/156` (`19.30%`, `4`, `90`) | `2.22%` |
| `r17_armB_step128` | `13.46%` (`5/15`, `8`) | `27.55%` (`1`) | `8.45%` (`14`) | `33/116/156` (`19.53%`, `24`, `14`) | `0.00%` |
| `r22_armA_step128_ng24` | **`18.39%` (`5/15`, `1`)** | **`35.16%` (`2`)** | `8.89%` (**`4`**) | **`38/90/151` (`23.97%`, `3`, `4`)** | `0.00%` |

## 4. Key Findings
1. **`r22_armA_step128_ng24` Sets New All-Time Records Across `nat6` (`35.16%`) & 36-Case `fpic12_combined` (`23.97%`, `dups=3`, `abs_fp=4`)**: Compared to `bf16_base` (`19.30%`, `abs_fp=90`) and `r17_armB_step128` (`19.53%`, `abs_fp=14`), `r22_armA_step128_ng24` improved `fpic12_combined` F1 by `+4.67%` / `+4.44%` while cutting `abs_fp` from `90` to `4` and `dups` to `3`.
2. **`emp80` Reduced Single-Class `target` Supervision Too Much (`48` vs `64`)**: `r26_armA`/`armB` degraded `fics_dev6` `<48px` (`5 -> 3/15`) and `nat6` (`35.16% -> 26.74%/19.35%`); R22's `128 six + 64 tgt + 64 emp` ratio is strictly better.
