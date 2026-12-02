# Phase 1 Round 23 Handoff — 320-Sample 60%-Empty Schedule & rep=1.05 Decoding A/B

## 1. Execution & Pre-GT Lock Verification
- **Protocol**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round23-20261129\phase1_round23_frozen_protocol.json` (`R23_PROTOCOL_OK updates=160 samples=320 fpic_avg_b=11.71 fpic_sm_pct=66.7%`)
- **Pre-GT Lock**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round23-20261129\phase1_round23_pre_gt_lock.json` (`R23_PRE_GT_LOCK_OK raw_files=8 reused=7`, `gt_read_during_inference=false`)
- **Training Receipt**: `C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round23-20261129\raw\stage1_qwen3_r23_clean320_lr14e5_train_receipt.json`
  - `init_adapter_sha256`: `68aef9ff25fa670b98b9f4f017de592e2408b3329d9bf113e1ae4ff19a210ed7` (shared with R17/R22)
  - `base_quantized_weights_unchanged`: `true`, `wall_seconds`: `527.631`, `peak_cuda_allocated_mib`: `5971.4`
  - `peak_lr`: `1.4e-5`, `min_lr`: `2.5e-6`, `warmup`: `8`, `weight_decay`: `0.02`, `deltaW_fro`: `step_128=0.76521`, `step_160=0.78675`
- **Scorer Output**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round23-20261129\phase1_round23_qwen3_scored.json` (`R23_SCORING_OK`)
- **Workspace Cleanliness**: `git -C C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs status --short` is empty.

## 2. Results (`@512`, Full 18-Case Suites)

| Model | `fics_dev6` Six TP/FP/FN (F1, `<48px`, Dups) | `fics_dev6` Pres F1 / Abs FP | `nat6` Six TP/FP/FN (F1, `<48px`, Dups, Trunc) | `nat6` Pres F1 / Abs FP | Gate |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `bf16_base` | `5/69/27` (`9.43%`, `1/15`, `0`) | `12.82%` / `26` | `24/50/93` (`25.13%`, `2/60`, `0`, `6`) | `4.40%` / `62` | — |
| `r17_armB_step128` | `7/65/25` (`13.46%`, `5/15`, `8`) | **`18.18%`** / `1` | `27/52/90` (`27.55%`, **`3/60`**, `1`, `6`) | `6.06%` / **`0`** | **PASS** |
| `r22_armA_step128` | **`8/53/24` (`17.20%`, `5/15`, `6`)** | `14.29%` / `4` | **`32/43/85` (`33.33%`, `2/60`, `31`, `6`)** | `6.06%` / **`0`** | FAIL |
| `r23_step128` | `8/53/24` (`17.20%`, `4/15`, `15`) | `13.11%` / **`0`** | `23/54/94` (`23.71%`, `0/60`, `38`, `6`) | `8.00%` / **`0`** | FAIL |
| `r23_step160` | `7/52/25` (`15.38%`, `4/15`, **`0`**) | `13.33%` / **`0`** | `23/54/94` (`23.71%`, `0/60`, `51`, `6`) | **`8.82%`** / **`0`** | FAIL |
| `bf16_base_rep105` | `4/48/28` (`9.52%`, `2/15`, `6`) | `6.45%` / `22` | `18/58/99` (`18.65%`, `0/60`, `43`, `6`) | `4.44%` / `20` | FAIL |
| `r22_armA_step128_rep105` | `5/47/27` (`11.90%`, `3/15`, `4`) | `16.22%` / `3` | `18/37/99` (`20.93%`, `0/60`, `55`, `3`) | `6.25%` / **`0`** | FAIL |

## 3. Key Findings
1. **`repetition_penalty=1.05` Hurts Coordinate JSON Generation**: Penalizing repeated coordinate digits degraded both `bf16_base` (`nat6` `25.13% -> 18.65%`, `dups=43`) and `r22_armA_step128` (`nat6` `33.33% -> 20.93%`, `fics_dev6` `17.20% -> 11.90%`). `repetition_penalty=1.0` is confirmed optimal.
2. **60%-Empty 320-Sample Schedule (`r23`) Eliminated All Absent FPs (`0`/`0`), But Lost `nat6` Six-Class Gain**: Both `r23_step128` and `r23_step160` achieved `0` absent FPs on both suites (`dups=0` on `fics_dev6` at `step160`), but `nat6` fell to `23.71%` (`dups=38–51`).
3. **R22's 256-Sample Schedule (`armA_full7_r16_clean256`) Remains Our Best Signal (`33.33%` `nat6`, `17.20%` `fics_dev6`)**.
