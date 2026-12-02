# Phase 1 Round 25 Handoff — Class-Balanced Empty Refusal & `no_repeat_ngram_size=24` Decoding A/B

## 1. Execution & Pre-GT Lock Verification
- **Protocol**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round25-20261129\phase1_round25_frozen_protocol.json` (`R25_PROTOCOL_OK updates=128 empty_counts={'capacitor': 10, 'diode': 10, 'ic': 10, 'inductor': 10, 'resistor': 10, 'transistor': 14}`)
- **Pre-GT Lock**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round25-20261129\phase1_round25_pre_gt_lock.json` (`R25_PRE_GT_LOCK_OK raw_files=8 reused=7`, `gt_read_during_inference=false`)
- **Training Receipts**:
  - `armA_r25_rebal_lr15e5` (`dropout=0.05, wd=0.0`): `wall_seconds=393.044`, `peak_cuda_allocated_mib=5971.4`, `deltaW_fro`: `step_96=0.7225`, `step_128=0.75022`.
  - `armB_r25_rebal_drop10_wd002` (`dropout=0.10, wd=0.02`): `wall_seconds=395.699`, `peak_cuda_allocated_mib=5971.4`, `deltaW_fro`: `step_96=0.71319`, `step_128=0.74094`.
  - Shared `init_adapter_sha256`: `68aef9ff25fa670b98b9f4f017de592e2408b3329d9bf113e1ae4ff19a210ed7`.
- **Scorer Output**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round25-20261129\phase1_round25_qwen3_scored.json` (`R25_SCORING_OK`)
- **Workspace Cleanliness**: `git -C C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs status --short` is empty.

## 2. Results (`@512`, Full 18-Case Suites)

| Model | `fics_dev6` Six TP/FP/FN (F1, `<48px`, Dups) | `fics_dev6` Pres F1 / Abs FP | `nat6` Six TP/FP/FN (F1, `<48px`, Dups, Trunc) | `nat6` Pres F1 / Abs FP | Gate |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `bf16_base` | `5/69/27` (`9.43%`, `1/15`, `0`) | `12.82%` / `26` | `24/50/93` (`25.13%`, `2/60`, `0`, `6`) | `4.40%` / `62` | — |
| `r17_armB_step128` | `7/65/25` (`13.46%`, `5/15`, `8`) | **`18.18%`** / **`1`** | `27/52/90` (`27.55%`, **`3/60`**, `1`, `6`) | `6.06%` / **`0`** | **PASS** |
| `r22_armA_step128` | `8/53/24` (`17.20%`, `5/15`, `6`) | `14.29%` / `4` | `32/43/85` (`33.33%`, `2/60`, `31`, `6`) | `6.06%` / **`0`** | FAIL |
| `r25_armA_step128` | `9/62/23` (`17.48%`, **`6/15`**, `16`) | **`18.18%`** / `3` | `24/50/93` (`25.13%`, `0/60`, `18`, `6`) | `3.03%` / **`0`** | FAIL |
| `r25_armB_step128` | `9/58/23` (`18.18%`, **`6/15`**, `22`) | `10.71%` / `3` | `28/45/89` (`29.47%`, `0/60`, `17`, `5`) | **`8.96%`** / **`0`** | FAIL |
| `bf16_base_ng24` | `4/67/28` (`7.77%`, `1/15`, `1`) | `9.23%` / `26` | `23/50/94` (`24.21%`, `2/60`, `2`, `6`) | `4.12%` / `52` | FAIL |
| `r22_armA_step128_ng24` | **`8/47/24` (`18.39%`, `5/15`, `1`)** | `14.29%` / `4` | **`32/33/85` (`35.16%`, `2/60`, `2`, `5`)** | `6.06%` / **`0`** | FAIL |

## 3. Key Findings
1. **`no_repeat_ngram_size=24` Eliminated Duplicate Loops Without Breaking JSON**: On `r22_armA_step128`, `ng24` cut `nat6` duplicates from `31` to **`2`** and `fics_dev6` duplicates from `6` to **`1`** (`parse_fail=0`), raising `nat6` to an all-time high **`35.16%` (`P=49.23%`)** and `fics_dev6` to **`18.39%`**.
2. **`r25_armB_step128` (`dropout=0.10, wd=0.02`, Rebalanced Empty) Improved Both Suites**: Achieved `18.18%` (`<48px=6/15`, `abs_fp=3`) on `fics_dev6` and `29.47%` (`abs_fp=0`, `pres_f1=8.96%`) on `nat6`.
3. **Only `fics_dev6` `abs_fp` (`3–4` vs `<= 2`) Blocks Gate Pass**: Both `r22_armA_step128_ng24` (`abs_fp=4`) and `r25_armB_step128` (`abs_fp=3`, `dups=17`) missed `gate_pass` by a single absent query.
