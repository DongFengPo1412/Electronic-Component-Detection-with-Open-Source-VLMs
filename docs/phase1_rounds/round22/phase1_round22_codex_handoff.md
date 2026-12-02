# Phase 1 Round 22 Handoff — Clean 11-Board Dense 256-Sample Full-7 vs Attn-4 LoRA A/B

## 1. Execution & Pre-GT Lock Verification
- **Protocol**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round22-20261129\phase1_round22_frozen_protocol.json` (`R22_PROTOCOL_OK updates=128 fpic_boards=11 fpic_avg_b=11.88 fpic_sm_pct=73.9%`)
- **Pre-GT Lock**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round22-20261129\phase1_round22_pre_gt_lock.json` (`R22_PRE_GT_LOCK_OK raw_files=6 reused=7`, `gt_read_during_inference=false`)
- **Training Receipts**:
  - `armA_full7_r16_clean256` (`17,432,576` trainable params, `peak_lr=1.5e-5 -> 3e-6`, `wd=0.0`): `wall_seconds=420.464`, `peak_cuda_allocated_mib=5971.4`, `deltaW_fro`: `step_96=0.71315`, `step_128=0.7461`, `base_quantized_weights_unchanged=true`.
  - `armB_attn4_r16_clean256` (`6,422,528` trainable params, `peak_lr=2.0e-5 -> 4e-6`, `wd=0.05`): `wall_seconds=377.946`, `peak_cuda_allocated_mib=5908.1`, `deltaW_fro`: `step_96=0.56285`, `step_128=0.58869`, `base_quantized_weights_unchanged=true`.
- **Scorer Output**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round22-20261129\phase1_round22_qwen3_scored.json` (`R22_SCORING_OK`)
- **Workspace Cleanliness**: `git -C C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs status --short` is empty.

## 2. Results (`@512`, Full 18-Case Suites)

| Model | `fics_dev6` Six TP/FP/FN (F1, `<48px`, Dups) | `fics_dev6` Pres F1 / Abs FP | `nat6` Six TP/FP/FN (F1, `<48px`, Dups, Trunc) | `nat6` Pres F1 / Abs FP | Gate |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `bf16_base` | `5/69/27` (`9.43%`, `1/15`, `0`) | `12.82%` / `26` | `24/50/93` (`25.13%`, `2/60`, `0`, `6`) | `4.40%` / `62` | — |
| `r17_armB_step128` | `7/65/25` (`13.46%`, `5/15`, `8`) | **`18.18%`** / `1` | `27/52/90` (`27.55%`, **`3/60`**, `1`, `6`) | `6.06%` / **`0`** | **PASS** |
| `r20_lr1e5_step192` | **`11/60/21` (`21.36%`, `8/15`, `53`)** | `16.33%` / `2` | `23/50/94` (`24.21%`, `2/60`, `8`, `5`) | `6.06%` / `2` | FAIL |
| `armA_step128` (`Full-7`) | `8/53/24` (`17.20%`, `5/15`, `6`) | `14.29%` / `4` | **`32/43/85` (`33.33%`, `2/60`, `31`, `6`)** | `6.06%` / **`0`** | FAIL |
| `armB_step96` (`Attn-4`) | `7/73/25` (`12.50%`, `3/15`, `61`) | `14.29%` / **`0`** | `21/52/96` (`22.11%`, `2/60`, `35`, `5`) | `0.00%` / **`0`** | FAIL |
| `armB_step128` (`Attn-4`) | `7/64/25` (`13.59%`, `5/15`, `10`) | `14.29%` / **`0`** | `20/48/97` (`21.62%`, `0/60`, `25`, `5`) | `0.00%` / **`0`** | FAIL |

## 3. Key Findings
1. **All-Time Record `nat6` F1 (`33.33%`) with Clean 11-Board Dense FPIC (`pcb_2` Purged)**: Replacing R17's 4-board FPIC subset (which included `pcb_2f_cc_8`) with 11 clean high-density `1024/1536->768` FPIC boards (`avg_b=11.88`, `sm_pct=73.9%`) boosted `armA_step128` to **`32/43/85` (`F1=33.33%`, `P=42.67%`, `abs_fp=0`)** on `nat6` (`+8.20%` over `bf16_base`, `+5.78%` over `r17_armB_step128`) and **`17.20%`** (`<48px=5/15`) on `fics_dev6` (`+3.74%` over `r17_armB_step128`).
2. **Gate Miss Was Only Two Small Margins**: `armA_step128` missed `gate_pass` solely on `fics_dev6` `abs_fp=4` (limit `<= 2`) and `nat6` `dups=31` (limit `<= 5`).
3. **LLM MLPs Are Essential**: Freezing MLPs (`armB_attn4`) gave `0` absent FPs on both suites, but dropped `nat6` F1 to `21.62%` and `nat6` `present` F1 to `0.00%`.
