# Phase 1 Round 21 Handoff — Clean 16-Board FPIC Diversity Scaling

## 1. Execution & Pre-GT Lock Verification
- **Protocol**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round21-20261129\phase1_round21_frozen_protocol.json` (`R21_PROTOCOL_OK boards=16 armA_updates=192 armB_updates=128 pcb2_purged=True`)
- **Pre-GT Lock**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round21-20261129\phase1_round21_pre_gt_lock.json` (`R21_PRE_GT_LOCK_OK raw_files=6 reused=7`, `gt_read_during_inference=false`)
- **Training Receipts**:
  - `armB_fpic16_256_lr15e5`: `wall_seconds=338.357`, `peak_cuda_allocated_mib=5971.4`, `deltaW_fro`: `step_96=0.68095`, `step_128=0.71225`, `base_quantized_weights_unchanged=true`
  - `armA_fpic16_384_lr125e5`: `wall_seconds=518.647`, `peak_cuda_allocated_mib=5971.4`, `deltaW_fro`: `step_128=0.71765`, `step_160=0.74949`, `step_192=0.76566`, `base_quantized_weights_unchanged=true`
  - Shared `init_adapter_sha256`: `68aef9ff25fa670b98b9f4f017de592e2408b3329d9bf113e1ae4ff19a210ed7`
- **Scorer Output**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round21-20261129\phase1_round21_qwen3_scored.json` (`R21_SCORING_OK`)
- **Workspace Cleanliness**: `git -C C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs status --short` is empty.

## 2. Results (`@512`, Full 18-Case Suites)

| Model | `fics_dev6` Six TP/FP/FN (F1, `<48px`, Dups) | `fics_dev6` Pres F1 / Abs FP | `nat6` Six TP/FP/FN (F1, `<48px`, Dups, Trunc) | `nat6` Pres F1 / Abs FP | Gate |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `bf16_base` | `5/69/27` (`9.43%`, `1/15`, `0`) | `12.82%` / `26` | `24/50/93` (`25.13%`, `2/60`, `0`, `6`) | `4.40%` / `62` | — |
| `r17_armB_step128` | `7/65/25` (`13.46%`, `5/15`, `8`) | **`18.18%`** / **`1`** | **`27/52/90` (`27.55%`, `3/60`, `1`, `6`)** | `6.06%` / **`0`** | **PASS** |
| `r20_lr1e5_step192` | **`11/60/21` (`21.36%`, `8/15`, `53`)** | `16.33%` / `2` | `23/50/94` (`24.21%`, `2/60`, `8`, `5`) | `6.06%` / `2` | FAIL |
| `armB_step128` (16b, 256) | `8/55/24` (`16.84%`, `5/15`, `45`) | `11.32%` / `3` | `20/53/97` (`21.05%`, `1/60`, `116`, `5`) | `5.13%` / `2` | FAIL |
| `armA_step160` (16b, 384) | `7/54/25` (`15.05%`, `5/15`, `5`) | `3.08%` / `3` | `14/58/103` (`14.81%`, `0/60`, `23`, `5`) | `5.33%` / **`0`** | FAIL |
| `armA_step192` (16b, 384) | `7/54/25` (`15.05%`, `5/15`, `35`) | `3.57%` / `3` | `16/57/101` (`16.84%`, `0/60`, `18`, `5`) | **`9.41%`** / **`0`** | FAIL |

## 3. Key Findings
1. **16-Board Adaptive-Crop (`768px` Fallback) FPIC Sampling Degraded Both Suites**: Unlike R17 (`13.46%` / `27.55%`) and R20 (`21.36%` / `24.21%`), mixing in `768px`-native FPIC crops from smaller/denser boards (`pcb_1f`, `pcb_22f`, `pcb_23f`, `pcb_36f`, `pcb_90f`) hurt `nat6` (`14.81%–21.05%`), `fics_dev6` (`15.05%–16.84%`), and `fics_dev6` `present` F1 (`3.08%–11.32%`), while spiking `armB` duplicates (`116` on `nat6`).
2. **FPIC `nat6` Absent Refusal Remained Clean**: `armA_step160` and `armA_step192` both achieved `0` absent false positives on `nat6`.
3. **Current Champion Unchanged**: `r17_armB_step128` remains the sole multi-family gate-passing checkpoint (`PASS`).
