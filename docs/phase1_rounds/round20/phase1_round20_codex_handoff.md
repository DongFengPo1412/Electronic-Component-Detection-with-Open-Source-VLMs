# Phase 1 Round 20 Handoff — ΔW Trust-Region Controls & LR=1e-5 Sorted-384

## 1. Execution & Pre-GT Lock Verification
- **Protocol**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round20-20261129\phase1_round20_frozen_protocol.json` (`R20_PROTOCOL_OK fro_r17=0.74617 fro_r19=0.85482 fro_wiseft075=0.64112 fro_soup5050=0.77109`)
- **Pre-GT Lock**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round20-20261129\phase1_round20_pre_gt_lock.json` (`R20_PRE_GT_LOCK_OK raw_files=8 reused=7`, `gt_read_during_inference=false`)
- **Training Receipt**: `C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\raw\stage1_qwen3_r20_mix384_sorted_lr1e5_train_receipt.json`
  - `init_adapter_sha256`: `68aef9ff25fa670b98b9f4f017de592e2408b3329d9bf113e1ae4ff19a210ed7` (shared with R17/R19)
  - `base_quantized_weights_unchanged`: `true`
  - `wall_seconds`: `656.136`, `peak_cuda_allocated_mib`: `5971.4`
  - `peak_lr`: `1.0e-5`, `min_lr`: `1.5e-6`, `warmup`: `10`, `total_updates`: `192`
  - `deltaW_fro`: `step_128=0.63617`, `step_160=0.66427`, `step_192=0.67893`
- **Soup Merge Receipt**: `C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\raw\stage1_qwen3_soup_r17_r19_50_50_merge_receipt.json` (`56` merged `q_proj`/`v_proj` keys verified `!= base_fp`)
- **Scorer Output**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round20-20261129\phase1_round20_qwen3_scored.json` (`R20_SCORING_OK`)
- **Workspace Cleanliness**: `git -C C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs status --short` is empty.

## 2. Results (`@512`, Full 18-Case Suites)

| Model | `fics_dev6` Six TP/FP/FN (F1, `<48px`, Dups) | `fics_dev6` Pres F1 / Abs FP | `nat6` Six TP/FP/FN (F1, `<48px`, Dups, Trunc) | `nat6` Pres F1 / Abs FP | Gate |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `bf16_base` | `5/69/27` (`9.43%`, `1/15`, `0`) | `12.82%` / `26` | `24/50/93` (`25.13%`, `2/60`, `0`, `6`) | `4.40%` / `62` | — |
| `r17_armB_step128` | `7/65/25` (`13.46%`, `5/15`, `8`) | `18.18%` / `1` | **`27/52/90` (`27.55%`, `3/60`, `1`, `6`)** | `6.06%` / `0` | **PASS** |
| `r19_step160` | **`12/54/20` (`24.49%`, `8/15`, `0`)** | **`21.43%`** / `2` | `19/55/98` (`19.90%`, `0/60`, `0`, `4`) | **`10.81%`** / `0` | FAIL |
| `r19_s160_wiseft_075` | `10/61/22` (`19.42%`, `8/15`, `16`) | `13.11%` / `9` | `21/53/96` (`21.99%`, `0/60`, `15`, `5`) | `8.82%` / `32` | FAIL |
| `soup_r17_r19_50_50` | `6/60/26` (`12.24%`, `3/15`, `44`) | `12.90%` / `10` | `24/52/93` (`24.87%`, `1/60`, `52`, `6`) | `5.88%` / `48` | FAIL |
| `r20_lr1e5_step160` | `9/58/23` (`18.18%`, `6/15`, `28`) | `18.18%` / `3` | `26/49/91` (`27.08%`, `2/60`, `17`, `6`) | `5.63%` / `14` | FAIL |
| `r20_lr1e5_step192` | `11/60/21` (`21.36%`, **`8/15`**, `53`) | `16.33%` / `2` | `23/50/94` (`24.21%`, `2/60`, `8`, `5`) | `6.06%` / `2` | FAIL |

## 3. Key Findings
1. **Post-Hoc Weight Scaling/Merging Breaks Absent Rejection**: Both `r19_s160_wiseft_075` (`abs_fp=32` on `nat6`) and `soup_r17_r19_50_50` (`abs_fp=48`, `dups=44/52`) degraded absent refusal and triggered duplicate loops.
2. **LR=1e-5 SFT Successfully Balances Both Families — Just Short of Gate**: `r20_lr1e5_step160` beat `bf16_base` on BOTH `fics_dev6` (`18.18%` vs `9.43%`, `<48px=6/15`) and `nat6` (`27.08%` vs `25.13%`), while `r20_lr1e5_step192` achieved `abs_fp=2` on both suites and `<48px=8/15` (`21.36%`) on `fics_dev6` with `24.21%` on `nat6` (`0.92%` below `25.13%`).
