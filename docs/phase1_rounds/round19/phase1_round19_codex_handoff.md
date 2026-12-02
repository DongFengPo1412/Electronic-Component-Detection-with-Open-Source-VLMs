# Phase 1 Round 19 Handoff — Sorted 384-Sample Scale-Up & 1024-Token Decoding A/B

## 1. Execution & Pre-GT Lock Verification
- **Protocol**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round19-20261129\phase1_round19_frozen_protocol.json` (`R19_PROTOCOL_OK updates=192 samples=384 reordered=80`)
- **Pre-GT Lock**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round19-20261129\phase1_round19_pre_gt_lock.json` (`R19_PRE_GT_LOCK_OK raw_files=8 reused=7`, `gt_read_during_inference=false`)
- **Training Receipt**: `C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\raw\stage1_qwen3_r19_mix384_sorted_lr15e5_train_receipt.json`
  - `init_adapter_sha256`: `68aef9ff25fa670b98b9f4f017de592e2408b3329d9bf113e1ae4ff19a210ed7` (shared with R17/R18)
  - `base_quantized_weights_unchanged`: `true`
  - `wall_seconds`: `906.539`, `peak_cuda_allocated_mib`: `5971.4`
  - `peak_lr`: `1.5e-5`, `min_lr`: `2e-6`, `warmup`: `10`, `total_updates`: `192`
- **Scorer Output**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round19-20261129\phase1_round19_qwen3_scored.json` (`R19_SCORING_OK`)
- **Workspace Cleanliness**: `git -C C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs status --short` is empty.

## 2. Track 1 Results (`@512`, Full 18-Case Suites)

| Model | `fics_dev6` Six TP/FP/FN (F1, `<48px`, Dups) | `fics_dev6` Pres F1 / Abs FP | `nat6` Six TP/FP/FN (F1, `<48px`, Dups, Trunc) | `nat6` Pres F1 / Abs FP | Gate |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `bf16_base` | `5/69/27` (`9.43%`, `1/15`, `0`) | `12.82%` / `26` | `24/50/93` (`25.13%`, `2/60`, `0`, `6`) | `4.40%` / `62` | — |
| `r17_armB_step128` | `7/65/25` (`13.46%`, `5/15`, `8`) | `18.18%` / `1` | **`27/52/90` (`27.55%`, `3/60`, `1`, `6`)** | `6.06%` / `0` | **PASS** |
| `r18_step192` | **`12/51/20` (`25.26%`, `7/15`, `10`)** | `12.50%` / `0` | `20/62/97` (`20.10%`, `0/60`, `7`, `6`) | `8.11%` / `0` | FAIL |
| `r19_step160` | `12/54/20` (`24.49%`, **`8/15`**, **`0`**) | **`21.43%`** / `2` | `19/55/98` (`19.90%`, `0/60`, **`0`**, **`4`**) | **`10.81%`** / `0` | FAIL |
| `r19_step192` | `12/54/20` (`24.49%`, **`8/15`**, `4`) | `16.67%` / `3` | `20/53/97` (`21.05%`, `2/60`, **`0`**, **`4`**) | `5.56%` / `0` | FAIL |

## 3. Track 2 Results (`@1024` Decoding Budget A/B, 6 Six-Class Cases per Suite)

| Model | `fics_dev6_six` TP/FP/FN (F1, Dups, Trunc) | `fics_dev6` F1 Δ vs `@512` | `nat6_six` TP/FP/FN (F1, Dups, Trunc) | `nat6` F1 Δ vs `@512` |
| :--- | :--- | :---: | :--- | :---: |
| `bf16_base_1024` | `6/142/26` (`6.67%`, `3`, `5`) | `-2.76%` | `24/122/93` (`18.25%`, `296`, `5`) | `-6.88%` |
| `r17_armB_step128_1024` | `8/139/24` (`8.94%`, `201`, `5`) | `-4.52%` | `31/129/86` (`22.38%`, `94`, `5`) | `-5.17%` |

## 4. Key Findings
1. **Strict `(y1, x1, y2, x2)` Sorting Eliminated `nat6` Duplicate Loops**: `r19_step160` and `r19_step192` both achieved **`0` duplicates** on `nat6` (down from `70`/`7` in R18), reduced `nat6` truncation (`6 -> 4`), and hit an all-time high **`8/15` `<48px` TP** on `fics_dev6` (`24.49%` F1).
2. **192 Updates Still Over-Shifted `nat6`**: Despite clean formatting and zero duplicates, `nat6` F1 (`19.90%`/`21.05%`) remained below `bf16_base` (`25.13%`), so `r17_armB_step128` (`128` updates) remains the sole multi-family gate-passing checkpoint (`PASS`).
3. **`1024`-Token Decoding Is Counterproductive**: Doubling `max_new_tokens` to `1024` degraded F1 on both models (`-2.76%` to `-6.88%`) and triggered massive duplicate loops (`94–296` dups); `512` tokens is confirmed optimal.
