# Phase 1 Round 18 Handoff — Qwen3 384-Sample Native-Format Scale-Up & 4-Suite Evaluation

## 1. Execution & Pre-GT Lock Verification
- **Protocol**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round18-20261129\phase1_round18_frozen_protocol.json` (`R18_PROTOCOL_OK updates=192 samples=384 fics=192 fpic=192 extra6=18 phone2=6`)
- **Pre-GT Lock**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round18-20261129\phase1_round18_pre_gt_lock.json` (`R18_PRE_GT_LOCK_OK raw_files=10 reused=6`, `gt_read_during_inference=false`)
- **Training Receipt**: `C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\raw\stage1_qwen3_r18_mix384_native_lr15e5_train_receipt.json`
  - `init_adapter_sha256`: `68aef9ff25fa670b98b9f4f017de592e2408b3329d9bf113e1ae4ff19a210ed7` (shared with R17)
  - `base_quantized_weights_unchanged`: `true`
  - `wall_seconds`: `873.584`, `peak_cuda_allocated_mib`: `5971.4`
  - `peak_lr`: `1.5e-5`, `min_lr`: `2e-6`, `warmup`: `10`, `total_updates`: `192`
- **Scorer Output**: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round18-20261129\phase1_round18_qwen3_scale384_scored.json` (`R18_SCORING_OK`)
- **Workspace Cleanliness**: `git -C C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs status --short` is empty.

## 2. 4-Suite + FPIC12 Combined Results (`Qwen3-VL-2B-Instruct`)

| Model | `fics_dev6` Six TP/FP/FN (F1, `<48px`) | `fics_dev6` Abs FP | `nat6` Six TP/FP/FN (F1, `<48px`, Dups) | `nat6` Abs FP | `fpic_extra6` Six F1 (Dups) | `fpic12_combined` Six TP/FP/FN (F1, `<48px`, Dups) | `fpic12` Abs FP | `phone2` Six F1 | Gate |
| :--- | :--- | :---: | :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| `bf16_base` | `5/69/27` (`9.43%`, `1/15`) | 26 | `24/50/93` (`25.13%`, `2/60`, `0`) | 62 | `11.92%` (`4`) | `33/120/156` (`19.30%`, `3/110`, `4`) | 90 | `2.22%` | — |
| `r17_armB_step128` | `7/65/25` (`13.46%`, `5/15`) | 1 | **`27/52/90` (`27.55%`, `3/60`, `1`)** | 0 | `8.45%` (`23`) | **`33/116/156` (`19.53%`, `4/110`, `24`)** | **14** | `0.00%` | **PASS** |
| `r18_step160` | `11/52/21` (`23.16%`, `7/15`) | 0 | `20/63/97` (`20.00%`, `1/60`, `70`) | 0 | `10.29%` (`91`) | `27/120/162` (`16.07%`, `2/110`, `161`) | 14 | `0.00%` | FAIL |
| `r18_step192` | **`12/51/20` (`25.26%`, `7/15`)** | 0 | `20/62/97` (`20.10%`, `0/60`, `7`) | 0 | `8.82%` (`95`) | `26/120/163` (`15.52%`, `0/110`, `102`) | 14 | `0.00%` | FAIL |

## 3. Key Findings
1. **FICS In-Distribution Scaling Worked, Cross-Family FPIC Regressed**: Scaling from 256 samples / 128 steps (R17) to 384 samples / 192 steps (R18) pushed `fics_dev6` F1 from `13.46%` to **`25.26%`** (`<48px` `7/15`, `abs_fp=0`), but hurt `nat6` (`27.55% -> 20.10%`) and `fpic12_combined` (`19.53% -> 15.52%`) while triggering massive duplicate loops (`161` dups at `step160`, `102` dups at `step192` on `fpic12_combined`).
2. **R17 `armB_step128` Remains the Best Checkpoint**: On the full 36-case `fpic12_combined` suite, `r17_armB_step128` beats `bf16_base` (`19.53%` vs `19.30%`, `pres_f1=11.86%` vs `9.41%`, `abs_fp=14` vs `90`).
3. **Unseen Smartphone Family (`phone2`)**: Zero-shot/transfer six-class detection on `phone2` stays near `0%` (`bf16_base` `2.22%`, all LoRA checkpoints `0.00%`, `present F1` `1.96% -> 4.08%`).
