# Phase 1 Round 40 (`phase1_round40`) Handoff

## 1. Executive Summary
Round 40 completed two tracks using **exact unmerged `PeftModel`** (`isinstance(model, PeftModel)`):

1. **Track 2 — Complete 4-Suite Benchmark on R39 Champions (`fics_dev6 + nat6 + fpic12_combined + phone2`)**:
   - **`r22_unm_fastcons85`** (`gate=True`):
     - `fics_dev6`: `18.60%` (`8/46/24`, `<48=5/15`, `abs=0`)
     - `nat6`: **`35.56%`** (`32/31/85`, `abs=0`, `dup=0`) — **All-Time Record**
     - `fpic12_combined`: **`24.20%`** (`38/87/151`, `abs=2` vs `4` single-pass, `dup=0`) — **All-Time Record** (beating `r22_ng24` `23.97%` and `r17` `19.53%`)
     - `phone2`: `0.00%` (`0/27/62`, `abs=0`)
   - **`r27_unm_fastcons85`** (`gate=True`):
     - `fics_dev6`: **`27.27%`** (`12/44/20`, `<48=9/15`, `abs=0`) — **All-Time Record**
     - `nat6`: `31.46%` (`28/33/89`, `abs=0`, `dup=0`)
     - `fpic12_combined`: `21.18%` (`34/98/155`, **`abs=2` down from `15`**, `dup=0`)
     - `phone2`: `0.00%` (`0/28/62`, `abs=0`)
   - **`fastcons85` Universal Cross-Family Gain**: Slashed `fpic12_combined` `abs_fp` from `15 -> 2` (`r27`) and `4 -> 2` (`r22`), eliminated `dup` (`6/3 -> 0/0`), and improved `fpic12` F1 on both champions!

2. **Track 1 — Clean `coord15` (`peak_lr=1.4e-5`)**:
   - `armA_r40_coord15_ew10` (`fro=0.73904`, `peak_mib=4372.9`): `fics 17.02% (<48=5/15, abs=0)`, `nat6 18.68% (abs=0, dup=0)`, `gate=False`.
   - `armB_r40_coord15_ew15` (`fro=0.73887`, `peak_mib=4372.9`): `fics 16.49% (<48=6/15, abs=0)`, `nat6 20.77% (abs=0, dup=0)`, `gate=False`.
   - **Diagnosis**: Dividing `coord15` per-token CE by `sel_w.sum()` reduces effective weight on class-label tokens (`~0.87×`); combined with `lr=1.4e-5`, `fro=0.739` underfit `nat6`, whereas `R35 Arm B` (`lr=1.5e-5`, `fro=0.771`) achieved `22.45% / 30.51% (gate=True)`.

## 2. Verified Scoreboards (`phase1_round40_qwen3_scored.json`)

### 4-Suite Benchmark
| Model | `fics_dev6` | `nat6` | `fpic12_combined` (`abs` / `dup`) | `phone2` | `gate_pass` |
|---|---:|---:|---|---:|:---:|
| `bf16_base` | `9.43%` | `25.13%` | `19.30%` (`33/120/156`, `abs=90`, `dup=4`) | `2.22%` (`1/27/61`) | `False` |
| `r17_armB_step128` | `13.46%` | `27.55%` | `19.53%` (`33/116/156`, `abs=14`, `dup=24`) | `0.00%` (`0/29/62`) | `True` |
| `r22_armA_step128_ng24` | `18.39%` | `35.16%` | `23.97%` (`38/90/151`, `abs=4`, `dup=3`) | `0.00%` (`0/27/62`) | `False` |
| **`r22_unm_fastcons85`** | `18.60%` | **`35.56%`** | **`24.20%`** (`38/87/151`, **`abs=2`**, **`dup=0`**) | `0.00%` (`0/27/62`) | **`True`** |
| `r27_armA_step128_ng24` | `26.67%` | `30.60%` | `20.86%` (`34/103/155`, `abs=15`, `dup=6`) | `0.00%` (`0/28/62`) | `False` |
| **`r27_unm_fastcons85`** | **`27.27%`** | `31.46%` | `21.18%` (`34/98/155`, **`abs=2`**, **`dup=0`**) | `0.00%` (`0/28/62`) | **`True`** |

## 3. Integrity & Lock Verification
- Pre-GT Lock (`phase1_round40_pre_gt_lock.json`): `R40_PRE_GT_LOCK_OK raw_files=12 reused=22`, `gt_read_during_inference: false`, `unmerged_peft_verified: true`.
- Scorer: `R40_SCORING_OK`.
