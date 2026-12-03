# Phase 1 Round 42 (`phase1_round42`) Handoff

## 1. Executive Summary
Round 42 completed two tracks using **exact unmerged `PeftModel`**:

1. **Track 2 — Complete 4-Suite Benchmark (`fics_dev6 + nat6 + fpic12_combined + phone2`) for `r35B128_unm_fastcons85` & `ens3_unm_cons2`**:
   - **`ens3_unm_cons2`** (3-adapter WBF consensus of `r22 + r27 + r35B128`, **`gate=True`**):
     - `fics_dev6`: **`25.00%`** (`11/45/21`, `<48=8/15`, `abs=0`)
     - `nat6`: **`34.15%`** (`28/19/89`, `59.6%` precision, `abs=0`, `dup=0`)
     - `fpic12_combined`: **`22.97%`** (`34/73/155`, **`abs=2`**, `dup=0`) — highest precision (`31.8%`) and lowest FPs (`73`) on `fpic12_combined` of any model!
     - `phone2`: `0.00%` (`0/18/62` — lowest FPs, `abs=0`)
   - **`r35B128_unm_fastcons85`** (`gate=True`):
     - `fics_dev6`: `22.45%` (`11/55/21`, `<48=8/15`, `abs=0`), `nat6`: `30.51%` (`27/33/90`, `abs=0, dup=0`), `fpic12_combined`: `20.82%` (`33/95/156`, `abs=6`, `dup=0`), `phone2`: `0.00%` (`0/28/62`, `abs=0`).

2. **Track 1 — Calibrated Semantic Token Weighting (`lbl=2.0, coord=1.3, syn=0.8` @ `lr=1.4e-5`)**:
   - **`armA_r42_sem20_ew125`** (`fro=0.75154`, `peak_mib=4372.9`):
     - `armA_unm_fastcons85`: **`19.28%` `fics`** (`8/43/24`, `<48=4/15`, `abs=0`) + **`27.62%` `nat6`** (`25/39/92`, `abs=0, dup=0`), **`gate=True`** — beating `r28` (`18.18% / 26.37%`) on BOTH suites!
   - **`armB_r42_sem20_ew15`** (`fro=0.75024`, `peak_mib=4372.9`):
     - `armB_unm_fastcons85`: `15.00%` `fics` (`6/42/26`, `abs=0`) + `23.12%` `nat6` (`20/36/97`, `abs=0, dup=0`), `gate=False`.

## 2. Verified Scoreboards (`phase1_round42_qwen3_scored.json`)

### 4-Suite Benchmark Summary (`gate=True` Champions)
| Model | `fics_dev6` (`<48`, `abs`) | `nat6` (`abs`, `dup`) | `fpic12_combined` (`abs`, `dup`) | `phone2` | Gate |
|---|---|---|---:|---:|:---:|
| `r27_unm_fastcons85` | **`27.27%`** (`9/15`, `0`) | `31.46%` (`0`, `0`) | `21.18%` (`34/98/155`, `abs=2`, `dup=0`) | `0.00%` | `True` |
| `r22_unm_fastcons85` | `18.60%` (`5/15`, `0`) | **`35.56%`** (`0`, `0`) | **`24.20%`** (`38/87/151`, `abs=2`, `dup=0`) | `0.00%` | `True` |
| `ens3_unm_cons2` | `25.00%` (`8/15`, `0`) | `34.15%` (`0`, `0`) | `22.97%` (`34/73/155`, `abs=2`, `dup=0`) | `0.00%` | `True` |
| `r35B128_unm_fastcons85` | `22.45%` (`8/15`, `0`) | `30.51%` (`0`, `0`) | `20.82%` (`33/95/156`, `abs=6`, `dup=0`) | `0.00%` | `True` |

## 3. Integrity & Lock Verification
- Pre-GT Lock (`phase1_round42_pre_gt_lock.json`): `R42_PRE_GT_LOCK_OK raw_files=12 reused=30`, `gt_read_during_inference: false`, `unmerged_peft_verified: true`.
- Training receipts: `armA`/`armB` `wall_s=379.7/381.1`, `peak_mib=4372.9`, `coord_tok=19799`, `lbl_tok=4057`, `fro=0.75154/0.75024`, `base_quantized_weights_unchanged=True`.
- Scorer: `R42_SCORING_OK`.
