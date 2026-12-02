# Phase 1 Round 30 Codex Handoff

## Scope & Protocol
- **Track 1 (High-Capacity Rank & Clean 2-Epoch Training on R22 `clean256_dense`, `ng24` @512)**:
  - `armA_r30_r32_a64`: `r=32, lora_alpha=64, lr=1.5e-5->3e-6, 128` updates (`wall=648.926s, peak=6040.2 MiB, s96_fro=0.8378, s128_fro=0.88064`).
  - `armB_r30_2ep_lr1e5`: 2-epoch (`256` updates, `r=16, alpha=32, lr=1.0e-5->1.5e-6, wd=0.01`, `wall=1350.016s, peak=6030.3 MiB, s192_fro=0.78976, s256_fro=0.82326`).
  - Both verified `base_quantized_weights_unchanged=True`.
- **Track 2 (Token Budget `@768` / `@1024` WITH `ng24`)**:
  - `r22_armA_step128_ng24_tok768`, `r22_armA_step128_ng24_tok1024`, `r27_armA_step128_ng24_tok768`.

## Verified 2-Suite Results (`phase1_round30_qwen3_scored.json`)

| Model | `fics_dev6` TP/FP/FN | `fics_dev6` F1 | `<48px` | `fics_dev6` abs_fp / dups | `nat6` TP/FP/FN | `nat6` F1 | `nat6` abs_fp / dups | `gate_pass` |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `bf16_base` | `5/69/27` | `9.43%` | `1/15` | `26 / 0` | `24/50/93` | `25.13%` | `62 / 0` | `False` |
| `r17_armB_step128` | `7/65/25` | `13.46%` | `5/15` | `1 / 8` | `27/52/90` | `27.55%` | `0 / 1` | `True` |
| `r28_armA_step128_ng24` | `8/48/24` | `18.18%` | `5/15` | `2 / 1` | `24/41/93` | `26.37%` | `0 / 2` | **`True`** |
| `r22_armA_step128_ng24` (`@512`) | `8/47/24` | `18.39%` | `5/15` | `4 / 1` | `32/33/85` | **`35.16%`** | `0 / 2` | `False` |
| `r27_armA_step128_ng24` (`@512`) | `12/46/20` | **`26.67%`** | **`9/15`** | `4 / 2` | `28/38/89` | `30.60%` | `0 / 6` | `False` |
| `armA_step128_ng24` (`r=32`) | `10/53/22` | `21.05%` | `7/15` | **`0 / 0`** | `18/62/99` | `18.27%` | **`0 / 0`** | `False` |
| `armB_step256_ng24` (`2-ep`) | `12/52/20` | `25.00%` | `9/15` | `3 / 0` | `20/61/97` | `20.20%` | `0 / 1` | `False` |
| `r22_armA_step128_ng24_tok768` | `9/66/23` | `16.82%` | `5/15` | `4 / 1` | **`35/54/82`** | `33.98%` | `0 / 2` | `False` |
| `r22_armA_step128_ng24_tok1024` | `9/87/23` | `14.06%` | `5/15` | `4 / 2` | `35/68/82` | `31.82%` | `0 / 2` | `False` |
| `r27_armA_step128_ng24_tok768` | **`13/63/19`** | `24.07%` | **`9/15`** | `4 / 2` | `33/59/84` | `31.58%` | `0 / 6` | `False` |

## Key Findings
1. **Token Budget `@768` / `@1024` with `ng24`**: `r22_tok768` raised `nat6` TP to an all-time high `35/117` (from `32`) and `r27_tok768` raised `nat6` F1 (`30.60% -> 31.58%`, `33` TP) & `fics_dev6` TP (`12 -> 13`), but `@1024` added `0` TP and `+14` FP. `512` remains the best F1 precision-recall knee for `r22`.
2. **Trust-Region `ΔW_fro ≈ 0.71–0.75` Confirmed Again**: `r=32` (`fro=0.88064`) achieved `abs_fp=0, dups=0` on BOTH suites and `21.05%` on `fics_dev6`, and `2-epoch` (`fro=0.82326`) hit `25.00%` (`<48px=9/15`) on `fics_dev6`, but both overshot `fro=0.75` and overfit `nat6` (`18.27%` / `20.20%`).

## Verification & Artifacts
- Pre-GT Lock: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round30-20261129\phase1_round30_pre_gt_lock.json` (`R30_PRE_GT_LOCK_OK raw_files=10 reused=13`)
- Scored JSON: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round30-20261129\phase1_round30_qwen3_scored.json` (`R30_SCORING_OK`)
- Workspace `git status --short`: clean (empty).
