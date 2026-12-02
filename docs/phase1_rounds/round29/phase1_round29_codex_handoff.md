# Phase 1 Round 29 Codex Handoff

## Scope & Protocol
- **Track 1 (Visual-Merger & Top-ViT LoRA A/B on R22 `clean256_dense`, `ng24` @512)**:
  - `armA_r29_llm_merger` (`196` LLM + `8` visual merger/deepstack LoRA): `step1_grads=(llm=1.903138, merger=0.194315, vit=0.0)`, `s128_fros={'total': 0.7651, 'llm': 0.75124, 'merger': 0.14498, 'vit': 0.0}`, `wall=635.252s`, `peak=6305.7 MiB`.
  - `armB_r29_llm_merger_vit2` (`196` LLM + `8` merger + `8` ViT blocks 22–23 LoRA): `step1_grads=(llm=1.962176, merger=0.186452, vit=0.448056)`, `s128_fros={'total': 0.83375, 'llm': 0.74784, 'merger': 0.15017, 'vit': 0.33664}`, `wall=688.425s`, `peak=6309.5 MiB`.
  - Both verified `base_quantized_weights_unchanged=True`.
- **Track 2 (Exact `ΔW` Same-Basin Soups + R28 `ew=1.25` 4-Suite Benchmark, `ng24`)**:
  - `soup_r22_r27_5050_ng24`: `merged=196`, `soup_deltaW_fro=0.74354`.
  - `soup_r22_r27_r28_eq3_ng24`: `merged=196`, `soup_deltaW_fro=0.74234`.
  - `r28_armA_step128_ng24_ext` (`fpic_extra6` 18 + `phone2` 6).

## Verified 2-Suite Results (`phase1_round29_qwen3_scored.json` -> `track1_2suite`)

| Model | `fics_dev6` TP/FP/FN | `fics_dev6` F1 | `<48px` | `fics_dev6` abs_fp / dups | `nat6` TP/FP/FN | `nat6` F1 | `nat6` abs_fp / dups | `gate_pass` |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `bf16_base` | `5/69/27` | `9.43%` | `1/15` | `26 / 0` | `24/50/93` | `25.13%` | `62 / 0` | `False` |
| `r17_armB_step128` | `7/65/25` | `13.46%` | `5/15` | `1 / 8` | `27/52/90` | `27.55%` | `0 / 1` | `True` |
| `r28_armA_step128_ng24` (`ew=1.25`) | `8/48/24` | `18.18%` | `5/15` | `2 / 1` | `24/41/93` | `26.37%` | `0 / 2` | **`True`** |
| **`armA_step128_ng24` (`llm+merger`)** | `6/50/26` | `13.64%` | `4/15` | **`2 / 4`** | `24/48/93` | `25.40%` | **`0 / 5`** | **`True`** |
| `armB_step128_ng24` (`llm+merger+vit2`) | `8/41/24` | `19.75%` | `5/15` | `2 / 3` | `21/62/96` | `21.00%` | `0 / 2` | `False` |
| `r22_armA_step128_ng24` (`ew=1.0`) | `8/47/24` | `18.39%` | `5/15` | `4 / 1` | **`32/33/85`** | **`35.16%`** | `0 / 2` | `False` |
| `r27_armA_step128_ng24` (`ew=1.5`) | **`12/46/20`** | **`26.67%`** | **`9/15`** | `4 / 2` | `28/38/89` | `30.60%` | `0 / 6` | `False` |
| `soup_r22_r27_5050_ng24` | `5/58/27` | `10.53%` | `2/15` | `4 / 0` | `24/30/93` | `28.07%` | `14 / 3` | `False` |
| `soup_r22_r27_r28_eq3_ng24` | `5/45/27` | `12.20%` | `3/15` | `4 / 6` | `28/37/89` | `30.77%` | `14 / 4` | `False` |

## Verified 4-Suite Benchmark (`suite4_benchmark`)
- `r22_armA_step128_ng24` (`ew=1.0`): `fics_dev6` `18.39%`, `nat6` **`35.16%`**, `fpic12_combined` **`23.97%` (`38/90/151`, `abs_fp=4`, `dups=3`)**, `phone2` `0.00%`.
- `r28_armA_step128_ng24` (`ew=1.25`, `gate_pass=True`): `fics_dev6` `18.18%`, `nat6` `26.37%`, `fpic12_combined` `18.52%` (`30/105/159`, `abs_fp=14`, `dups=2`), `phone2` `2.20%` (`1/28/61`, `<48px=1/54`).
- `r17_armB_step128` (`gate_pass=True`): `fics_dev6` `13.46%`, `nat6` `27.55%`, `fpic12_combined` `19.53%` (`33/116/156`, `abs_fp=14`, `dups=24`), `phone2` `0.00%`.

## Verification & Artifacts
- Pre-GT Lock: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round29-20261129\phase1_round29_pre_gt_lock.json` (`R29_PRE_GT_LOCK_OK raw_files=10 reused=16`)
- Scored JSON: `C:\Users\Liu\.codex\artifacts\pcb-phase1-round29-20261129\phase1_round29_qwen3_scored.json` (`R29_SCORING_OK`)
- Workspace `git status --short`: clean (empty).
