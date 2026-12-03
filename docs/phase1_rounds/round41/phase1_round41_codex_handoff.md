# Phase 1 Round 41 (`phase1_round41`) Handoff

## 1. Executive Summary
Round 41 evaluated **Semantic-Focused Token Weighting** (`label=2.5×, coord=1.5×, syntax=0.5×`, normalized by `sel_w.sum()`, unmerged `PeftModel`) and **Multi-Adapter WBF Consensus** on R39's three `gate=True` unmerged adapters (`r22`, `r27`, `r35B128`):

1. **Track 1 — Semantic Token Weighting (`armB_r41_sem_ew15`, `fro=0.81414`, `peak_mib=4372.9`)**:
   - **Cured Single-Pass Absent Hallucinations (`0 / 0` without `fastcons85`)**: Both `armA_unm_ng24` and `armB_unm_ng24` achieved **`0` absent FPs across BOTH `fics_dev6` and `nat6` in raw single-pass `0°` inference**.
   - **New Single-Pass `gate=True` FICS Record**: `armB_unm_ng24` passed `eval_track1` on single-pass `0°` with **`fics_dev6 F1 = 22.22%`** (`10/48/22`, `<48=6/15`, `abs=0`, `present=14.3%`) and **`nat6 F1 = 25.70%`** (`23/39/94`, `abs=0, dup=1`), beating previous single-pass `gate=True` record `r28` (`18.18%`) by **`+4.04` F1 points**! (`armB_unm_fastcons85`: `22.73%` `fics` / `25.84%` `nat6`, `abs=0/0, dup=0`, `gate=True`).
   - Note: `fro(step_128)=0.81414` slightly overshot the `0.745` `nat6` sweet spot (`step_96` is `0.78186`, and `syntax_w=0.75, label_w=2.0, coord_w=1.5` at `lr=1.3e-5` will hit `fro ≈ 0.75`).

2. **Track 2 — Multi-Adapter WBF Consensus (3/3 `gate=True`, `0/0` `abs`, `0` `dup`)**:
   - **`ens3_unm_cons2`** (`r22 + r27 + r35B128`, `votes >= 2`): **`fics F1 = 25.00%`** (`11/45/21`, `<48=8/15`, `abs=0`) + **`nat6 F1 = 34.15%`** (`28/19/89`, **`59.6%` precision**, `abs=0, dup=0`), **`gate=True`** — **highest combined two-suite F1 sum (`59.15%`) of any `gate=True` system**!
   - **`ens2_r22_r27_cons2`**: **`nat6 precision = 65.9%`** (`27/14/90`, `34.18%` F1, `abs=0, dup=0`), `gate=True`.
   - **`ens2_r22_r27_union`**: **All-Time `nat6 TP = 33/117`** (`33/45/84`, `33.85%` F1) + `fics 23.08%` (`12/60/20`, `<48=8/15`), `abs=0/0, dup=0`, `gate=True`.

## 2. Verified Scoreboard (`phase1_round41_qwen3_scored.json`)

| Model | `fics_dev6` F1 (`TP/FP/FN`) | `<48` | `abs` | `pres F1` | `nat6` F1 (`TP/FP/FN`) | `abs` | `dups` | `pres F1` | Gate |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `r28_armA_step128_ng24` | `18.18%` (`8/48/24`) | `5/15` | `2` | `9.8%` | `26.37%` (`24/41/93`) | `0` | `2` | `9.0%` | `True` |
| `r39_r22_unm_fastcons85` | `18.60%` (`8/46/24`) | `5/15` | `0` | `8.3%` | **`35.56%`** (`32/31/85`) | `0` | `0` | `4.3%` | `True` |
| `r39_r27_unm_fastcons85` | **`27.27%`** (`12/44/20`) | **`9/15`** | `0` | `13.3%` | `31.46%` (`28/33/89`) | `0` | `0` | `4.3%` | `True` |
| `r41 armA_unm_ng24` | `21.05%` (`10/53/22`) | `5/15` | **`0`** | `13.3%` | `18.08%` (`16/44/101`) | **`0`** | `2` | `5.3%` | `False` |
| `r41 armA_unm_fastcons85` | `21.05%` (`10/53/22`) | `5/15` | **`0`** | `8.0%` | `18.29%` (`16/42/101`) | **`0`** | **`0`** | `4.0%` | `False` |
| **`r41 armB_unm_ng24`** | `22.22%` (`10/48/22`) | `6/15` | **`0`** | **`14.3%`** | `25.70%` (`23/39/94`) | **`0`** | `1` | `5.4%` | **`True`** |
| `r41 armB_unm_fastcons85` | `22.73%` (`10/46/22`) | `6/15` | **`0`** | `8.3%` | `25.84%` (`23/38/94`) | **`0`** | **`0`** | `3.9%` | **`True`** |
| **`r41 ens3_unm_cons2`** | `25.00%` (`11/45/21`) | `8/15` | **`0`** | `7.1%` | `34.15%` (`28/19/89`) | **`0`** | **`0`** | `4.3%` | **`True`** |
| `r41 ens2_r22_r27_cons2` | `17.65%` (`6/30/26`) | `4/15` | **`0`** | `8.3%` | `34.18%` (`27/14/90`) | **`0`** | **`0`** | `4.3%` | **`True`** |
| `r41 ens2_r22_r27_union` | `23.08%` (`12/60/20`) | `8/15` | **`0`** | `13.3%` | `33.85%` (**`33`**`/45/84`) | **`0`** | **`0`** | `4.3%` | **`True`** |

## 3. Integrity & Lock Verification
- Pre-GT Lock (`phase1_round41_pre_gt_lock.json`): `R41_PRE_GT_LOCK_OK raw_files=14 reused=15`, `gt_read_during_inference: false`, `unmerged_peft_verified: true`.
- Training receipts: `armA`/`armB` `wall_s=376.0/383.0`, `peak_mib=4372.9`, `coord_tok=19799`, `lbl_tok=4057`, `base_quantized_weights_unchanged=True`.
- Scorer: `R41_SCORING_OK`.
