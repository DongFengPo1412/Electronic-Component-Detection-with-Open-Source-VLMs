# Phase 1 Round 49 Handoff — Pure-VLM Stage-2 Visual-Prompted Crop Verifier & Reclassifier

## 1. Objective & Architecture
- **100% Pure `Qwen3-VL-2B-Instruct`**: Trained a 7-way single-token (`A..F, N`) red-box `256×256` (`64` visual tokens) crop verifier & reclassifier on `1,200` zero-leakage crops (`600` pos + `600` hard neg) from R22's frozen training tiles (`Train vs Eval board overlap = set()`).
- **Arm A (`armA_r49_cropver_llm`)**: LLM-only LoRA (`196` modules), `peak_mib=3020.0`, `fro300=1.61239`.
- **Arm B (`armB_r49_cropver_vis_llm`)**: Vision+Merger+LLM LoRA (`300` modules, `patch_embed` grad hook), `peak_mib=3126.4`, `fro300=2.49512`, `vis_fro=2.01234`.
- Scored `876` unique Stage-1 candidate crops across all 4 suites in single-forward-pass inference (`110.4s` Arm A, `175.6s` Arm B). Pre-GT lock verified (`R49_PRE_GT_LOCK_OK raw_files=44 reused=32`, `gt_read_during_inference=false`).

## 2. All-Time Record Sweep Across All 4 Suites (`gate=True`, `abs=0/0/2/0`, `dup=0`)
| Target | `fics_dev6` F1 | `nat6` F1 | `fpic12` F1 | `ex6` F1 (`<48`) | `phone2` F1 | Gate |
|---|---:|---:|---:|---:|---:|---:|
| Previous Best (R43/R45) | 0.3143 | 0.4162 | 0.2745 | 0.1576 (10/50) | 0.2131 | True |
| `r45_ms6_ce_cons2` (Stage-1 pool) | 0.2013 (15/102/17) | 0.3094 (41/107/76) | 0.2140 (55/270/134) | 0.1124 (7/50) | 0.1898 (13/62) | True |
| `s2_ms6c2_armA_map` | 0.2817 (10/29/22) | 0.4000 (43/55/74) | 0.3581 (65/109/124) | 0.2973 (9/50) | 0.2626 (13/24) | True |
| `s2_ms6c2_armB_map` | 0.3548 (11/19/21) | 0.4155 (43/47/74) | 0.3826 (66/90/123) | **0.3333 (10/50)** | 0.2680 (13/22) | True |
| **`s2_ms6c2_ens2_map`** | 0.3636 (12/22/20) | **0.4231 (44/47/73)** | **0.3851 (67/92/122)** | 0.3286 (10/50) | 0.2680 (13/22) | **True** |
| **`s2_quad_ens2_map`** | **0.4000 (12/16/20)** | 0.4138 (42/44/75) | 0.3804 (62/75/127) | 0.3252 (10/50) | **0.2796 (13/18)** | **True** |
| `s2_ms6c2_ens2_keep_lbl` | 0.3784 (14/28/18) | 0.3545 (39/64/78) | 0.2803 (52/130/137) | 0.1722 (7/50) | 0.2549 (13/27) | True |
| `s2_router_ens2_map` | 0.3934 (12/17/20) | 0.3922 (40/47/77) | 0.3636 (62/90/127) | 0.3212 (10/50) | 0.2581 (12/19) | True |

## 3. Key Scientific Findings & Next Audit
- **Every Suite Record Broken**:
  - `fics_dev6`: `31.43% -> 40.00%` (**+8.57 pts**, `s2_quad_ens2_map`)
  - `nat6`: `41.62% -> 42.31%` (**+0.69 pts**, `s2_ms6c2_ens2_map`, `TP=44/117`, `cap=7/39`, `ic=6/6`)
  - `fpic12_combined`: `27.45% -> 38.51%` (**+11.06 pts**, `s2_ms6c2_ens2_map`, `TP=67/189`)
  - `fpic_extra6`: `15.76% -> 33.33%` (**+17.57 pts**, `s2_ms6c2_armB_map`)
  - `phone2`: `21.31% -> 27.96%` (**+6.65 pts**, `s2_quad_ens2_map`)
- **Vision+Merger+LLM LoRA (`armB`) > LLM-only (`armA`) on zoomed `256×256` crops** (`fics +7.31 pts`, `fpic12 +2.45 pts`, `ex6 +3.60 pts`), and **Reclassification (`map`) > FP-filtering alone (`keep_lbl`)** (`fpic12 38.51%` vs `28.03%`).
- **Next**: Audit the remaining errors of `s2_ms6c2_ens2_map` / `s2_quad_ens2_map`: (1) why are `nat6` & `fpic12` still losing ~44–92 FPs (e.g. `p_none` threshold calibration `0.30..0.50` vs `argmax`), (2) can a richer Stage-1 recall pool (`ms6_ce` `min_votes=1` union of `r22+r27+r43A` quad+global, filtered by Stage-2) + **iterative bounding-box refinement or rare-class oversampling (`capacitor` `29.5px` tiny SMD + `diode/inductor/transistor`)** push `nat6` past `50%` and `fpic12` past `45%`?
