# Phase 1 Round 48 Handoff — First Multimodal Vision + DeepStack-Merger + LLM LoRA

## 1. Setup
- R22 dense 256-sample schedule, `ew=1.5`, `r=16/α=32`, `lr 1.5e-5→3e-6`, seed `20261122` (same recipe as R27, only the LoRA target set changes).
- Arm A `armA_r48_llm_merger_ew15`: LLM + 4 mergers (204 modules, 8 visual). `peak_mib=4702.8`, `fro128=0.76606`, `vis_fro=0.14582`.
- Arm B `armB_r48_llm_vis_all_ew15`: LLM + 4 mergers + all 24 ViT blocks (300 modules, 104 visual). `peak_mib=4742.3`, `fro128=0.96597`, `vis_fro=0.62461`.
- Visual gradients checked at step 1 for both arms; `base_quantized_weights_unchanged=True`.
- Lock: `R48_PRE_GT_LOCK_OK raw_files=18 reused=23`.

## 2. Track 1 results
| Target | fics F1 (TP/FP/FN) | nat6 F1 (TP/FP/FN) | Gate |
|---|---:|---:|---:|
| `r43_r27_tok768_fc85` (LLM-only reference) | 0.2453 (13/61/19) | 0.3235 (33/54/84) | True |
| `r43_ens4_tok768_cons2` (record) | 0.2308 | **0.4162** | True |
| `r43_ens4_tok768_cons3` (record) | **0.3143** | 0.3478 | True |
| `r48A_tok768_fc85` | 0.1719 (11/85/21) | 0.2115 (22/69/95) | False |
| `r48B_tok768_fc85` | 0.1579 (9/73/23) | 0.2949 (32/68/85) | True |
| `ens2_vis_tok768_cons2` | 0.2812 (9/23/23) | 0.2675 (21/19/96) | True |
| `ens4_llm_vis_cons2` | 0.2424 (12/55/20) | 0.3911 (35/27/82) | True |
| `ens4_llm_vis_cons3` | 0.2195 (9/41/23) | 0.3766 (29/8/88, 78.4% prec) | True |
| `ens5_llm_vis_cons3` | 0.2500 (11/45/21) | 0.3735 (31/18/86) | True |

Per-class nat6 (TP/GT): capacitor stays at 1–3/39 in every arm (r27 2, r48A 1, r48B 3).

## 3. Conclusion
- **Negative result:** adding LoRA to the vision tower or mergers did not help. Both arms are worse than the LLM-only R27 recipe on both suites. Arm A (mergers only) lost the most on nat6 (−11 pts).
- With 256 training samples, adapting the visual side adds noise rather than useful features. The capacitor recall bottleneck (≈2/39) is unchanged, so it is not caused by a frozen ViT.
- No new records. The best results are still R43 (`fics 31.43%`, `nat6 41.62%`) and R45 (`fpic12 27.45%`, `phone2 21.31%`).
- Next: the capacitor recall gap is the dominant error mode. It needs to be addressed through the data and labels: audit capacitor appearance in the training tiles against nat6, and check label quality.
