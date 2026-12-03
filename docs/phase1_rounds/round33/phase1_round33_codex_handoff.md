# Phase 1 Round 33 Codex Handoff (Diagnostic Abort)

## Summary
Round 33 (`phase1_round33`) trained `armA_r33_all6_ew10` (`fro=0.64845`, `gn=8.812`) and `armB_r33_all6_ew13` (`fro=0.64455`, `gn=9.676`), and evaluated `armA_step128_ng24` on `fics_dev6` and `nat6`. Inference was cancelled during `armB_step128_ng24` due to WDDM shared-RAM spill (`~350–418s/512tok`) after `armA_step128_ng24` already showed severe absent-refusal collapse.

## Diagnostic Score (`armA_step128_ng24`)
- `fics_dev6`: `3/53/29` (`F1=6.82%`, `<48px=2/15`, `abs_fp=22`)
- `nat6`: `24/37/93` (`F1=26.97%`, `<48px=2/60`, `abs_fp=39`)
- `nat6` per-class: `resistor=19/42/61`, `capacitor=4/16/39`, `ic=1/7/6`, `transistor=0/1/6`, `diode=0/0/3`, `inductor=0/0/2`.

## Root Causes Identified (Fixed in Round 34)
1. **Empty Format Mismatch (`gn=8.812` vs normal `0.76`)**: `build_phase1_round33_protocol.py` wrote `fpic_emp` with `"```json\n[]\n```"` while `fics_emp` (from R19) used `"[]"`, creating a direct gradient conflict that underfit `fro` (`0.64845`) and broke absent refusal (`abs_fp=22/39`).
2. **Broken Cross-Domain Step Pairing & Diluted `fpic_six` Small-Device Ratio**: R33 paired same-domain steps and diluted `fpic_six` `sm_pct` from `73.9%` (R22) to `50.5%`.
3. **Unmerged PEFT WDDM Spill**: Inference ran on unmerged `PeftModel`, spilling into shared CPU RAM; fixed in R34 via `model.merge_and_unload()`.
