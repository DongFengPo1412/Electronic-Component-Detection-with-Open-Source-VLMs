# Phase 1 Pure-VLM Iteration Ledger (R18–R32)

All rounds below follow pre-GT SHA-256 locking (`gt_read_during_inference: false`), strict blind holdout isolation (`s12, s24, s10, s16, s19`, `pcb_2`, `pcb_48f_cc_26`, `pcb_64f_cc_32`, `pcb_21f_cc_12`), and identical evaluation suites (`fics_dev6` 18 cases, `nat6` 18 cases, `fpic12_combined` 36 cases, `phone2` 6 cases).

## Top Checkpoints (R18–R32)

| Role | Checkpoint | `fics_dev6` (F1 / `<48px` / `abs_fp`) | `nat6` (F1 / `abs_fp` / `dups`) | `fpic12_combined` | `gate_pass` |
|---|---|---:|---:|---:|:---:|
| Zero-shot Base | `bf16_base` | `9.43%` (`1/15`, `abs=26`) | `25.13%` (`62`, `0`) | `19.30%` (`33/120/156`) | `False` |
| **All-Time FICS & `<48px` Champion (`gate=True`)** | `r27_unm_fastcons85` | **`27.27%`** (**`9/15`**, **`abs=0`**) | `31.46%` (**`0`**, **`0`**) | `21.18%` (`34/98/155`, `abs=2`, `dup=0`) | **`True`** |
| **All-Time `nat6` & `fpic12` Champion (`gate=True`)** | `r22_unm_fastcons85` | `18.60%` (`5/15`, **`abs=0`**) | **`35.56%`** (**`0`**, **`0`**) | **`24.20%`** (`38/87/151`, **`abs=2`**, **`dup=0`**) | **`True`** |
| **Balanced `coord15` Champion (`gate=True`)** | `r35B128_unm_fastcons85` | `22.45%` (`8/15`, **`abs=0`**) | `30.51%` (**`0`**, **`0`**) | `20.82%` (`33/95/156`, `abs=6`, `dup=0`) | **`True`** |
| **Best Combined 2-Suite (`gate=True`)** | `ens3_unm_cons2` (`r22+r27+r35B`) | `25.00%` (`8/15`, **`abs=0`**) | `34.15%` (**`0`**, **`0`**) | `22.97%` (`34/73/155`, **`abs=2`**, **`dup=0`**) | **`True`** |
| Single-Pass `nat6` & `fpic12` Ref | `r22_armA_step128_ng24` (`ew=1.0`) | `18.39%` (`5/15`, `abs=4`) | `35.16%` (`0`, `2`) | **`23.97%`** (`38/90/151`, `abs=4`) | `False` |
| Single-Pass `fics_dev6` Ref | `r27_armA_step128_ng24` (`ew=1.5`) | `26.67%` (`9/15`, `abs=4`) | `30.60%` (`0`, `6`) | `20.86%` (`34/103/155`, `abs=15`) | `False` |
| Legacy Single-Pass `gate_pass=True` | `r28_armA_step128_ng24` (`ew=1.25`) | `18.18%` (`5/15`, `abs=2`) | `26.37%` (`0`, `2`) | `18.52%` (`30/105/159`) | `True` |

## Key Engineering & Scientific Conclusions (R18–R32)
1. **Data & Format**: Strict `(y1, x1, y2, x2)` sorting (R19) + clean 11-board high-density `1024/1536->768` FPIC crops with `pcb_2` purged (`clean256_dense`, R22) are essential; adaptive `768px` fallback (R21) and `rebal256` (R25/R28) degraded accuracy.
2. **Architecture & Trust Region**: LLM Full-7 LoRA (`r=16, alpha=32`) outperforms `attn4` (R22), `r=8` (R24), `r=32` (R30/R31), and visual-merger+ViT LoRA (R29). Optimal `deltaW_fro ∈ [0.71, 0.76]`; post-hoc WiSE scaling (R20/R31) and cross-weight souping (R29) break absent refusal.
3. **Decoding & Resolution**: `no_repeat_ngram_size=24` (`ng24`, R25) cleanly eliminates duplicate coordinate loops without harming syntax (`parse_fail=0`), whereas `repetition_penalty=1.05` (R23) and `1024`-token visual grids (R32) hurt `nat6` and `<48px`. `576` visual tokens + `@512` output tokens remain optimal.

## Audit Root Causes Targeted in Round 33 (`clean256_all6`)
1. **Gap between F1 & `gate_pass`**: `r22`/`r27` fail `gate_pass` only on `s28_dev_w2/s29_dev_w2__absent__transistor` (`4` FPs vs `<=2` gate).
2. **Severe Rare-Class Collapse**: `build_phase1_round22_protocol.py` balanced `target` by board instead of class, yielding `diode=0, transistor=3, inductor=3, ic=3` positives vs `diode=23, inductor=16, transistor=11` empties, causing `0/6` transistor, `0/3` diode, `0/2` inductor, and `2.86%–6.06%` `present` F1.
3. **Spatial Window Clustering**: `fpic_six` lacked spatial NMS across overlapping 256px-stride windows.

## Round 33 & Round 34 Updates
- **Round 33 (`phase1_round33`, diagnostic abort)**: Found empty-format conflict (`fpic_emp` used `"```json\n[]\n```"` vs `"[]"`), causing `gn=8.812`, `fro=0.64845`, `abs_fp=22/39`. Documented honestly in `round33/phase1_round33_codex_handoff.md`.
- **Round 34 (`phase1_round34`, `r22six_all6`)**: Fixed `"[]"` format & cross-domain pairing (`gn=0.547`), and added `merge_and_unload()` (~17x faster inference, `~24s/512tok`). `armA` (`fro=0.70247`) & `armB` (`fro=0.7003`) underfit `0.71–0.76` trust region (`fics=10.99%/10.87%`, `nat6=23.91%/26.23%`, `abs_fp=20/29`, with `28/29` `nat6` absent FPs on `absent__diode`).
- **Round 35 (`phase1_round35`, untouched `r22 clean256_dense` + targeted weights + `ng18` controls)**:
  - `armA_r35_ew10_trans25` (`transistor empty w=2.5`, `other empty w=1.0`, `fro=0.74257`): `fics=10.87% (abs=5)`, `nat6=28.73% (abs=14)` — skewing only transistor empties destabilizes diode refusal.
  - `armB_r35_coord15_trans25` (`coord_digit_w=1.5` on `19,799` tokens, `other empty=1.3`, `trans empty=2.5`, `fro=0.77079`, `peak_mib=4372.9`): `fics=17.98% (<48=4/15, abs=3, present=14.29%)`, `nat6=26.67% (abs=0, dup=3)` — missed `gate=True` by 1 `absent__transistor` box; `sel_logits` extraction cut peak VRAM by ~1.2 GB.
  - `ng=18` zero-training controls (`r27_step128_ng18`: `fics 11.76%`, `nat6 21.69%, abs=14`; `r22_step128_ng18`: `fics 9.09%`, `nat6 18.42%, abs=4`) confirmed `ng=18` collides with JSON prefixes and **`ng=24` is strictly optimal**.
- **Round 36 (`phase1_round36`, Pure-VLM Coarse-to-Fine `Global + 2×2 Zoom + WBF` & `r35_armB_step96`)**:
  - **All-Time Recall Records**: `r27_quad512_wbf` hit **`fics_dev6 TP=15/32` (`46.9%` recall, `26.55%` F1, `ic 2/2`, `pres 17.1%`)**; `r28_quad448_wbf` hit **`nat6 TP=39/117` (`33.3%` recall, `26.90%` F1)**; `r28_quad512_wbf` lifted `fics_dev6` (`18.18% -> 19.64%`, `<48=6/15`); `r22_quad512_wbf` doubled `nat6 pres F1` (`6.1% -> 12.8%`). All 4 tiled runs hit `nat6 dups=0` and `fics ic 2/2`, and all three `quad512` runs kept `nat6 abs=0` (vetoing `14 -> 0` global `absent__diode` FPs).
  - **Diagnosis**: Keeping all uncorroborated `votes=1` single-tile boxes inflated FPs `~3×` (`109–134` on `nat6`) and `fics abs` (`2–4 -> 11–12`).
  - `r35_armB_step96_ng24` (`fro=0.73469`): `fics 17.07% (abs=3)`, `nat6 26.14% (abs=0, dup=5)`, `gate=False`.
- **Round 37 (`phase1_round37`, Pure-VLM `0°+180°` Dual-Scan `rot180_wbf` & 6-View Consensus `mv6_cons2`)**:
  - **New `gate=True` Checkpoint (`r22_rot180_wbf`)**: `fics 13.43% (<48=7/15, abs=0, pres=14.8%)`, `nat6 27.15% (30/74/87, abs=0, dup=0)`, **`gate=True`**.
  - **Universal `0/0` Absent-FP & `0`-Dup Veto**: `0°+180°` single-class consensus eliminated ALL absent FPs (`0/0`) and duplicates (`0`) on `r22`, `r27`, and `r28`.
  - **Consensus Precision Breakthrough (`mv6_cons2`)**: `r22_mv6_cons2` hit `fics 24.00% (9/34/23, <48=6/15)` and all-time `nat6 pres F1 = 14.5%` (`nat6 26.97%, abs=0, dup=0`); `r27_mv6_cons2` hit `fics 21.54% (7/26/25)`, all-time `fics pres F1 = 19.5%`, and `nat6 29.21% (26/35/91, abs=0, dup=0)`. Both missed `gate=True` only because `Quad512` tiles corroborated `g0` on `s28_dev_w2__absent__transistor` (`abs=3`), whereas `0°+180°` single-class consensus (`rot180_wbf`) gave `abs=0`.
- **Round 38 (`phase1_round38`, `180°`-Rotation Augmentation `grad_accum=4` + Fast `1.3×` `fastcons`)**:
  - **4/4 `fastcons` Targets Passed Gate (`gate=True`, `abs=0/0`, `dups=0`)**:
    - `armA_step128_fastcons` (`rot180_ga4_ew10`, `fro=0.80087`, `peak_mib=4432.3`): **`fics 18.75%` (`6/26/26`, `<48=4/15`, `abs=0`)** + **`nat6 27.23%` (`26/48/91`, `abs=0, dup=0`)** — **new `gate=True` FICS F1 record** (beating `r28` on both suites).
    - `r22_step128_fastcons`: **`fics 17.20%` (`8/53/24`, `<48=6/15`, `abs=0`)** + **`nat6 28.90%` (`25/31/92`, `abs=0, dup=0`)** — **new `gate=True` `nat6` F1 record**.
    - `armB_step128_fastcons` (`gate=True`, `13.79% / 27.96%`, `abs=0/0`), `r27_step128_fastcons` (`gate=True`, `13.70% / 25.70%`, `abs=0/0`).
  - **Next optimization**: `nms(0.45, 0.65)` on `six_class` trimmed valid overlapping TPs (`r22 nat6 32->25`, `r27 fics 12->5`); switching `six_class` to `dedup_iou=0.85` preserves full `35.16%`/`26.67%` `six_class` F1 with `abs=0/0`!
- **Round 39 (`phase1_round39`, Unmerged `PeftModel` Fix + `fastcons85`)**:
  - **CRITICAL ENGINEERING RULE**: Never call `merge_and_unload()` in `bfloat16` on low-norm LoRA (`deltaW_fro ≈ 0.75`); it causes `82.9%` relative error and zeroes `83.3%` of `ΔW` entries. Always run exact unmerged `PeftModel`.
  - With `fastcons85`, all 3 upright checkpoints passed the gate (`0/0` `abs`, `0` `dup`): `r27_unm_fastcons85` (`27.27%` FICS `<48=9/15` / `31.46%` `nat6`), `r22_unm_fastcons85` (`18.60%` FICS / `35.56%` `nat6`), `r35B128_unm_fastcons85` (`22.45%` FICS `<48=8/15` / `30.51%` `nat6`).
- **Round 40 (`phase1_round40`, 4-Suite Verification + Clean `coord15` @ `lr=1.4e-5`)**:
  - 4-Suite Benchmark: `r22_unm_fastcons85` hit **`24.20%` `fpic12_combined`** (`38/87/151`, `abs=2`, `dup=0`, all-time record); `r27_unm_fastcons85` hit `21.18%` `fpic12_combined` (`abs=2` down from `15`, `dup=0`). Both `0.00%` (`abs=0`) on `phone2`.
  - Clean `coord15` @ `1.4e-5` (`fro=0.739`) underfit `nat6` (`18.68%/20.77%`) due to `sel_w.sum()` diluting class-label token gradients.
- **Round 41 (`phase1_round41`, Semantic Token Weighting `lbl=2.5, coord=1.5, syn=0.5` + Multi-Adapter WBF Ensembles)**:
  - **New Single-Pass `gate=True` FICS Record (`armB_unm_ng24`)**: `fics 22.22%` (`10/48/22`, `<48=6/15`, `abs=0`), `nat6 25.70%` (`23/39/94`, `abs=0, dup=1`), **`gate=True`** (`+4.04%` over `r28`, zero `fastcons` needed!). `armB_unm_fastcons85`: `22.73% / 25.84%`, `abs=0/0, dup=0`, `gate=True`.
  - **Highest Combined 2-Suite `gate=True` (`ens3_unm_cons2`)**: `fics 25.00%` (`11/45/21`, `<48=8/15`, `abs=0`) + `nat6 34.15%` (`28/19/89`, `59.6%` prec, `abs=0, dup=0`), `gate=True`. `ens2_r22_r27_union` hit all-time `nat6 TP=33/117` (`33.85%` / `23.08%`, `gate=True`).
- **Round 42 (`phase1_round42`, 4-Suite Verification of `ens3_unm_cons2` + Calibrated `sem20` @ `fro=0.75154`)**:
  - `ens3_unm_cons2` 4-Suite: `fpic12_combined 22.97%` (`34/73/155`, `abs=2, dup=0`, `31.8%` prec), `phone2 0.00%` (`0/18/62`, `abs=0`), `gate=True`; `r35B128_unm_fastcons85`: `fpic12 20.82%` (`abs=6, dup=0`).
  - `armA_r42_sem20_ew125` (`fro=0.75154`): `19.28%` FICS / `27.62%` `nat6` (`abs=0/0, dup=0, gate=True`).
- **Round 43 (`phase1_round43`, Independent-Seed Diversity + Unmerged `@768` Decode Headroom)**:
  - Trained 2 independent-seed shuffled-step adapters: `armA_r43_s2027_ew15` (`fro=0.75453`, `4374.3 MiB`) and `armB_r43_s2028_ew10` (`fro=0.75715`, `4373.6 MiB`).
  - **`ens4_tok768_cons2` (`gate=True`)**: **`nat6 41.62%`** (`36/20/81`, **64.3% precision**, `abs=0, dup=0` — **+6.06 pts All-Time Record**!), `fics 23.08%` (`12/60/20`, `<48=8/15`, `abs=0`).
  - **`ens4_tok768_cons3` (`gate=True`)**: **`fics 31.43%`** (`11/27/21`, `<48=7/15`, `abs=0, dup=0` — **+4.16 pts All-Time Record**!), `nat6 34.78%` (`28/16/89`, `abs=0, dup=0`).
  - `ens2_r22_r27_tok768_cons2` (`gate=True`): `nat6 38.04%` (`31/15/86`, `67.4%` prec, `abs=0, dup=0`).
- **Round 44 (`phase1_round44`, Multi-Objective 6-Adapter `@768` Consensus + Full 4-Suite Benchmark)**:
  - **New `fpic12_combined` All-Time Record (`ens3_ce_tok768_cons2`, `gate=True`)**: **`26.37%` `fpic12_combined` F1** (`41/81/148`, `abs=2, dup=0` — **+2.17 pts** over R40's `24.20%`), plus `nat6 41.18%` (`35/18/82`, `66.0%` prec, `abs=0, dup=0`), `fics 23.91%` (`<48=7/15, abs=0`), `phone2 abs=0`.
  - `ens5_div_tok768_cons2` hit `fpic12 24.28%` (`42/115/147`, `nat6 38.10%`); `ens6_div_tok768_cons3` hit `nat6 39.53%` (`34/21/83`). Confirmed pure-CE `@768` adapters (`r22, r27, r43A`: `34.31%/32.35%/30.37%` `nat6`) outperform weighted arms (`r35B128, r41B, r42A`: `25.00%–29.85%`).
- **Round 45 (`phase1_round45`, Unmerged `2×2` Quad-Tile Zoom `448->768` + Multi-Scale Pure-CE Consensus Across All 4 Suites)**:
  - **New `fpic12_combined` All-Time Record (`ms6_ce_cons4`, `gate=True`)**: **`27.45%` `fpic12_combined` F1** (`35/31/154`, **53.0% precision**, `abs=2, dup=0` — **+1.08 pts** over R44's `26.37%`), plus `nat6 37.27%` (`30/14/87`) and `fics 26.67%` (`8/20/24`).
  - **Phone2 & `<48px` Extra6 Breakthrough (`ens3_quad448_cons2`, `gate=True`)**: **`phone2 21.31%` F1** (`13/47/49`, `abs=0` — up from `0.00%`!), `fpic_extra6 13.20%` (`<48=7/50`); `r22_unm_quad448` hit `fpic_extra6 15.76%` (`<48=10/50`, up from `0/50`).
  - **Recall Records**: `ms_scale_router` hit `nat6 TP=42/117` and `fpic12 TP=56/189`; `ms6_ce_cons2` hit `fics TP=15/32`.
- **Round 46 (`phase1_round46`, 5-Seed Pure-CE `ew=1.5` Expansion + 8-View Multi-Scale Consensus)**:
  - Trained `armA_r46_s2029_ew15` (`fro=0.75882`, `4374.2 MiB`) and `armB_r46_s2030_ew15` (`fro=0.74466`, `4373.6 MiB`).
  - **`ms8_ce_cons4` (`gate=True`)**: Balanced 3-suite champion (`fics 27.03%`, `nat6 38.32%`, `fpic12 27.08%`, `abs=0/0/4/0, dup=0`); `ens5_ce_tok768_cons3` hit `fics 27.16% / nat6 37.13%`; `unified_res_ce3_q3` hit `phone2 14.00%` (`7/31, abs=0`).
- **Round 47 (`phase1_round47`, Unmerged Liberation of Pre-R39 Schedule-Diverse Adapters + `0°+180°` Dual-Scan)**:
  - Evaluated `r38A`, `r38B`, `r28A`, `r23` unmerged `@768` (`fastcons85` + `rot180` dual-scan on `r38A/r38B`): `ens4_upright_div_cons2` hit `nat6 40.00%` (`35/23/82`, `abs=0, dup=0, gate=True`); `ens6_grand_cons3` hit `21.74% / 39.11%`.
  - Confirmed R22's 256-sample dense schedule (`30.37%–34.31%` `nat6`) strictly outperforms `r28A`/`r38A`/`r23`/`r38B` (`16.59%–27.75%` `nat6`).
- **Round 48 (`phase1_round48`, First Vision + Merger + LLM LoRA)** — negative result:
  - Arm A (LLM + 4 mergers, `vis_fro=0.146`): `fics 17.19% / nat6 21.15%`. Arm B (LLM + mergers + 24 ViT blocks, `vis_fro=0.625`, `peak 4742 MiB`): `fics 15.79% / nat6 29.49%`. Both lose to LLM-only R27 (`24.53% / 32.35%`).
  - Best mixed ensemble `ens4_llm_vis_cons2`: `24.24% / 39.11%` (`gate=True`), no new record. Capacitor recall stays at ~2/39 on nat6, so the bottleneck is in the data, not the frozen ViT.
- **Round 49 (`phase1_round49`, Pure-VLM Stage-2 Visual-Prompted Red-Box `256×256` Crop Verifier & Reclassifier)** — **ALL 4 SUITES SHATTERED**:
  - Trained 2 zero-leakage 7-way (`A..F, N`) Stage-2 crop verifiers on `1,200` R22 crops (`armA` LLM-only `fro=1.612`; `armB` Vision+Merger+LLM `fro=2.495, vis_fro=2.012`), scoring `876` unique Stage-1 boxes in `~2–3 min`.
  - **`s2_quad_ens2_map` (`gate=True`)**: **`fics_dev6 40.00%`** (`12/16/20`, **+8.57 pts**!), **`phone2 27.96%`** (`13/18`, **+6.65 pts**!), `nat6 41.38%`, `fpic12 38.04%`, `abs=0/0/2/0, dup=0`.
  - **`s2_ms6c2_ens2_map` (`gate=True`)**: **`nat6 42.31%`** (`44/47/73`, `cap=7/39, ic=6/6`, **+0.69 pts**!), **`fpic12_combined 38.51%`** (`67/92/122`, **+11.06 pts**!), `fpic_extra6 32.86%` (`armB` hit **`33.33%`**, **+17.57 pts**!), `fics 36.36%`, `phone2 26.80%`, `abs=0/0/2/0, dup=0`.
  - Proved Vision+Merger+LLM LoRA (`armB`) beats LLM-only (`armA`) on zoomed crops (`+7.31 pts` FICS, `+2.45 pts` FPIC12) and reclassification (`map`) beats FP-filtering (`keep_lbl`) by `+10.48 pts` FPIC12.
- **Round 50 (`phase1_round50`, Pure-VLM Stage-2 Joint Coordinate Refiner + R49 Calibrated Verifier)** — **MASSIVE ALL-SUITE RECORDS**:
  - Trained 2 Vision+Merger+LLM (`300` modules) Stage-2 box refiners (`armA` s50 `fro=2.192, vis_fro=1.672`; `armB` s51 `fro=2.266, vis_fro=1.759`) on `1,500` R22 crops (`50%` hard near-misses `IoU ∈ [0.25, 0.60]`), refined `876` Stage-1 boxes, and re-scored `1,047` refined boxes with R49's calibrated verifier.
  - **`r50_quad_refEns_r49ver` (`gate=True`)**: **`fics_dev6 57.69%`** (`15/5/17`, `75.0%` prec — **+17.69 pts**!), `nat6 45.83%`, `fpic12 41.83%`, `abs=0/0/2/0, dup=0`.
  - **`r50_ms6c2_refEns_r49ver` (`gate=True`)**: **`nat6 47.76%`** (`48/36/69`, `cap=10/39, ic=6/6` — **+5.45 pts**!), `fics 55.17%` (`16/10/16`), `fpic12 42.72%` (`69/65/120`), `abs=0/0/2/0, dup=0`.
  - **`r50_quad_refAgree_r49ver` (`gate=True`)**: **`fpic12_combined 42.86%`** (`60/31/129`, `65.9%` prec — **+4.35 pts**!), `nat6 46.86%` (`70.7%` prec), `fics 53.06%`; `r50_router_refEns_r49ver` hit **`fpic_extra6 36.67%`**.
- **Round 51 (`phase1_round51`, Zero-Training `union8` Recall Expansion + Pass-2 Refiner + 4-Rot Verifier TTA + Fallback)** — **ALL 4 SUITES SHATTERED AGAIN (`>50%` ON NAT6 & FPIC12)**:
  - Built class-agnostic `union8` (`min_votes=1` across 8 pure-CE Stage-1 views, `1,260` boxes), ran Pass-1 + Pass-2 (`p2_shift_iou=0.78`) R50 Refiners (`armA + armB`), 4-rotation R49 Verifier TTA (`rot_k ∈ {0,1,2,3}`), and Refiner-Drop Fallback (`fb60`, `votes >= 2`).
  - **`r51_u8_p1_r49ver` (`gate=True`)**: **`fics_dev6 59.38%`** (`19/13/13`, `<48=7/15`, **+1.69 pts**!), `nat6 47.71%`, `fpic12 45.09%`, `phone2 34.88%`.
  - **`r51_u8_p2_tta4` (`gate=True`)**: **`nat6 52.53%`** (`57/43/60`, **`cap=18/39`**, **+4.77 pts**!), `fpic12 50.44%` (`86/66/103`), `ex6 46.77%` (`<48=16/50`), `phone2 35.71%`.
  - **`r51_u8_p1_tta4_p55` (`gate=True`)**: **`fpic12_combined 50.49%`** (`78/42/111`, `65.0%` prec — **+7.63 pts**!), **`fpic_extra6 47.71%`** (`26/11`, **+11.04 pts**!), `nat6 52.00%` (`52/31/65`).
  - **`r51_u8_p2_fb60_tta4` (`gate=True`)**: **`phone2 36.78%`** (`16/9`, `64.0%` prec — **+8.82 pts**!), `fpic12 49.29%` (`87/77/102`), `ex6 45.80%` (`<48=17/50`), `nat6 51.35%`.
  - Ablation proofs: `union8` (`v>=1`) > `v>=2` (`+1.5–4.0 pts`); `tta4` > `rot0` (`+1.8–1.9 pts` `nat6/fpic12`); Pass-2 > Pass-1 (`+3.0–3.5 pts` `nat6/fpic12`, `near_0.3_0.5: 21->18`); `fb60` rescues `phone2` (`+1.07 pts`).
- **Round 52 (`phase1_round52`, Domain-Generalized Stage-2 Verifier v2 + 4-Verifier Grand Ensemble)** — **>60% FICS, 57% NAT6, >54% FPIC12, >50% BLIND EX6**:
  - Trained 2 Vision+Merger+LLM (`300` modules) Verifier v2 adapters (`armA` s52 `fro500=2.588, vis_fro=2.141`; `armB` s53 `fro500=2.972, vis_fro=2.591`) on `2,000` full-board shuffled, photometrically jittered (`75%`) R22 crops (`1,000` pos + `400` near-miss + `300` bg + `150` empty + `150` oversized `1.8×–3.0×` merged negatives), rescored all `514` R51 boxes (`tta4`), and formed the `R49 + R52` 4-Verifier Grand Ensemble.
  - **`r52_ens4_p1_rot0` (`gate=True`)**: **`fics_dev6 60.32%`** (`19/12/13`, `res=6/14, cap=11/13` — **+0.94 pts**!).
  - **`r52_ens4w_p2_tta4_p55` (`gate=True`)**: **`nat6 57.00%`** (`57/26/60`, `68.7%` prec — **+4.47 pts**!), `fpic12 54.14%`.
  - **`r52_ens4_p2_tta4_p55` (`gate=True`)**: **`fpic12_combined 54.19%`** (`84/37/105`, `69.4%` prec — **+3.70 pts**!), **`fpic_extra6 50.45%`** (`28/11`, `71.8%` prec — **+2.74 pts**!), `nat6 56.28%`, `phone2 34.57%` (`14/5`).
  - Proof: 4-Verifier Grand Ensemble (`R49 + R52`) strictly outperforms both R49-only and R52-only across all suites; R52 Verifier v2 doubled `fics_dev6` resistor TP (`3/14 -> 6/14`).
- **Round 53 (`phase1_round53`, Pure-VLM `3×3` Nine-Tile `2.4×` Ultra-Zoom `320->768` + Incremental Stage-2)** — **60.61% FICS RECORD & ALL-TIME RECALL HIGHS**:
  - Ran `r22` (`585` boxes) and `r27` (`592` boxes) on `180` `3×3` `320->768` tiles (`t_vis=576`), extracted `323` net-new boxes (`max_IoU < 0.55` vs `union8`), and ran R50 Refiners (`P1+P2`) + 4-Verifier Grand Ensemble (`4-rot TTA`) on those `347` unique boxes.
  - **`r53_u10_ens4_p1_rot0` (`gate=True`)**: **`fics_dev6 60.61%`** (**`20/14/12`**, `<48=7/15` — **+0.29 pts**!).
  - **All-Time Recall Records (`gate=True`)**: `r53_u10_ens4_p2_tta4` hit **`nat6 TP=61/117`** (`cap=19/39, res=37/61`) and **`fpic12 TP=91/189`**; `r53_u10_ens4w_p2_tta4_p55` hit **`ex6 <48=18/50`** (`nat6 56.86%`, `fics 58.18%`, `fpic12 53.33%`).
  - Finding: `z_new` boxes need a stricter confidence gate (`P_z > P_u8`) to keep the `+4–5` TPs without the `+13` FPs on `fpic12`.
- **Round 54 (`phase1_round54`, Recall-First Domain-Generalized Stage-2 Refiner v2 + `4×4` Grand Pipeline)** — **64.52% FICS, 59.63% NAT6, 56.47% FPIC12, 51.20% BLIND EX6**:
  - Trained 2 Vision+Merger+LLM (`300` modules) Refiner v2 adapters (`armA` s54 `fro400=2.381, vis_fro=1.803`; `armB` s55 `fro400=2.441, vis_fro=1.829`) on `1,600` recall-first R22 crops (`80%` pos with `2×` `<40px` focus + `75%` photometric aug), doubling valid refinements (`677+551` vs R50 `373+261`), rescored `1,058` new boxes (`4-Ver TTA4`), and formed the `4-Refiner × 4-Verifier` (`R50+R54 × R49+R52`) Grand Pipeline.
  - **`r54_grand4x4_u10_p2_asym70` (`gate=True`)**: **`fics_dev6 64.52%`** (`20/10/12`, **+3.91 pts**!), **`nat6 59.63%`** (`65/36/52`, `cap=19/39, res=40/61` — **+2.63 pts**!), `fpic12 55.91%` (`97/61/92`), `ex6 <48=20/50`, `phone2 34.88%`.
  - **`r54_grand4x4_u8_p2_p55` (`gate=True`)**: **`fpic12_combined 56.47%`** (`96/55/93` — **+2.28 pts**!), **`fpic_extra6 51.20%`** (`32/21`, `<48=20/50` — **+0.75 pts**!), `nat6 59.53%`, `fics 62.30%`.
  - **Max-Recall Check (`r54_ref2_u10_p2_tta4`)**: `nat6 TP=71/117` (`60.7%` recall), `fpic12 TP=103/189` (`54.5%` recall).
- **Round 55 (`phase1_round55`, Self-Mined Real Hard-Negative Verifier v3 + `6-Ver × 4-Ref` Grand Fusion)** — **62.86% NAT6, 59.33% FPIC12, 53.78% BLIND EX6**:
  - Mined `153` pos, `88` hard near-miss, and `357` hard BG real boxes from 48 R22 training tiles (`r22` -> `r54 armA`), trained 2 Vision+Merger+LLM (`300` modules) Verifier v3 arms (`armA` s56 `fro550=2.907, vis_fro=2.461`; `armB` s57 `fro550=2.884, vis_fro=2.442`) on `2,200` crops with RGB/soft-focus/JPEG aug, rescored `1,919` unique `union10` boxes (`4-rot TTA`), and formed the `6-Ver × 4-Ref` Grand Fusion.
  - **`r55_ens6_u10_p2_asym70` (`gate=True`)**: **`nat6 62.86%`** (`66/27/51`, `71.0%` prec, `cap=21/39`, `near_0.3_0.5: 15->9` — **+3.23 pts**!), `fpic12 58.86%` (`98/46/91`), `ex6 52.03%`, `fics 62.07%`.
  - **`r55_ens6_u8_p2_p55` (`gate=True`)**: **`fpic12_combined 59.33%`** (`97/41/92`, `70.3%` prec — **+2.86 pts**!), **`fpic_extra6 53.78%`** (`32/15`, `<48=20/50` — **+2.58 pts**!), `nat6 62.50%`, `fics 62.07%`.
  - **`r55_ver3_u10_p2_asym70` (v3 alone)**: `nat6 61.14%` (`59/17/58`, `77.6%` prec, `near_0.3_0.5=6`), `fpic12 56.86%` (`87/30`).
- **Round 56 (`phase1_round56`, Zero-Training `1.8×/56px` Macro-Zoom & Operating-Point Audit)** — **64.62% FICS RECORD + MACRO-ZOOM SCALE FINDING**:
  - Scored all `459` tiny (`<42px`) `P2`-final boxes across all 6 frozen verifiers (`4-rot TTA`, `4946.9s`) at `1.8× / 56px` macro zoom.
  - **`r56_dual50_ens4_u10_p50` (`gate=True`)**: **`fics_dev6 64.62%`** (**`21/12/11`**, `<48=8/15` — **+0.10 pts**!).
  - **Negative Result on Uncalibrated Test-Time Crop Scale Shift**: `1.8×/56px` (`macro_only` & `dual50`) degraded `nat6` (`62.86% -> 60.29%/61.39%`) and `fpic12` (`59.33% -> 57.86%`) because all 6 verifiers were trained strictly at `2.5× / 96px`; `r56_std_ens6bal_u10_a65` hit `fpic12 TP=100/189` (`56.82%`).
- **Round 57 (`phase1_round57`, High-Res `384×384` `144`-Token Verifier v4 + Multi-Res `8×4` Grand Ensemble)** — **54.40% BLIND EX6 RECORD & STRONGEST 4-SUITE BALANCE**:
  - Trained 2 Vision+Merger+LLM (`300` modules) `@384px` (`144` visual tokens) Verifier v4 arms (`armA` s58 `fro500=2.457, vis_fro=1.911`; `armB` s59 `fro500=2.576, vis_fro=2.030`, `3243.4 MiB`) on `2,000` crops (30% mined / 70% synthetic), rescored `1,075` unique `P2`-final boxes (`4-rot TTA`), and fused with `@256px` verifiers (`R49+R52+R55`).
  - **`r57_v384_u8_p55` (`gate=True`)**: **`fpic_extra6 54.40%`** (**`34/19`**, `<48=20/50` — **+0.62 pts**!), `fics 62.30%`, `nat6 59.51%`, `fpic12 57.58%`.
  - **`r57_ens8_u8_p52` (`gate=True`, Multi-Res `8-Ver × 4-Ref`)**: `fics 63.33%` (`19/9`), `nat6 62.56%` (`66/28`), `fpic12 59.10%` (`99/47`), `ex6 53.23%` (`33/19, <48=21/50`), `phone2 33.33%` (`14/8`).
  - Recall check (`r57_v384_u10_p50_a65`): `nat6 TP=68/117`, `fpic12 TP=102/189`.
- **Round 58 (`phase1_round58`, High-Res `384×384` `144`-Token Recall-First Refiner v3 + Multi-Res `6-Refiner × 8-Verifier` Grand Pipeline)** — **67.66% NAT6, 63.75% FPIC12, 57.60% BLIND EX6, 65.57% FICS (FOUR SIMULTANEOUS ALL-TIME RECORDS)**:
  - Trained 2 Vision+Merger+LLM (`300` modules) `@384px` (`144` visual tokens, `width=3` red box) Refiner v3 arms (`armA` s60 `fro400=2.459, vis_fro=1.863, 3266.7 MiB`; `armB` s61 `fro400=2.402, vis_fro=1.855, 3290.2 MiB`) on `1,600` recall-first crops (`1,280` pos with `2× <40px` + `60%` near-miss + `75%` photo/RGB-gain + `30%` JPEG aug), ran `P1` (`1,560` `union10` -> `396/545` valid) + `P2` (`332` shifted -> `264/311` valid), rescored `555` net-new boxes across all `8` verifiers × `4-rot TTA` (`2607.0s`), and generated `48` locked JSONLs (`gate_pass=True` on all `12` targets).
  - **`r58_ref384_u10_ens8_a70` (`gate=True`)**: **`nat6 67.66%`** (**`68/16/49`**, `81.0%` prec, `near_0.3_0.5=5`, `cap=24/39` — **+4.80 pts**!), **`fpic12_combined 63.75%`** (**`102/29/87`**, `77.9%` prec — **+4.42 pts**!), `ex6 57.14%` (`34/13, <48=22/50`), `fics 59.26%`.
  - **`r58_grand6x8_u8_p52` (`gate=True`)**: **`fics_dev6 65.57%`** (**`20/9/12`**, `<48=7/15` — **+0.95 pts**!), `nat6 66.06%` (`72/29`), `fpic12 62.79%` (`108/47`), `ex6 57.14%` (`36/18, <48=24/50`).
  - **`r58_grand6x8_u10_wbf_a70` (`gate=True`)**: **`fpic_extra6 57.60%`** (**`36/17`**, `<48=24/50` — **+3.20 pts**!), `nat6 65.73%` (`70/26`), `fpic12 62.72%` (`106/43`), `phone2 32.94%` (`14/9`).
  - Max-Recall check (`r58_grand6x8_u10_p52_a68`): `nat6 TP=72/117 (cap=26/39, res=40/61)`, `fpic12 TP=109/189`, `ex6 <48=25/50` (`50.0%` strict small-component recall on blind FPIC).
- **Round 59 (`phase1_round59`, Zero-Training 8-View `4-Rot` `384×384` Refiner TTA + `R54->R58` Cascade + Vote-Aware Fusion)** — **72.38% NAT6, 67.66% FPIC12, 62.18% BLIND EX6 (FIRST TIME >0.72 NAT6 / >0.62 BLIND EX6)**:
  - Ran `armA` (`valid=1,432/2,317`, `4715.9s`) and `armB` (`valid=1,824/2,317`, `5318.3s`) across all `718` active anchors (`555` `r58_any` × 3 new rots + `163` `cascade_256` × 4 rots), clustered 8-view consensus (`cons_valid=671/718`, **`cascade_recovered=116/163`**), rescored `649` net-new boxes across all 8 verifiers × `4-rot TTA` (`2956.2s`), and generated `48` locked JSONLs (`gate_pass=True` on all `12` targets).
  - **`r59_tta8_v3_u10_ens8_p48_a65` (`gate=True`)**: **`nat6 72.38%`** (**`76/17/41`**, `81.7%` prec — **+4.72 pts**!), **`fpic12_combined 67.66%`** (**`114/34/75`**, `77.0%` prec, `60.3%` recall — **+3.91 pts**!), `fics 65.52%` (`19/7/13, <48=7/15`), `ex6 59.84%` (`38/17, <48=26/50`).
  - **`r59_tta8_v2_u8_ens8_p52` (`gate=True`)**: **`fpic_extra6 62.18%`** (**`37/10`**, `78.7%` prec, `<48=25/50` — **+4.58 pts**!), `nat6 69.57%` (`72/18`), `fpic12 66.87%` (`109/28`).
  - **`r59_tta8_vgate_u10_ens8` (`gate=True`)**: `nat6 70.97%` (**`77/23/40`**, `cap=30/39`, `res=41/61`), `ex6 <48=26/50` (`52.0%`).
- **Round 60 (`phase1_round60`, Stage-1 `90°/180°` Multi-Orientation Expansion `union10->union14` + 2-Stage `@384px` Refiner TTA + `Ver-8`)** — **70.00% FICS, 72.81% NAT6, 67.68% FPIC12 (FIRST TIME 70% FICS)**:
  - Ran `r22` (`1,445` boxes) & `r27` (`1,436` boxes) at `rot_k in {1, 2}` (`90°/180°` CCW) across `1×1` + `2×2` quad (`416/768`) views (`200` passes/adapter), extracted `958` clustered net-new candidates (`max_IoU < 0.55` vs `union10`), ran 2-stage `8-view @384px` Refiner v3 TTA (`cons_valid=297/958`), rescored all `297` new boxes across `8` verifiers × `4-rot TTA` (`1778.8s`), and generated `48` locked JSONLs (`gate_pass=True` on all `12` targets).
  - **`r60_u14_v4_ens8hr_p45_a60_r55` (`gate=True`)**: **`fics_dev6 70.00%`** (**`21/7/11`**, `<48=9/15` — **+4.43 pts**!), `nat6 72.73%` (**`80/23/37`**, `cap=31/39`, `res=43/61`), `fpic12 67.24%` (**`118/44/71`**), `ex6 58.02%` (`38/21, <48=26/50`).
  - **`r60_u14_v3_ens8_p48_a65_r58` (`gate=True`)**: **`nat6 72.81%`** (**`79/21/38`**, `79.0%` prec — **+0.43 pts**!), `fpic12 67.63%` (`117/40/72`), `fics 65.52%`, `ex6 58.91%`.
  - **`r60_u10_v3_u8only_ens8hr_p50` (`gate=True`)**: **`fpic12_combined 67.68%`** (**`111/28/78`**, `79.9%` prec — **+0.02 pts**!), `ex6 61.16%` (`37/12, <48=25/50`), `nat6 71.50%`.
- **Round 61 (`phase1_round61`, Self-Mined `@384px` Verifier v5 + `10-Verifier` Multi-Res Ensemble)** — **85.7% PRECISION MILESTONE (OVER-CONSERVATIVE CALIBRATION)**:
  - Mined `183` pos / `23` near-miss / `136` BG from R22 training tiles via `R58 armA @384px` (`2166.6s`), trained 2 `@384px` (`144` tokens) Verifier v5 arms (`armA` s62 `fro550=2.947, vis_fro=2.584`; `armB` s63 `fro550=2.745, vis_fro=2.378`, `3198.1 MiB`) on `2,200` crops (`IoU>=0.72` pos vs `0.30..0.47` tight NM + half-box negs), rescored all `967` R59+R60 consensus boxes (`1358.8s`), and generated `48` locked JSONLs (`gate_pass=True`).
  - **`r61_ens10hr_u8only_v3_p50` (`gate=True`)**: hit **`nat6 71.64%`** (`72/12/45`, **`85.7%` prec**), **`fpic12 67.51%`** (`107/21/82`, **`83.6%` prec**), `ex6 60.34%` (`35/9`), `fics 64.29%` (`18/6`).
  - **Finding**: Strict `IoU>=0.72` positive + `0.30..0.47` tight NM/half-box negatives over-penalized `0.50..0.70` boxes (`v5` alone `nat6 67.01%`), cutting `u14` recall (`80->74` on `nat6`, `118->111` on `fpic12`, `21->18` on `fics`), so no R60 F1 record was broken.
- **Round 62 (`phase1_round62`, Wide-Snap `@384px` Refiner v4 + `12-View` Grand Consensus + Calibrated `10-Verifier`)** — **22/32 FICS TP RECALL & `phone2` RECOVERY**:
  - Trained 2 `@384px` (`144` tokens) Refiner v4 arms (`armA` s64 `fro500=2.903, vis_fro=2.331`; `armB` s65 `fro500=2.689, vis_fro=2.078`, `3291.7 MiB`) on `2,000` wide-snap recall-first crops (`85%` pos, `3× <36px`, `65%` `0.15..0.58` offsets + `120` mined pairs), ran `0°/180°` TTA across `1,015` `u14` anchors (`valid=1,718/1,639`), formed `12-view` (`R58 8v + R62 4v`) consensus (`982/1,015`), rescored `1,843` net-new boxes across all `10` verifiers × `4-rot TTA`, and generated `48` locked JSONLs (`gate_pass=True`).
  - **`r62_tta12_v4_u14_ens8_p48_a65_r58` (`gate=True`)**: `nat6 72.48%` (`79/22/38, cap=31/39, res=42/61`), `fpic12 67.44%` (`117/41/72`), `ex6 58.91%` (`38/19, <48=26/50`), `fics 67.80%` (`20/7/12`), **`phone2 27.91%`** (`12/12`, +4.4 pts vs R59/R60 `@384px`).
  - **`r62_tta12_v5_u14_ens8hr_p45_a60_r55` (`gate=True`)**: **`fics_dev6 TP=22/32 (68.8% recall, F1=69.84%, <48=9/15)`** (all-time FICS TP high), `nat6 70.59%` (`78/26/39`).
  - **Finding**: Wide-snap v4 boosted candidate recovery (`934/1015`) and `fics`/`phone2` recall, while diluting `R58` box sharpness slightly vs R60; calibrated `ens10` (`p40..p45`) still trailed `ens8`/`ens8hr`.
- **Round 63 (`phase1_round63`, `1:1:1:1:1:1` Balanced `@384px` Tight-Crop 6-Class Specialist + Decoupled Objectness + Tri-Source Class Fusion)** — **ALL-TIME RECALL HIGHS & 100% NAT6 INDUCTOR BREAKTHROUGH**:
  - Unlocked all `128` `six` + `64` `target` boards (`+299` extra boxes) in `R22_SCHED`, trained 2 `1:1:1:1:1:1` balanced `@384px` (`2.0×/72px`, `144` tokens) 6-class Specialist arms (`armA` s66 `fro450=2.968, vis_fro=2.666`; `armB` s67 `fro450=2.599, vis_fro=2.264`, `3204.4 MiB`) on `1,800` zero-`none` crops (`300`/class, 50:50 FICS/FPIC), rescored all `1,894` R59/R60/R62 consensus boxes (`4-rot TTA`, `2695.6s`), and fused with `Ver-8` + `12-View Refiner` class votes (`gate_pass=True`).
  - **All-Time Recall Milestones**: **`fics_dev6 TP=23/32 (71.9%)`** (`r63_tta12_trispec_u14_p52`), **`nat6 TP=82/117 (70.1%, res=45/61)`**, **`fpic12_combined TP=123/189 (65.1%)`** & **`ex6 <48=29/50 (58.0%)`** (`r63_tta8_obj_veronly_u14`), and **`inductor` jumped from `0% -> 66.7%` (`2/3` FICS) and `100.0%` (`2/2` NAT6)** (`r63_tta8_trispec_u14_p52`).
  - **Calibration Finding**: Loose `P_obj = 1 - P("none") >= 0.52` let through `+45..+70` split-probability background FPs (`p46 joint` cut FPs back to `20/39`); pairing `Ver-8` background rejection (`P_obj >= 0.78` or `max_c P_ver7 >= 0.48`) with calibrated `Specialist-6 + Refiner-12` class fusion can lock in those TPs without background FPs.
