# Errata & Statistical Revisions to `PHASE1_THESIS_MASTER_SUMMARY_R66.md`

Generated in **Phase 1 Round 68 (`phase1_round68`)** using dual independent matching engines (`repo_r41` and `cleanroom_v1`, 100% parity verified across `155` suite evaluations, `0` discrepancies).

## 1. Mixed-Configuration Peak Rows Must Be Bound to Single `config_id`
- **Issue in R66 Master Summary Table 1**: `PHASE1_THESIS_MASTER_SUMMARY_R66.md` Section 1 presented per-suite peaks from different configurations, and Row `R51` in Table 2.1 combined metrics from **4 different R51 configurations**:
  - `fics_dev6 = 59.38%`: from `r51_u8_p1_r49ver` (`19/13/13`)
  - `nat6 = 52.53%`: from `r51_u8_p2_tta4` (`57/43/60`)
  - `fpic12 = 50.49%` / `ex6 = 47.71%`: from `r51_u8_p1_tta4_p55` (`26/11/46` on ex6)
  - `phone2 = 36.78%`: from `r51_u8_p2_fb60_tta4` (whose actual `fics/nat6/fpic12/ex6` scores are `49.23% / 51.35% / 49.29% / 45.80%`)
- **Revision**: In R68 [results.csv](file:///C:/Users/Liu/.codex/artifacts/pcb-phase1-round68-20261213/results.csv), every row binds strictly to a single `config_id`.

## 2. Physical Board Count & Cross-Window Duplicate GT Correction
- **Issue in R66 Summary**: Labeled `nat6` ("FPIC 自然板面 6 板"), `fpic_extra6` ("FPIC 盲测 6 板"), and `fpic12_combined` ("FPIC 全量 12 板").
- **Verified Fact**:
  - `fpic12_combined` consists of **12 windows cropped from 4 physical boards** (`pcb_33f_cc_11`, `pcb_44f_cc_16`, `pcb_32f_cc_12`, `pcb_4f_cc_10`; 3 windows each). `nat6` (6 windows) and `fpic_extra6` (6 windows) come from those **exact same 4 boards** and belong to **exposed development regression**, not unseen blind test.
  - **New R68 Discovery (Cross-Window Double-Counting)**: In R06 (`select_fpic_windows`), up to 20% window overlap was permitted. Exact geometric audit in Step 2 proved:
    - `pcb_32f_cc_12_w1` vs `w2` share **`2` physical capacitor GTs** (`43` window GTs -> `41` unique).
    - `pcb_4f_cc_10_w1` vs `w2` share **`7` physical GTs** and `w2` vs `w3` share **`2` physical GTs** (`75` window GTs -> `66` unique).
    - Thus `189` window-level GTs in `fpic12_combined` represent **`178` unique physical components**.
  - **Unique-Instance Sensitivity (`178` unique GT vs `189` window GT)**:
    - `r60_u14_v3_ens8_p48_a65_r58`: `117/189` (`61.90%`) window recall vs `114/178` (`64.04%`) unique physical recall (`3` shared objects hit in both windows).
    - `r64_ens10halo_u8only_v3_p50`: `111/189` (`58.73%`) vs `108/178` (`60.67%`).
    - `r67_ens14hr_distinct12_u14_v4`: `114/189` (`60.32%`) vs `111/178` (`62.36%`).
  - **`fics_dev6`** (`32` GT) consists of 6 windows from 3 boards (`s28, s29, s30`). Step 2 further confirmed `s28` & `s29` share identical `TRACO POWER TES 2N-1221` hardware markings with Qwen3 training board `s27`, and `s28/s29/s30` appeared in earlier R06/YOLO-R17/R26 pools. Reclassified strictly as **exposed local dev regression**.

## 3. Macro-F1 & Rare-Class Collapse Correction
Single-config dual-scorer recomputation on `fpic12_combined` (`189` GT, 6 active classes):
- `r60_u14_v3_ens8_p48_a65_r58`: Micro-F1 `67.63%` vs **Macro-F1 `35.98%`** (Macro-Recall `37.44%`)
- `r64_ens10halo_u8only_v3_p50`: Micro-F1 **`68.10%`** vs **Macro-F1 `37.18%`** (`0/17` across `inductor, diode, transistor`)
- `r67_ens14hr_distinct12_u14_v4`: Micro-F1 `67.06%` vs **Macro-F1 `35.37%`** (`0/17` across `inductor, diode, transistor`)

## 4. `phone2` Partial CAD Support Correction
- **Issue in R66 Summary**: Wrote `25 GT` (`16/9, 64.0% prec, 36.78% F1`).
- **Revision**: `phone2` (`proto_phone` 38 + `las_s0_phone` 24 = **`62` partial CAD support objects**) has incomplete background labeling per R4 protocol. Precision/F1/FP are withdrawn (`NA` in `results.csv`; old numbers archived in `phone2_deprecated_f1_archive.json`). Only conditional support recall is reported (`R51`: `16/62 = 25.81%`, `R64 top`: `10/62 = 16.13%`, `R66 fast`: `12/62 = 19.35%`, `R67 top`: `11/62 = 17.74%`).

## 5. Non-`six_class` (`present`/`absent`) R45 Inheritance & Timing Labels
- Audited all `40` non-`six_class` rows in `R60`, `R64`, `R66`, `R67`: **`40/40 (100%)` match `R45` templates (`r45_ms6_ce_cons2`) identically**. Tagged `inherited_from="phase1_round45"` and `is_new_inference=false` in `calls.jsonl`. True **Path-F (`six_class_cpu_filter`)** from `R64` (`nat6` absent `FP=0`, `present F1` vs R45) is separated cleanly in `unique_gt_and_pathF_audit.json`.
- Tier-S/M/XL timings in `PHASE1_THESIS_MASTER_SUMMARY_R66.md` ("RTX 4060 Laptop 8 GB 实测") are reclassified in `costs.csv` as **`modeled_pass_estimate`** from stage-level pass rates, not cold-start end-to-end timed wall-clock runs.
