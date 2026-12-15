# Phase 1 Round 87 — 3-Seed Stability, `FPIC12` 2x2 Matrix, Warm-Started NL v2 & Saturation Audit

## 1. Track A: 3-Seed Stability & Same-Model Ensemble Saturation (`DSLR_DEV_6FAM`, `583 GT`)
- **3-Seed `Crop7-v4 Rot4-TTA` (`s101/s202/s303`)**: `6-Fam Micro-F1 = 0.7491 +/- 0.0118`, `5-fresh = 0.7706 +/- 0.0097`, `Macro-F1 = 0.5180 +/- 0.0130`, `Micro-AP50 = 0.6917 +/- 0.0162`.
- **12-View 3-Seed Ensemble (`v4_3seed_rot4_ens`)**: `TP=432/583, FP=131, Micro-F1=0.7539, Macro-F1=0.5201, AP50=0.7031, ECE=0.1275`.
- **16-View `3-Seed + v5` Ensemble (`v4_3seed_plus_v5_ens`)**: `TP=434/583, FP=128, Micro-F1=0.7581, Macro-F1=0.5372, AP50=0.7051, ECE=0.1100`.

## 2. Track B: Complete Cross-Domain `FPIC12` 2x2 Matrix (`189 GT`, 0 FPIC train)

| Stage-1 Precision | Stage-2 Views | TP/189 | FP | Micro-F1 | Macro-F1 | Micro-AP50 |
|---|---|---:|---:|---:|---:|---:|
| R82 BF16 (`161 props`) | 1-view (`orig`) | 49 | 65 | 0.3234 | 0.2769 | 0.1842 |
| **R87 BF16 (`161 props`)** | **4-view Rot4** | **49** | **63** | **0.3256** | **0.2708** | **0.2021** |
| R86 NF4 (`118 props`) | 1-view (`orig`) | 28 | 55 | 0.2059 | 0.2594 | 0.0963 |
| R86 NF4 (`118 props`) | 4-view Rot4 | 27 | 55 | 0.1993 | 0.2494 | 0.1103 |

## 3. Track C: Warm-Started Balanced NL v2 (`60` Unseen Queries, `251` GT)

| Arm | TP/251 | FP | Micro-F1 | `single_present` | `exclusion` | `region_half` | Leaks | Absent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R87 `nl_s1_v2` (Stage-1 only) | 121 | 100 | 0.5127 | 0.4878 | 0.4337 | 0.3636 | 39 | 12/12 |
| **R87 `nl_2stage_pure`** | **143** | 78 | **0.6059** | 0.4878 | 0.4819 | 0.5253 | 38 | 12/12 |
| **R87 `nl_2stage_scoped`** | **143** | 41 | **0.6575** | 0.5556 | 0.6780 | 0.5591 | 1 | 12/12 |

## 4. Track D: Oracle Ceiling & Paired Family Bootstrap (`N=6 Families`)
- **Frozen 607-Proposal Oracle Ceiling**: Stage-1 GeomTP = `489/583` (`83.88%`), pure Stage-1 miss = `94`, **Oracle Stage-2 F1 Ceiling = `0.9123`**.
- **R84 Rot4 vs R83 1v**: `delta=+0.0131`, win/tie/loss=`3/0/3`, 10k-boot 95% CI=`[-0.015057, 0.034652]`.
- **R87 3-Seed Ens vs R84 s101**: `delta=-0.0085`, win/tie/loss=`2/1/3`, 10k-boot 95% CI=`[-0.027468, 0.003974]`.
- **R87 Qwen3 vs R85 Qwen2**: `delta=+0.3422`, win/tie/loss=`6/0/0`, 10k-boot 95% CI=`[0.270645, 0.387864]`.
