# Phase 1 Round 98 — `Qwen3-VL-2B` R97 Champion (`Crop7-v8 Wide`) External Generalization & `Qwen2 R96` `NL60` Update

## 1. Cross-Domain Zero-Shot `FPIC12` (`189 GT`, Zero FPIC Training)
| Arm | Micro-F1 (TP/FP) | Macro-F1 | AP50 | `nat6` | `extra6` | Weak (`ind/dio/tra`) |
|---|---:|---:|---:|---:|---:|---|
| `ref_r89_v6_fpic12` | **0.3393** (47/41) | **0.2749** | 0.1805 | 0.3721 | 0.2857 | `ind:0/3, dio:0/6, tra:1/8` |
| `qwen3_r98_v8_wide_fpic12` | **0.3321** (46/42) | **0.3026** | 0.1784 | 0.3765 | 0.2617 | `ind:0/3, dio:0/6, tra:2/8` |
| `qwen3_r98_v6_v8wide_fpic12_8v` | **0.3309** (46/43) | **0.2731** | 0.1835 | 0.3743 | 0.2617 | `ind:0/3, dio:0/6, tra:1/8` |

## 2. Natural-Language 60-Query `NL60` (`251` in-scope GT)
| Arm | Micro-F1 | TP/FP | Leaks | Absent Empty | `single` / `multi` / `excl` / `region` |
|---|---:|---|---:|---|---|
| `qwen3_r98_v8_wide_nl_pure` | **0.6337** | 141/53 | 36 | 12/12 | 0.5000 / 0.8136 / 0.4675 / 0.5435 |
| `qwen3_r98_v8_wide_nl_scoped` | **0.6861** | 141/19 | 2 | 12/12 | 0.5714 / 0.8571 / 0.6316 / 0.5814 |
| `qwen3_r98_v6_v8wide_nl_pure` | **0.6592** | 148/50 | 34 | 12/12 | 0.5000 / 0.8136 / 0.5128 / 0.6105 |
| `qwen3_r98_v6_v8wide_nl_scoped` | **0.7115** | 148/17 | 1 | 12/12 | 0.5714 / 0.8571 / 0.6780 / 0.6517 |
| `qwen3_r98_v6_v8wide_nl_cpu` | **0.8432** | 199/22 | 3 | 12/12 | 0.8444 / 0.9508 / 0.7879 / 0.7843 |
| `qwen2_r98_union_v7_nl_cpu` | **0.5553** | 118/56 | 8 | 11/12 | 0.5854 / 0.5714 / 0.5714 / 0.4731 |
| `qwen2_r98_union_v4v6v7_nl_cpu` | **0.5408** | 126/89 | 9 | 11/12 | 0.5333 / 0.5000 / 0.6102 / 0.4706 |

## 3. Mobile Degradation Stress `Rob90` (`5 x 176 GT`)
| Arm | Clean | Blur | JPEG-q25 | LowLight | Persp | Mean-5 |
|---|---:|---:|---:|---:|---:|---:|
| `ref_r89_v6_rob90` | 0.7436 | 0.7314 | 0.6360 | 0.7157 | 0.7717 | **0.7197** |
| `qwen3_r98_v8_wide_rob90` | 0.7043 | 0.7254 | 0.6429 | 0.6503 | 0.6962 | **0.6838** |
| `qwen3_r98_v6_v8wide_rob90_8v` | 0.7582 | 0.7582 | 0.6643 | 0.6892 | 0.7723 | **0.7284** |
