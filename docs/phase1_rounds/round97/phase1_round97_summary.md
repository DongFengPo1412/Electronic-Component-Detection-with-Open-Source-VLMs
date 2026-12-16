# Phase 1 Round 97 — `Qwen3-VL-2B` Weak-Class Self-Hard-Mined Wide-Context `Crop7-v8` (`504px, ctx=2.6`)

| Arm | 6-Fam (`583 GT`) | 5-Fresh (`472 GT`) | Macro-F1 | AP50 | mAP50-95 | ECE | `pure/low_iou/wrong` | Weak (`ind/dio/tra`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `R88 v6_s101 (ref)` | **0.7982** (435/72) | **0.7900** | **0.5581** | 0.7101 | 0.2570 | 0.0215 | 18/10/42 | `ind:7/18, dio:6/20, tra:1/6` |
| `R92 v7 504px (ref)` | **0.7588** (401/73) | **0.7576** | **0.5514** | 0.6406 | 0.2734 | 0.0705 | 18/6/47 | `ind:8/18, dio:7/20, tra:1/6` |
| `R92 v6s101+v7 8v (ref)` | **0.7978** (432/68) | **0.7977** | **0.5728** | 0.7006 | 0.2699 | 0.0591 | 17/10/39 | `ind:7/18, dio:8/20, tra:1/6` |
| `qwen3_r97_v8_wide_rot4` | **0.7777** (432/96) | **0.7888** | **0.5818** | 0.6917 | 0.2795 | 0.0464 | 29/11/52 | `ind:9/18, dio:11/20, tra:1/6` |
| `qwen3_r97_v6s101_v8wide_8v` | **0.8149** (449/70) | **0.8171** | **0.6116** | 0.7353 | 0.2920 | 0.0386 | 22/11/35 | `ind:8/18, dio:11/20, tra:1/6` |
| `qwen3_r97_v6s101_v7_v8wide_12v` | **0.8120** (445/68) | **0.8149** | **0.6108** | 0.7201 | 0.2924 | 0.0693 | 19/11/36 | `ind:8/18, dio:11/20, tra:1/6` |
| `qwen3_r97_v6_3seed_v8wide_16v` | **0.8015** (440/75) | **0.8027** | **0.5683** | 0.7182 | 0.2746 | 0.0359 | 19/12/42 | `ind:7/18, dio:7/20, tra:1/6` |
| `qwen3_r97_v6_3seed_v7_v8wide_20v` | **0.8004** (439/75) | **0.8005** | **0.5742** | 0.7135 | 0.2816 | 0.0417 | 18/11/44 | `ind:7/18, dio:8/20, tra:1/6` |

## Weak-Class Probability Shift (`34` Covered GT: `v6 -> v7 -> v8_wide`)

- **`inductor` (11 cov)**: TP `7 -> 8 -> 9`, mean `p(true)` `0.537 -> 0.633 -> 0.7767`, mean `p(ic)` `0.1157 -> 0.1565`
- **`diode` (17 cov)**: TP `6 -> 7 -> 11`, mean `p(true)` `0.338 -> 0.3588 -> 0.6107`, mean `p(ic)` `0.2963 -> 0.1893`
- **`transistor` (6 cov)**: TP `1 -> 1 -> 1`, mean `p(true)` `0.1063 -> 0.1709 -> 0.1547`, mean `p(ic)` `0.8686 -> 0.8371`

## Paired Family Bootstrap (`N=6`, 10,000 resamples)

- `v8_wide_vs_r92_8v`: ΔMicro-F1=`-0.0201`, win/tie/loss=`2/0/4`, 95% CI=`[-0.060682, 0.01298]`, excludes_zero=`False`
- `v6s101_v8wide_vs_r92_8v`: ΔMicro-F1=`+0.0171`, win/tie/loss=`5/0/1`, 95% CI=`[-0.001715, 0.028903]`, excludes_zero=`False`
- `v6s101_v7_v8wide_vs_r92_8v`: ΔMicro-F1=`+0.0143`, win/tie/loss=`4/1/1`, 95% CI=`[-0.000871, 0.02535]`, excludes_zero=`False`
- `v6_3seed_v8wide_vs_r92_8v`: ΔMicro-F1=`+0.0037`, win/tie/loss=`2/0/4`, 95% CI=`[-0.015065, 0.015638]`, excludes_zero=`False`
- `v6_3seed_v7_v8wide_vs_r92_8v`: ΔMicro-F1=`+0.0026`, win/tie/loss=`2/1/3`, 95% CI=`[-0.015313, 0.013592]`, excludes_zero=`False`
- `v6s101_v7_v8wide_vs_r88_s101`: ΔMicro-F1=`+0.0139`, win/tie/loss=`4/0/2`, 95% CI=`[-0.013282, 0.037568]`, excludes_zero=`False`
