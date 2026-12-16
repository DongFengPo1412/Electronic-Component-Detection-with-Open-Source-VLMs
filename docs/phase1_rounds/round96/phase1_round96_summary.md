# Phase 1 Round 96 — `Qwen2-VL-2B` Multi-Scale Hard-Mined `Crop7-v7` & Full 6-Family Union (`583 GT` / `5-fresh 472 GT`)

| Arm | 6-Fam (`583 GT`) | 5-Fresh (`472 GT`) | Macro-F1 | AP50 | mAP50-95 | ECE | `pure_bg/low_iou/wrong_cls` | Weak (`ind/dio/tra`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `R85 Native T768 + v4 (ref)` | **0.4117** (197/177) | **0.4377** | **0.2940** | 0.2760 | 0.0691 | 0.3233 | 31/103/42 | `ind:1/18, dio:3/20, tra:1/6` |
| `R95 Union + v6 Rot4 (ref)` | **0.5433** (301/224) | **0.5599** | **0.3948** | 0.3964 | 0.1315 | 0.1859 | 33/101/80 | `ind:12/18, dio:3/20, tra:1/6` |
| `qwen2_r96_t768_v7_rot4` | **0.3972** (169/99) | **0.4266** | **0.3002** | 0.2302 | 0.0788 | 0.1304 | 19/40/39 | `ind:2/18, dio:3/20, tra:1/6` |
| `qwen2_r96_sub448_v7_rot4` | **0.5121** (243/123) | **0.5316** | **0.3763** | 0.3216 | 0.1167 | 0.0983 | 15/52/51 | `ind:10/18, dio:2/20, tra:0/6` |
| `qwen2_r96_union_v7_rot4` | **0.5567** (292/174) | **0.5799** | **0.4104** | 0.3840 | 0.1434 | 0.1168 | 27/67/70 | `ind:10/18, dio:3/20, tra:1/6` |
| `qwen2_r96_union_v6v7_8v` | **0.5539** (298/195) | **0.5705** | **0.4097** | 0.3935 | 0.1341 | 0.1394 | 28/84/73 | `ind:11/18, dio:3/20, tra:1/6` |
| `qwen2_r96_union_v4v6v7_12v` | **0.5592** (319/239) | **0.5693** | **0.4031** | 0.4150 | 0.1302 | 0.1806 | 37/116/75 | `ind:9/18, dio:3/20, tra:1/6` |

## Per-Family Micro-F1 (`ALL_6`)

- **`s1_front`**: R95_U6=`0.6413` -> Union_v7=`0.6590` (`+0.0177`), Union_v6v7_8v=`0.6404` (`-0.0009`)
- **`s2_front`**: R95_U6=`0.4615` -> Union_v7=`0.4793` (`+0.0178`), Union_v6v7_8v=`0.4839` (`+0.0223`)
- **`s3_front`**: R95_U6=`0.7207` -> Union_v7=`0.7103` (`-0.0104`), Union_v6v7_8v=`0.7339` (`+0.0132`)
- **`s4_front`**: R95_U6=`0.4600` -> Union_v7=`0.5743` (`+0.1143`), Union_v6v7_8v=`0.5000` (`+0.0400`)
- **`s20_front`**: R95_U6=`0.4632` -> Union_v7=`0.4393` (`-0.0239`), Union_v6v7_8v=`0.4725` (`+0.0094`)
- **`s30_front`**: R95_U6=`0.5344` -> Union_v7=`0.5401` (`+0.0058`), Union_v6v7_8v=`0.5379` (`+0.0035`)

## Threshold Sweep (`DSLR_DEV_6FAM_583gt`)

- `union_v7_conf0`: TP=292/583, FP=174, P=0.6266, R=0.5009, Micro-F1=`0.5567`, Macro-F1=`0.4104`
- `union_v6v7_conf0`: TP=298/583, FP=195, P=0.6045, R=0.5111, Micro-F1=`0.5539`, Macro-F1=`0.4097`
- `union_v7_conf50`: TP=268/583, FP=144, P=0.6505, R=0.4597, Micro-F1=`0.5387`, Macro-F1=`0.4045`
- `union_v6v7_conf50`: TP=275/583, FP=151, P=0.6455, R=0.4717, Micro-F1=`0.5451`, Macro-F1=`0.4084`
- `union_v7_conf70`: TP=204/583, FP=76, P=0.7286, R=0.3499, Micro-F1=`0.4728`, Macro-F1=`0.3605`
- `union_v6v7_conf70`: TP=213/583, FP=83, P=0.7196, R=0.3654, Micro-F1=`0.4846`, Macro-F1=`0.3639`

## Paired Family Bootstrap (`N=6`, 10,000 resamples)

- `union_v7_vs_r95_union_v6`: ΔMicro-F1=`+0.0134`, win/tie/loss=`4/0/2`, 95% CI=`[-0.005609, 0.045564]`, excludes_zero=`False`
- `union_v7_vs_r85_t768_v4`: ΔMicro-F1=`+0.1450`, win/tie/loss=`6/0/0`, 95% CI=`[0.086107, 0.180853]`, excludes_zero=`True`
- `union_v6v7_vs_r95_union_v6`: ΔMicro-F1=`+0.0106`, win/tie/loss=`5/0/1`, 95% CI=`[0.00406, 0.022984]`, excludes_zero=`True`
- `union_v6v7_vs_r85_t768_v4`: ΔMicro-F1=`+0.1422`, win/tie/loss=`6/0/0`, 95% CI=`[0.069741, 0.182085]`, excludes_zero=`True`
- `union_v4v6v7_vs_r95_union_v6`: ΔMicro-F1=`+0.0158`, win/tie/loss=`4/0/2`, 95% CI=`[-0.004323, 0.049319]`, excludes_zero=`False`
- `union_v4v6v7_vs_r85_t768_v4`: ΔMicro-F1=`+0.1475`, win/tie/loss=`6/0/0`, 95% CI=`[0.077793, 0.189941]`, excludes_zero=`True`
