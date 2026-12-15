# Phase 1 Round 83 — Full 6-Family Validation of Quantization-Matched `NF4-LLM+BF16-Vis S1-b4 + S2-b8` (583 GT)

| Config (6 Boards, 506 Tiles, 583 GT) | S1 (s) | S2 (s) | Total (s) | Speedup | Micro-F1 | Macro-F1 | Micro-AP50 | Macro-mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R80 BF16 S1-b1 + S2-b1 | 6820.1 | 599.6 | 7419.7 | 1.00x | 0.7448 | 0.4880 | — | — |
| R81 BF16 S1-b1 + S2-b8 | 6820.1 | 151.0 | 6971.2 | 1.06x | 0.7401 | 0.4870 | 0.6785 | 0.2206 |
| **R83 NF4-LLM+BF16-Vis S1-b4 + S2-b8** | **4052.5** | **151.0** | **4203.5** | **1.77x** | **0.7493** | **0.5122** | **0.6965** | **0.2463** |

- 5-Fresh (`472 GT`): `TP=352/472, FP=103, Micro-F1=0.7594, Macro-F1=0.4635`
- 6-Fam (`583 GT`): `TP=432/583, FP=138, Micro-F1=0.7493, Macro-F1=0.5122, GeomTP=488/583, ECE=0.1817`
