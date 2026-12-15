# Phase 1 Round 84 — Weak-Class (`transistor/inductor/diode`) & 4-View Rotation-TTA Study (`607` Frozen R83 Proposals, `583` GT)

| Arm | TP/583 | FP | Micro-F1 | Macro-F1 | Micro-AP50 | Macro-mAP50-95 | ECE | Weak TP (`ind/dio/tra`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| R83 `crop7_v4` (1v baseline) | 432 | 138 | 0.7493 | 0.5122 | 0.6965 | 0.2463 | 0.1817 | ind:5/18, dio:9/20, tra:0/6 |
| **qwen3_r84_v4_rot4_tta** | **438** | 128 | **0.7624** | **0.5319** | **0.7104** | **0.2443** | 0.1435 | **ind:5/18, dio:6/20, tra:1/6** |
| **qwen3_r84_crop7v5_1v** | **416** | 132 | **0.7356** | **0.4836** | **0.6594** | **0.2344** | 0.1668 | **ind:8/18, dio:7/20, tra:0/6** |
| **qwen3_r84_crop7v5_rot4_tta** | **429** | 128 | **0.7526** | **0.5022** | **0.6804** | **0.2447** | 0.1131 | **ind:8/18, dio:8/20, tra:0/6** |
