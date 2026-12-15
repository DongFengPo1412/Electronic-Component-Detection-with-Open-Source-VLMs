# Phase 1 Round 82 — Full-Res `768px` Batched Stage-1 Speedup & Pure FICS-DSLR → FPIC12 Zero-Shot Cross-Domain Benchmark

## 1. Track A: End-to-End Board Speedup (`s20_front`, 35 tiles, 111 GT)

| Config | S1 (s) | S2 (s) | Total (s) | Speedup vs R80 | Micro-F1 | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| R80 BF16 b1+b1 (baseline) | 1372.5 | 110.1 | 1482.6 | **1.00x** | **0.6250** | **0.5562** |
| R81 BF16 b1 + S2-b8 | 1372.5 | 27.5 | 1399.9 | **1.06x** | **0.6250** | **0.5562** |
| R82 BF16 S1-b4 + S2-b8 | 747.7 | 30.1 | 777.9 | **1.91x** | **0.6222** | **0.5423** |
| R82 NF4-LLM+BF16-Vis S1-b4 + S2-b8 | 755.6 | 30.4 | 786.0 | **1.89x** | **0.7080** | **0.5728** |

## 2. Track B: Pure FICS-DSLR → FPIC12 Zero-Shot Cross-Domain 3-Model Comparison (12 windows, 189 GT)

| Model (Pure FICS-DSLR, 0 FPIC train) | TP/189 | FP | Precision | Recall | Micro-F1 | Macro-F1 | NAT6 F1 | Extra6 F1 | Weak TP (`ind/dio/tra`, /17) | Micro-AP50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **qwen3_r82_fpic12_cross** | **49** | 65 | 0.4298 | 0.2593 | **0.3234** | **0.2769** | 0.3529 | 0.2759 | **ind:0/3, dio:0/6, tra:1/8** | 0.1842 |
| **qwen2_r82_fpic12_cross** | **3** | 23 | 0.1154 | 0.0159 | **0.0279** | **0.0625** | 0.0153 | 0.0476 | **ind:0/3, dio:0/6, tra:0/8** | 0.0149 |
| **deepseek_r82_fpic12_cross** | **0** | 31 | 0.0000 | 0.0000 | **0.0000** | **0.0000** | 0.0000 | 0.0000 | **ind:0/3, dio:0/6, tra:0/8** | — |
