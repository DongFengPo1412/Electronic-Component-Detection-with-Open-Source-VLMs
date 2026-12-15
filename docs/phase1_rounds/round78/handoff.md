# Phase 1 Round 78 — 3-Model Natural-Language Instruction Benchmark (60 Queries across 6 Families)

| Arm | Mode | Micro-F1 | 6-Cls | Single | Excl | ZH-Multi | Region | Absent Empty | Leaks | Switch Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **qwen3_base_zeroshot_nl** | true_vlm_reinfer | **0.2179** | 0.1964 | 0.2759 | 0.1692 | 0.3736 | 0.1887 | 3/12 (FP=10) | 80 (0.32) | 1.00 |
| **qwen3_r75_s1_600_nl** | true_vlm_reinfer | **0.3636** | 0.5025 | 0.3232 | 0.1609 | 0.6667 | 0.2276 | 3/12 (FP=27) | 153 (0.60) | 1.00 |
| **qwen3_r78_nl_inst** | true_vlm_reinfer | **0.4089** | 0.5312 | 0.1379 | 0.2927 | 0.6154 | 0.1013 | 12/12 (FP=0) | 10 (0.15) | 0.98 |
| **qwen2_r76_s1_600_nl** | true_vlm_reinfer | **0.1479** | 0.2367 | 0.1795 | 0.0000 | 0.2456 | 0.1091 | 1/12 (FP=49) | 143 (0.63) | 0.79 |
| **deepseek_r75_sub384_nl** | true_vlm_reinfer | **0.0055** | 0.0130 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0/12 (FP=15) | 35 (0.53) | 1.00 |
| **qwen3_r76_2stage_cpu_filter** | cpu_filter_control | **0.6624** | 0.6943 | 0.6522 | 0.6769 | 0.7458 | 0.5714 | 10/12 (FP=3) | 14 (0.11) | 0.90 |
| **qwen2_r76_2stage_cpu_filter** | cpu_filter_control | **0.2743** | 0.2994 | 0.2553 | 0.3077 | 0.3529 | 0.1687 | 11/12 (FP=1) | 6 (0.07) | 0.88 |
