# 第一阶段（R68–R99）毕业设计论文核心实验总表（Programmatically Verified）

全部数据严格提取自经过预锁盘 SHA-256 与双评分器精确一致性校验（`dual_match_exact = True`）的归档结果；禁用保留盲测板全程零泄漏；全程严格遵守纯单模型 VLM 约束（零 YOLO/外部检测器，零跨模型混用）。

## 表 A & 表 B：零样本基准与同等计算预算（240 瓦片同语料 SFT）三模型公平对比

| 模型 | 表 A: W_roi 6 板 F1 | 表 A: T768 `s20` F1 | 表 B: Equal-240 SFT TP/111 | 表 B: Micro-F1 | 表 B: GeomTP/111 |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL-2B-Instruct | 0.0219 | 0.1566 | 31/111 | **0.2696** | 68/111 |
| Qwen2-VL-2B-Instruct | 0.0000 | 0.0000 | 10/111 | **0.0778** | 27/111 |
| DeepSeek-VL-1.3B-Chat | 0.0000 | 0.0000 (`dense10`) | 0/111 | **0.0000** | 0/111 |

## 表 C：三模型对称最优纯 VLM 两阶段流程对比（`DSLR_DEV_6FAM`, 583 GT；DeepSeek 为 `s4+s20` 163 GT）

| 配置 | 评测集 | TP/GT | FP | Micro-F1 | Macro-F1 | Micro-AP50 | Macro-mAP50-95 | ECE | 弱类 TP (`ind/dio/tra`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Qwen3 R97 (`Crop7-v6 s101 + v8 Wide 8-view`)** | `583 GT` | **449/583** | 70 | **0.8149** | **0.6116** | 0.7353 | 0.2920 | 0.0386 | ind:8/18, dio:11/20, tra:1/6 |
| **Qwen3 R97 (`v6 s101 + v7 + v8 Wide 12-view`)** | `583 GT` | **445/583** | 68 | **0.8120** | **0.6108** | 0.7201 | 0.2924 | 0.0693 | ind:8/18, dio:11/20, tra:1/6 |
| **Qwen3 R97 (`Crop7-v8 Wide ctx=2.6 Rot4`)** | `583 GT` | **432/583** | 96 | **0.7777** | **0.5818** | 0.6917 | 0.2795 | 0.0464 | ind:9/18, dio:11/20, tra:1/6 |
| **Qwen3 R92 (`Crop7-v6 3-seed + Crop7-v7 16-view`)** | `583 GT` | **436/583** | 76 | **0.7963** | **0.5633** | 0.7035 | 0.2733 | 0.0417 | ind:7/18, dio:7/20, tra:1/6 |
| **Qwen3 R92 (`Crop7-v6 s101 + Crop7-v7 Dual-Scale 8-view`)** | `583 GT` | **432/583** | 68 | **0.7978** | **0.5728** | 0.7006 | 0.2699 | 0.0591 | ind:7/18, dio:8/20, tra:1/6 |
| **Qwen3 R92 (`Crop7-v7 504px Hard-Mined Rot4`)** | `583 GT` | **401/583** | 73 | **0.7588** | **0.5514** | 0.6406 | 0.2734 | 0.0705 | ind:8/18, dio:7/20, tra:1/6 |
| **Qwen3 R88 (`Crop7-v6 s101 Rot4 4-view`)** | `583 GT` | **435/583** | 72 | **0.7982** | **0.5581** | 0.7101 | 0.2570 | 0.0215 | ind:7/18, dio:6/20, tra:1/6 |
| **Qwen3 R90 (`Crop7-v6 3-seed + v5 16-view`)** | `583 GT` | **437/583** | 85 | **0.7910** | **0.5584** | 0.7097 | 0.2709 | 0.0351 | ind:7/18, dio:7/20, tra:1/6 |
| **Qwen3 R90 (`Crop7-v6 3-seed Rot4 12-view`)** | `583 GT` | **437/583** | 76 | **0.7974** | **0.5607** | 0.7089 | 0.2649 | 0.0228 | ind:6/18, dio:7/20, tra:1/6 |
| **Qwen3 R87 (`v4 3-seed + v5 16-view`)** | `583 GT` | **434/583** | 128 | **0.7581** | **0.5372** | 0.7051 | 0.2651 | 0.1100 | ind:7/18, dio:7/20, tra:1/6 |
| **Qwen3 R87 (`v4 3-seed Rot4 12-view`)** | `583 GT` | **432/583** | 131 | **0.7539** | **0.5201** | 0.7031 | 0.2519 | 0.1275 | ind:5/18, dio:7/20, tra:1/6 |
| **Qwen3 R85 (`v4+v5 Dual-Scale 8-view`)** | `583 GT` | **441/583** | 120 | **0.7710** | **0.5093** | 0.7080 | 0.2529 | 0.0982 | ind:7/18, dio:6/20, tra:0/6 |
| **Qwen3 R84 (`v4 Rot4-TTA 4-view s101`)** | `583 GT` | **438/583** | 128 | **0.7624** | **0.5319** | 0.7104 | 0.2443 | 0.1435 | ind:5/18, dio:6/20, tra:1/6 |
| **Qwen3 R83 (`NF4-LLM+BF16-Vis 1-view`)** | `583 GT` | **432/583** | 138 | **0.7493** | **0.5122** | 0.6965 | 0.2463 | 0.1817 | ind:5/18, dio:9/20, tra:0/6 |
| **Qwen2 R96 (`Multi-Scale Union + v4+v6+v7 12-view`)** | `583 GT` | **319/583** | 239 | **0.5592** | **0.4031** | 0.4150 | 0.1302 | 0.1806 | ind:9/18, dio:3/20, tra:1/6 |
| **Qwen2 R96 (`Multi-Scale Union + Crop7-v7 Rot4`)** | `583 GT` | **292/583** | 174 | **0.5567** | **0.4104** | 0.3840 | 0.1434 | 0.1168 | ind:10/18, dio:3/20, tra:1/6 |
| **Qwen2 R96 (`Multi-Scale Union + v6+v7 8-view`)** | `583 GT` | **298/583** | 195 | **0.5539** | **0.4097** | 0.3935 | 0.1341 | 0.1394 | ind:11/18, dio:3/20, tra:1/6 |
| **Qwen2 R95 (`Multi-Scale Union + Crop7-v4 Rot4`)** | `583 GT` | **323/583** | 318 | **0.5278** | **0.3788** | 0.4394 | 0.1133 | 0.3355 | ind:6/18, dio:4/20, tra:1/6 |
| **Qwen2 R95 (`Multi-Scale Union + Crop7-v6 Rot4`)** | `583 GT` | **301/583** | 224 | **0.5433** | **0.3948** | 0.3964 | 0.1315 | 0.1859 | ind:12/18, dio:3/20, tra:1/6 |
| **Qwen2 R91 (`Crop7-v6 Rot4-TTA 4-view`)** | `583 GT` | **180/583** | 119 | **0.4082** | **0.3103** | 0.2493 | 0.0747 | 0.1750 | ind:3/18, dio:3/20, tra:1/6 |
| **Qwen2 R85 (`Crop7-v4 Rot4-TTA 4-view`)** | `583 GT` | **197/583** | 177 | **0.4117** | **0.2940** | 0.2760 | 0.0691 | 0.3233 | ind:1/18, dio:3/20, tra:1/6 |
| **Qwen2 R81 (`Crop7-v4 1-view`)** | `583 GT` | **196/583** | 173 | **0.4118** | **0.3176** | 0.2677 | 0.0717 | 0.3654 | ind:1/18, dio:3/20, tra:2/6 |
| **DeepSeek R77 (`sub384 + ds_crop7_v2`)** | `163 GT` | **4/163** | 47 | **0.0374** | **0.0435** | — | — | — | ind:0/6, dio:2/10, tra:0/6 |

## 表 E：60 条自然语言指令评测演化（R78 → R85 → R86 → R87，251 域内 GT）

| 配置 | 路径 | Micro-F1 | 越权误报 (Leaks) | 缺席全空通过 |
|---|---|---:|---:|---:|
| `qwen3_base_zeroshot_nl` | true_vlm_reinfer | 0.2179 | 80 | 3/12 |
| `qwen3_r78_nl_inst` (cold-start) | true_vlm_reinfer | 0.4089 | 10 | 12/12 |
| `qwen3_r86_nl_2stage_pure` / `scoped` | true_vlm_reinfer+S2 | 0.5313 / 0.5367 | 10 / 6 | 12/12 |
| `qwen3_r87_nl_s1_v2` (warm-start S1 only) | true_vlm_reinfer | 0.5127 | 39 | 12/12 |
| **`qwen3_r87_nl_2stage_pure`** | true_vlm_reinfer+S2 | **0.6059** | 38 | 12/12 |
| **`qwen3_r87_nl_2stage_scoped`** | true_vlm_reinfer+S2 | **0.6575** | 1 | 12/12 |
| **`qwen3_r85_v4v5_dualscale_nl_cpu`** | cpu_filter_control | **0.7738** | 5 | 12/12 |
| **`qwen3_r98_v8_wide_nl_scoped`** | true_vlm_reinfer+S2 | **0.6861** | 2 | 12/12 |
| **`qwen3_r98_v6_v8wide_nl_scoped`** | true_vlm_reinfer+S2 | **0.7115** | 1 | 12/12 |
| **`qwen3_r98_v6_v8wide_nl_cpu`** | cpu_filter_control | **0.8432** | 3 | 12/12 |
| `qwen2_r85_rot4_nl_cpu` | cpu_filter_control | 0.3172 | 3 | 12/12 |
| **`qwen2_r98_union_v7_nl_cpu`** | cpu_filter_control | **0.5553** | 8 | 11/12 |
| **`qwen2_r98_union_v4v6v7_nl_cpu`** | cpu_filter_control | **0.5408** | 9 | 11/12 |

## 表 F & 表 G：手机退化鲁棒性（R86）与 `FPIC12` 跨域 2×2 矩阵（R82/R86/R87）

- **R86 Rob90 (`NF4-b4 + Crop7-v4 Rot4`)**: `clean=0.7446`, `blur=0.7091 (0.95x)`, `jpeg=0.6754 (0.91x)`, `lowlight=0.6877 (0.92x)`, `persp=0.7439 (1.00x)`（大幅超越 R79 `clean=0.5559`）。
- **FPIC12 (189 GT) 2×2 矩阵（0 FPIC 训练）**：BF16+1v `0.3234` / BF16+Rot4 **`0.3256`** (`Macro 0.2708`) vs NF4+1v `0.2059` / NF4+Rot4 `0.1993`；历史 R82 Qwen2 `0.0279`、DeepSeek `0.0000`；**R99 Qwen2 多尺度升级 (`Union+v7`) `FPIC12` 升至 `0.0461` (`Sub448+v7=0.0386`)**；**R99 Qwen2 `Rob90` (`Union+v7`)**: `clean=0.5646`, `blur=0.3117`, `jpeg=0.5895`, `lowlight=0.4453`, `persp=0.6179` (`mean_5cond=0.5058`) 。

## 表 H / I / J：加速对比、3 种子饱和度统计检验与 Oracle 上界误差拆解

- **6 板 506 瓦片端到端效率 (R83)**：`R80 BF16 b1+b1` `7419.7s` -> `R83 NF4-LLM+BF16-Vis S1-b4+S2-b8` **`4203.5s` (`1.77x` 提速, 3.03 GB VRAM, `F1=0.7493`)**。
- **R87 3 种子 `Crop7-v4 Rot4-TTA` 稳定性 (`s101/s202/s303`)**：`Micro-F1 = 0.7491 ± 0.0118`, `5-fresh = 0.7706 ± 0.0097`, `Macro-F1 = 0.5180 ± 0.0130`, `Micro-AP50 = 0.6917 ± 0.0162`。
- **Oracle 误差上界 (`DSLR_DEV_6FAM`, 583 GT, 607 冻结候选)**：Stage-1 `GeomTP = 489/583` (`83.88%`), pure Stage-1 漏检 = `94`, **Oracle Stage-2 理论上限 F1 = `0.9123`**。

## 表 K（Round 88 新增）：DeepSeek 冻结视觉空间探针、Stage-1 困难负样本蒸馏 `Crop7-v6` 与 Qwen2 对称 Oracle 瓶颈对比

- **DeepSeek 冻结视觉空间探针 (`§5.3.2` 诊断，非原生检测)**: `mid_vit_b11__mlp` 达到 `mean_iou=0.1826` (`IoU>=0.25=7/24/24`, `R²_cx=0.458, R²_cy=0.2862`, `r_hflip=0.92`), `final_vision_model__mlp` `mean_iou=0.1703` (`R²_cx=0.4092, r_hflip=0.8344`), `post_aligner__mlp` `mean_iou=0.1612`；而控制组完全崩塌（`shuffled_patch=0.1086`, `random_label=0.0932`；高维 `36,864`-dim 线性 Ridge 因正则收缩退化为 `[w,h]` 坍缩 `mean_iou=0.0000`）。证据表明冻结视觉主干仍保留局部空间拓扑，瓶颈在 LLM 密集多目标坐标自回归解码。
- **Qwen3 真实 Stage-1 困难负样本微调 `Crop7-v6` (`583 GT`)**: `v6_rot4` 达 `TP=435/583, FP=72, Micro-F1=0.7982, Macro-F1=0.5581`（纯背景误报 `pure_bg_fp=18`）；三尺度集成 `v4+v5+v6` 达 **`Micro-F1=0.7835, Macro-F1=0.5252, AP50=0.7253`**。
- **Qwen2 vs Qwen3 对称 Oracle 上界拆解 (`583 GT`)**: Qwen2 Stage-1 `GeomTP=240/583 (41.17%)`, **Oracle 上界 F1=`0.5832`**（对比 Qwen3 `489/583 = 83.88%`, Oracle 上界 `0.9123`）。

## 表 L（Round 89 新增）：`Crop7-v6` 全压力集泛化验证、10k 配对 Bootstrap 显著性与 `Qwen2` Sub-448 尺度消融

- **R89 `Rob90` (`Crop7-v6 Rot4`)**: `clean=0.7436`, `blur=0.7314`, `jpeg=0.6360`, `lowlight=0.7157`, `persp=0.7717`。
- **R89 `FPIC12 BF16` & `NL60` (`Crop7-v6`)**: `FPIC12` `Micro-F1=0.3393` (`Macro=0.2749`); `NL60` Direct Scoped `F1=0.6887` (`leaks=1`), Path F CPU Filter **`F1=0.8161`**。
- **10,000 次家族配对 Bootstrap 检验 (`R88 v6` vs `R84 v4`, `N=6`)**: `ΔMicro-F1 = +0.0358` (`win/tie/loss=5/0/1`, 95% CI=`[-0.00281, 0.089602]`, `excludes_zero=False`)。
- **Qwen2 `2x2` `448px` 子切片消融 (`s20_front`, 111 GT)**: `F1=0.2951, GeomTP=34/111`。

## 表 M（Round 90 新增与台账修正）：`Crop7-v6` 三种子复现（`s101/s202/s303`）、12/16 视集成与饱和度检验

- **台账修正**: 已修正表 K 中 DeepSeek 空间探针统计口径（补入 `mid_vit_b11__mlp` / `final_vision_model__mlp` 与随机控制组对照），并将 `Crop7-v6` 正式纳入表 C。
- **Crop7-v6 3 种子单模型均值±标准差 (`DSLR_DEV_6FAM`, 583 GT)**: `Micro-F1 = 0.7826 ± 0.0154` (`s101=0.7982`, `s202=0.7823`, `s303=0.7674`), `5-fresh = 0.7806 ± 0.0125`, `Macro-F1 = 0.5440 ± 0.0164`, `Micro-AP50 = 0.6998 ± 0.0153`, `ECE = 0.0379 ± 0.0145`, `Pure-BG FP = 20.7 ± 3.1`。
- **配对种子纯净增益 (`v6 - v4`, 同提案/同超参/同种子)**: `ΔMicro-F1 = +0.0335 ± 0.0053` (`[0.035763, 0.037333, 0.027434]`); 3/3 种子均超 matched `v4` >+0.015? `True`, Pure-BG FP 降幅>=40%? `True`, ECE<0.08? `True`。
- **多视/多种子集成与 10k Bootstrap (`N=6`)**: 12 视 `v6 3-seed` 集成 `Micro-F1 = 0.7974` (`Macro=0.5607`, `ECE=0.0228`, vs R87 `v4 3-seed` `Δ=+0.0435`, `win/tie/loss=5/0/1`, 95% CI=`[0.000256, 0.110884]`, `excl0=True`; vs `s101` 单种子 `Δ=-0.0007`)；16 视 `v6 3-seed + v5` 集成 `Micro-F1 = 0.7910` (`Macro=0.5584`, vs R87 16v `Δ=+0.0329`, 95% CI=`[0.000755, 0.083859]`)。

## 表 N（Round 91 新增）：对称 `Qwen2-VL-2B` 真实 Stage-1 困难负样本微调 (`Crop7-v6`) 与跨模型机制迁移对照

- **Qwen2 R91 `Crop7-v6 Rot4` (`DSLR_DEV_6FAM`, 583 GT / 550 冻结候选)**: `TP=180/583`, `FP=119`, **`Micro-F1=0.4082`**, `Macro-F1=0.3103`, `Micro-AP50=0.2493`, `ECE=0.1750`；`v4+v6` 融合达到 `Micro-F1=0.4147`。
- **10,000 次配对家族检验 (`R91 Qwen2 v6` vs `R85 Qwen2 v4`, `N=6`)**: `ΔMicro-F1 = -0.0035` (`win/tie/loss=3/0/3`, 95% CI=`[-0.023687, 0.01502]`, `excludes_zero=False`)。
- **误报结构拆解 (`pure_bg` / `low_iou_01_to_05`)**: `pure_bg` `31 -> 20`，原生主要瓶颈 `low_iou_01_to_05` `103 -> 56`。
- **跨模型机制迁移对照 (`v4 -> v6`)**: Qwen3 (`0.7624 -> 0.7982`, `Δ=+0.0358`, 3-seed mean `+0.0335`, ECE `0.1435 -> 0.0215`) vs Qwen2 (`0.4117 -> 0.4082`, `Δ=-0.0035`, ECE `0.3233 -> 0.1750`, 受限于 Stage-1 Oracle 上限 `0.5832`)。

## 表 O（Round 92 新增）：2×2 尺度 × 困难负样本析因对照与洁净双尺度集成 (`Crop7-v7`)

- **504px 无遮挡红框尺度迁移 (`R84 v5` -> `R92 v7`)**: `Micro-F1 = 0.7526 -> 0.7588` (`Δ=+0.0061`, `win/tie/loss=3/0/3`, 95% CI=`[-0.044597, 0.079048]`, `excl0=False`), `Macro-F1=0.5022 -> 0.5514`, `Pure-BG FP=59 -> 18`, `ECE=0.1131 -> 0.0705`。
- **2×2 析因总结 (`DSLR_DEV_6FAM`, 583 GT)**: 448px 合成 `0.7624` / 困难挖掘 `0.7982`；504px 合成 `0.7526` / 困难挖掘 `0.7588`。
- **洁净双尺度硬挖掘集成**: `v6_s101 + v7 (8-view)` `Micro-F1=0.7978` (`Macro=0.5728`); `v6_3seed + v7 (16-view)` **`Micro-F1=0.7963` (`Macro=0.5633`)**, 相对 R90 污染版 `16-view` (`0.7910`) `Δ=+0.0054` (`95% CI=[-0.001237, 0.010214]`).

## 表 P（Round 93 新增）：`Qwen2-VL-2B` 匹配尺度 `Sub-448` Stage-1 微调与纯 VLM 多尺度金字塔（`s20_front`, 111 GT）

- **Stage-1 定位与 `<64px` 召回演化**: `R76 Native T768` (`26/111`, `<64px: 6/65`) -> `R89 Zero-Shot Sub448` (`35/111`, `<64px: 11/65`) -> **`R93 SFT Sub448`** (`51/111`, `<64px: 15/65`, Oracle 上限 `0.6296`) -> **`T768+Sub448` 多尺度并集** (`59/111`, `<64px: 20/65`, Oracle `0.6941`)。
- **两阶段端到端 Micro-F1**: `R81 T768+v4` `0.2750` -> `R89 Zero-Shot Sub448+v4` `0.2951` -> **`R93 SFT Sub448 + v4 Rot4`** `0.4398` / **`+ v6 Rot4`** `0.4393` / **`Multi-Scale Union + v6 Rot4`** **`0.4632`** (`Macro=0.5129`)。

## 表 Q（Round 94 新增）：`Qwen2-VL-2B` Sub-448 与多尺度金字塔跨板泛化（`s2/s3/s4` 3 新板 + 4 家族 273 GT）

- **4 家族合并 (`s2+s3+s4+s20`, 273 GT)**: `R85 Native T768+v4` `Micro-F1=0.4279` (`Macro=0.3018`, `<64px=6/65`) -> `Sub448+v6` **`0.4570`** (`Macro=0.3240`) -> **`Union+v4` `0.5226` / `Union+v6` `0.5160`** (`Macro=0.3783`, `GeomTP=193/273`, `<64px=20/65`, 3 新鲜板 `Micro-F1=0.5455`)。

## 表 R（Round 95 新增）：`Qwen2-VL-2B` Sub-448 与多尺度金字塔全 6 家族定型与表 C 升级（`DSLR_DEV_6FAM`, 583 GT）

- **全 6 家族 (`583 GT`)**: `R85 Native T768+v4` `Micro-F1=0.4117` (`Macro=0.2940`, `GeomTP=240/583`, `<64px=30/180`, Oracle `0.5832`) -> `Sub448+v6` **`0.5010`** (`Macro=0.3508`) -> **`Union+v4` `0.5278` (`5-fresh=0.5410`, `AP50=0.4394`, `ECE=0.3355`)** / **`Union+v6` `0.5433` (`5-fresh=0.5599`, `Macro=0.3948`, `GeomTP=408/583`, `<64px=83/180`, Oracle `0.8234`, `ECE=0.1859`)**。
- **10,000 次家族配对 Bootstrap (`N=6`)**: `Union+v4` vs `R85` `ΔMicro-F1=+0.1161` (`win/tie/loss=6/0/0`, 95% CI=`[0.042089, 0.163289]`, `excl0=True`)；`Union+v6` vs `R85` `ΔMicro-F1=+0.1316` (`win/tie/loss=5/0/1`, 95% CI=`[0.051238, 0.175629]`, `excl0=True`)。

## 表 S（Round 96 新增）：`Qwen2-VL-2B` 多尺度（`T768 + Sub-448`）真实 Stage-1 困难样本微调 `Crop7-v7`（`DSLR_DEV_6FAM`, 583 GT）

- **全 6 家族对比 (`583 GT`)**: `R95 Union+v6` `Micro-F1=0.5433` (`Macro=0.3948`, `pure/low_iou/wrong=33/101/80`) -> **`Union+v7` `0.5567`** (`Macro=0.4104`, `5-fresh=0.5799`, `FP=174`, `pure/low_iou/wrong=27/67/70`) -> **`Union+v6+v7 (8v)` `0.5539`** (`Macro=0.4097`, `ECE=0.1394`, `pure/low_iou/wrong=28/84/73`) / **`v4+v6+v7 (12v)` `0.5592`**。
- **10,000 次家族配对 Bootstrap (`N=6`)**: `Union+v7` vs `R95 Union+v6` `Δ=+0.0134` (`win/tie/loss=4/0/2`, 95% CI=`[-0.005609, 0.045564]`, `excl0=False`)；`Union+v6+v7` vs `R95 Union+v6` `Δ=+0.0106` (`win/tie/loss=5/0/1`, 95% CI=`[0.00406, 0.022984]`)；vs `R85 T768+v4` `Δ=+0.1422` (`95% CI=[0.069741, 0.182085]`, `excl0=True`)。

## 表 T（Round 97 新增）：`Qwen3-VL-2B` 弱类 Stage-2 自挖掘与宽视野丝印感知 `Crop7-v8`（`504px, ctx=2.6`）

- **全 6 家族 (`583 GT`)**: `R92 v6+v7 8v` `Micro=0.7978` (`Macro=0.5728`, `ind:7/18, dio:8/20, tra:1/6`) -> 独立 `v8_wide Rot4` **`Micro=0.7777` (`Macro=0.5818`, `ind:9/18, dio:11/20, tra:1/6`)** -> 最佳多视野集成 `qwen3_r97_v6s101_v8wide_8v` **`Micro=0.8149` (`Macro=0.6116`, `ind:8/18, dio:11/20, tra:1/6`)**。
- **34 覆盖弱类概率演化 (`v6 -> v7 -> v8_wide`)**: `inductor` TP `7->8->9` (`mean p_true 0.537->0.7767`); `diode` TP `6->7->11` (`mean p_true 0.338->0.6107`); `transistor` TP `1->1->1` (`mean p_true 0.1063->0.1547`, `p_ic 0.8686->0.8371`)。

## 表 U（Round 98 新增）：`Qwen3 R97 Crop7-v8 Wide` 全外部压力/跨域泛化（`FPIC12` / `NL60` / `Rob90`）与 `Qwen2 R96 NL60` 升级

- **FPIC12 跨域零样本 (`189 GT`, 0 FPIC 训练)**: `R89 v6` `Micro=0.3393` (`Macro=0.2749`) -> `v8_wide` **`Micro=0.3321` (`Macro=0.3026`, `ind:0/3, dio:0/6, tra:2/8`)** / **`v6+v8_wide (8v)` `Micro=0.3309` (`Macro=0.2731`, `AP50=0.1835`, `ind:0/3, dio:0/6, tra:1/8`)**。
- **NL60 (`251` 域内 GT)**: Direct `v6+v8_wide Scoped` = **`0.7115`** (`leaks=1`); Path F CPU Filter (`R97 v6+v8 8v`) = **`0.8432`**；`Qwen2 R96 Union_v467 CPU` **`0.3172 -> 0.5408`** (`Union_v7 = 0.5553`, Qwen3 `12/12`, Qwen2 `11/12` 缺席全空通过)。
- **Rob90 手机退化压力 (`5 x 176 GT`)**: `R89 v6` `mean_5cond=0.7197` -> **`v6+v8_wide (8v)` `mean_5cond=0.7284`** (`clean=0.7582`, `blur=0.7582`, `jpeg=0.6643`, `lowlight=0.6892`, `persp=0.7723`)。

## 表 V（Round 99 新增）：`Qwen2-VL-2B` R96 多尺度金字塔外部泛化验证（`FPIC12` / `Rob90`）

- **FPIC12 跨域零样本 (`189 GT`, 0 FPIC 训练)**: `R82 Native T768+v4` `Micro=0.0279` -> `R99 T768+v7` `0.0297` -> `R99 Sub448+v7` **`0.0386`** -> **`R99 Union+v7` `0.0461`** (`Macro=0.0701`, `GeomTP=10/189`, `ind:0/3, dio:0/6, tra:0/8`)。
- **Rob90 手机退化压力 (`5 x 176 GT`)**: `T768+v7` `mean_5cond=0.3331` -> **`Union+v7` `mean_5cond=0.5058`** (`clean=0.5646`, `blur=0.3117 (0.55x)`, `jpeg=0.5895 (1.04x)`, `lowlight=0.4453 (0.79x)`, `persp=0.6179 (1.09x)`)。
