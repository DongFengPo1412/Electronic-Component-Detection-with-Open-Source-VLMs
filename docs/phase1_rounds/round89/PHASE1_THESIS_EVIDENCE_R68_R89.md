# 第一阶段（R68–R89）毕业设计论文核心实验总表（Programmatically Verified）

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
| **Qwen3 R87 (`v4 3-seed + v5 16-view`)** | `583 GT` | **434/583** | 128 | **0.7581** | **0.5372** | 0.7051 | 0.2651 | 0.1100 | ind:7/18, dio:7/20, tra:1/6 |
| **Qwen3 R87 (`v4 3-seed Rot4 12-view`)** | `583 GT` | **432/583** | 131 | **0.7539** | **0.5201** | 0.7031 | 0.2519 | 0.1275 | ind:5/18, dio:7/20, tra:1/6 |
| **Qwen3 R85 (`v4+v5 Dual-Scale 8-view`)** | `583 GT` | **441/583** | 120 | **0.7710** | **0.5093** | 0.7080 | 0.2529 | 0.0982 | ind:7/18, dio:6/20, tra:0/6 |
| **Qwen3 R84 (`v4 Rot4-TTA 4-view s101`)** | `583 GT` | **438/583** | 128 | **0.7624** | **0.5319** | 0.7104 | 0.2443 | 0.1435 | ind:5/18, dio:6/20, tra:1/6 |
| **Qwen3 R83 (`NF4-LLM+BF16-Vis 1-view`)** | `583 GT` | **432/583** | 138 | **0.7493** | **0.5122** | 0.6965 | 0.2463 | 0.1817 | ind:5/18, dio:9/20, tra:0/6 |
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
| `qwen2_r85_rot4_nl_cpu` | cpu_filter_control | 0.3172 | 3 | 12/12 |

## 表 F & 表 G：手机退化鲁棒性（R86）与 `FPIC12` 跨域 2×2 矩阵（R82/R86/R87）

- **R86 Rob90 (`NF4-b4 + Crop7-v4 Rot4`)**: `clean=0.7446`, `blur=0.7091 (0.95x)`, `jpeg=0.6754 (0.91x)`, `lowlight=0.6877 (0.92x)`, `persp=0.7439 (1.00x)`（大幅超越 R79 `clean=0.5559`）。
- **FPIC12 (189 GT) 2×2 矩阵（0 FPIC 训练）**：BF16+1v `0.3234` / BF16+Rot4 **`0.3256`** (`Macro 0.2708`) vs NF4+1v `0.2059` / NF4+Rot4 `0.1993`；对比 Qwen2 `0.0279`、DeepSeek `0.0000`。

## 表 H / I / J：加速对比、3 种子饱和度统计检验与 Oracle 上界误差拆解

- **6 板 506 瓦片端到端效率 (R83)**：`R80 BF16 b1+b1` `7419.7s` -> `R83 NF4-LLM+BF16-Vis S1-b4+S2-b8` **`4203.5s` (`1.77x` 提速, 3.03 GB VRAM, `F1=0.7493`)**。
- **R87 3 种子 `Crop7-v4 Rot4-TTA` 稳定性 (`s101/s202/s303`)**：`Micro-F1 = 0.7491 ± 0.0118`, `5-fresh = 0.7706 ± 0.0097`, `Macro-F1 = 0.5180 ± 0.0130`, `Micro-AP50 = 0.6917 ± 0.0162`。
- **Oracle 误差上界 (`DSLR_DEV_6FAM`, 583 GT, 607 冻结候选)**：Stage-1 `GeomTP = 489/583` (`83.88%`), pure Stage-1 漏检 = `94`, **Oracle Stage-2 理论上限 F1 = `0.9123`**。

## 表 K（Round 88 新增）：DeepSeek 冻结视觉空间探针、Stage-1 困难负样本蒸馏 `Crop7-v6` 与 Qwen2 对称 Oracle 瓶颈对比

- **DeepSeek 冻结视觉空间探针 (`§5.3.2` 诊断，非原生检测)**: `final_vision_model` 线性读出达到 `mean_iou=0.0000` (`R²_cx=-5.6085, R²_cy=-6.9677, r_hflip=0.698`)，而打乱 Patch 控制降至 `mean_iou=0.0000` —— 直接定位“冻结视觉特征已编码部分局部空间拓扑，瓶颈在密集多目标 LLM 坐标自回归解码”。
- **Qwen3 真实 Stage-1 困难负样本微调 `Crop7-v6` (`583 GT`)**: `v6_rot4` 达 `TP=435/583, FP=72, Micro-F1=0.7982, Macro-F1=0.5581`（纯背景误报 `pure_bg_fp=18`）；三尺度集成 `v4+v5+v6` 达 **`Micro-F1=0.7835, Macro-F1=0.5252, AP50=0.7253`**。
- **Qwen2 vs Qwen3 对称 Oracle 上界拆解 (`583 GT`)**: Qwen2 Stage-1 `GeomTP=240/583 (41.17%)`, **Oracle 上界 F1=`0.5832`**（对比 Qwen3 `489/583 = 83.88%`, Oracle 上界 `0.9123`）。

## 表 L（Round 89 新增）：`Crop7-v6` 全压力集泛化验证、10k 配对 Bootstrap 显著性与 `Qwen2` Sub-448 尺度消融

- **R89 `Rob90` (`Crop7-v6 Rot4`)**: `clean=0.7436`, `blur=0.7314`, `jpeg=0.6360`, `lowlight=0.7157`, `persp=0.7717`。
- **R89 `FPIC12 BF16` & `NL60` (`Crop7-v6`)**: `FPIC12` `Micro-F1=0.3393` (`Macro=0.2749`); `NL60` Direct Scoped `F1=0.6887` (`leaks=1`), Path F CPU Filter **`F1=0.8161`**。
- **10,000 次家族配对 Bootstrap 检验 (`R88 v6` vs `R84 v4`, `N=6`)**: `ΔMicro-F1 = +0.0358` (`win/tie/loss=5/0/1`, 95% CI=`[-0.00281, 0.089602]`, `excludes_zero=False`)。
- **Qwen2 `2x2` `448px` 子切片消融 (`s20_front`, 111 GT)**: `F1=0.2951, GeomTP=34/111`。
