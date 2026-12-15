# 第一阶段（R68–R85）毕业设计论文核心实验总表（Programmatically Verified）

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
| **Qwen3 R85 (`v4+v5 Dual-Scale 8-view`)** | `583 GT` | **441/583** | 120 | **0.7710** | **0.5093** | 0.7080 | 0.2529 | 0.0982 | ind:7/18, dio:6/20, tra:0/6 |
| **Qwen3 R84 (`v4 Rot4-TTA 4-view`)** | `583 GT` | **438/583** | 128 | **0.7624** | **0.5319** | 0.7104 | 0.2443 | 0.1435 | ind:5/18, dio:6/20, tra:1/6 |
| **Qwen3 R83 (`NF4-LLM+BF16-Vis 1-view`)** | `583 GT` | **432/583** | 138 | **0.7493** | **0.5122** | 0.6965 | 0.2463 | 0.1817 | ind:5/18, dio:9/20, tra:0/6 |
| **Qwen2 R85 (`Crop7-v4 Rot4-TTA 4-view`)** | `583 GT` | **197/583** | 177 | **0.4117** | **0.2940** | 0.2760 | 0.0691 | 0.3233 | ind:1/18, dio:3/20, tra:1/6 |
| **Qwen2 R81 (`Crop7-v4 1-view`)** | `583 GT` | **196/583** | 173 | **0.4118** | **0.3176** | 0.2677 | 0.0717 | 0.3654 | ind:1/18, dio:3/20, tra:2/6 |
| **DeepSeek R77 (`sub384 + ds_crop7_v2`)** | `163 GT` | **4/163** | 47 | **0.0374** | **0.0435** | — | — | — | ind:0/6, dio:2/10, tra:0/6 |

## 表 E：60 条自然语言指令评测汇总（R78 原版 + R85 升级版，251 域内 GT）

| 配置 | 路径 | Micro-F1 | 越权误报 (Leaks) | 缺席全空通过 |
|---|---|---:|---:|---:|
| `qwen3_base_zeroshot_nl` | true_vlm_reinfer | 0.2179 | 80 | 3/12 |
| `qwen3_r75_s1_600_nl` | true_vlm_reinfer | 0.3636 | 153 | 3/12 |
| `qwen3_r78_nl_inst` | true_vlm_reinfer | 0.4089 | 10 | 12/12 |
| `qwen2_r76_s1_600_nl` | true_vlm_reinfer | 0.1479 | 143 | 1/12 |
| `deepseek_r75_sub384_nl` | true_vlm_reinfer | 0.0055 | 35 | 0/12 |
| `qwen3_r76_2stage_cpu_filter` | cpu_filter_control | 0.6624 | 14 | 10/12 |
| `qwen2_r76_2stage_cpu_filter` | cpu_filter_control | 0.2743 | 6 | 11/12 |
| **`qwen3_r84_v4_rot4_nl_cpu`** | cpu_filter_control | **0.7738** | 5 | 12/12 |
| **`qwen3_r85_v4v5_dualscale_nl_cpu`** | cpu_filter_control | **0.7738** | 5 | 12/12 |
| **`qwen2_r85_rot4_nl_cpu`** | cpu_filter_control | **0.3172** | 3 | 12/12 |

## 表 G & 表 H：纯 FICS-DSLR → FPIC12 跨域（R82）与 6 板加速（R83）

- **FPIC12 (189 GT) 零样本跨域**：Qwen3 **`0.3234`** (`49/189`, `ic=11/11`, `tra=1/8`) >> Qwen2 `0.0279` (`3/189`) > DeepSeek `0.0000` (`0/189`)。
- **6 板 506 瓦片端到端效率**：`R80 BF16 b1+b1` `7419.7s` (`F1=0.7448`) -> `R83 NF4-LLM+BF16-Vis S1-b4+S2-b8` **`4203.5s` (`1.77x` 提速, 3.03 GB VRAM, `F1=0.7493`)**。

## 表 D / F / I：DeepSeek 诊断边界、手机退化鲁棒性与 3 种子饱和度

- **DeepSeek 边界**：L2 四象限 `0.7917`，L3 4×4 网格 Manhattan<=1 `0.9583`，L4 局部 `256px` 单目标 `IoU>=0.25 = 21/24 (r_cx=0.9630)`，Stage-2 7 类准确率 `0.8085`，但密集多目标 `sub384` `F1=0.0374`。
- **手机退化鲁棒性 (R79)**：Qwen3 保持率 `0.93x–1.16x`（模糊保持 `0.99x`）；Qwen2 在模糊下坍塌至 `0.42x`（`0.3668 -> 0.1533`）。
- **3 种子饱和度 (R80 `583 GT`)**：`Micro-F1 = 0.7229 ± 0.0178`；`Macro-F1 = 0.4801 ± 0.0056`；R84 `Rot4-TTA` 进一步突破至 `Micro-F1 = 0.7624, Macro-F1 = 0.5319`。
