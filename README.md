# Electronic Component Detection with Open-Source VLMs

[简体中文](README.md) · [English](README_EN.md) · [日本語](README_JA.md)

面向 PCB 电子元器件定位与分类的开源视觉语言模型评测和本地应用。第一阶段使用六块 FICS-PCB 电路板的 DSLR 图像比较三种模型，第二阶段提供检测、模型对比与历史回放工作台。应用仍为研究原型，整板端到端时延证据不足。

**第一阶段技术复核完成。** 原生对照（A 表）覆盖六块已用于开发的电路板、583 个标注和 1,536 条主请求，B2 为局部调优对照。原生切片检测的 Micro-F1 分别为 Qwen3 16.95%、Qwen2 5.78%、DeepSeek 0%。Qwen3 的 81.49% 来自 K11 增强流程，R191–R194 的追加方案未入选。见[原生对照与评测范围](docs/RESEARCH_CLOSEOUT.md)和[科研收尾记录](docs/phase1_rounds/round119-120/README.md)。

**第一阶段 R135–R138 技术证据通过独立复核。** 1,536 条历史回答经 CPU 重放和逐框复算，36 组原生板级结果与归档一致。DeepSeek 原生严格命中为 0。指定增强实例的定位与类别核验已有来源记录。六板结果限于已曝光开发数据。

**第二阶段以研究原型收口。** 应用工程与质量未通过，整板时延证据不足。R129–R132 CPU 重放覆盖 36 行原生对照与 216 行逐类结果，已经独立复核。R133–R134 整理了终审前证据和复现导航。见[结题准备与边界](docs/RESEARCH_CLOSEOUT.md)。

**第二阶段 R139–R142 限定范围通过独立复核。** 修正独立指令评分的范围显示和跨图提交失败提示。Chrome 历史回放核对 16 条评分，重启读回未新增请求提交。整板实跑的放行证据不足，R141 未执行。冻结的两家族六裁片计数实验复算为 21/60，MAE 为 1.017，缺席控制 2/6 题出现误报。应用仍按研究原型使用，预测数量需复核。

**第二阶段 R143–R146 工程补测，历史回放与定向回归获限定接纳。** 新增有界请求等待、提交回执的只读核对和历史查询读回。定向回归 32 项与 12 项子测试通过。历史 Chrome 回放对齐 16 条评分，完成 21 份控件下载，重启后新增 POST 为 0。合成大图上传期间调试连接断开，放行证据仍缺，R145 和原 R141 整板实测均为 NA，本批新增模型调用为 0。历史 G 的范围内 ID 字段误包含越权框，按原始坐标复核为 4 题 20 框，原评分不变。第二阶段仍为研究原型。

**第二阶段 R147–R150 工程补测，断线对照、回执恢复和历史读回获限定接纳。** 同一张 38,737,193 字节合成图在 Chrome 启用包含上传路由的 Fetch 拦截时，调试消息超过 4 MiB 上限并以 1009 关闭。关闭 Fetch 拦截后，文件控件上传、源图哈希和预览解码通过。隔离假队列验证单任务和比较各丢失一次提交回执后，均只入队一次并通过 GET 恢复。Dell 历史副本验证同数异框、失败查询保留和重启零 POST 读回。定向 Python 回归为 33 项及 12 项子测试，三组 Node 检查通过。完整浏览器验收和真实驱动仍有缺项，R148 未放行，R149 整板实测为 NA，本批新增模型调用为 0。应用仍按研究原型使用。

**第二阶段 R151–R154 独立审查完成，按可运行的研究原型收口。** R151 仅验证一张 320×320 合成图上的文件控件上传、假队列提交、一次电阻筛选、JSON 与 PNG 下载、单窗口局部评分和桌面重启读回。独立基础匹配结果与该夹具一致，正式查询评分仍缺少按类别和区域筛选标注的适配。正式三图驱动与两板评分复核未接通，未冻结正式候选。R152 未执行且未放行，R141、R145、R149、R153 的整板实测均为 NA。R151–R154 新增模型调用为 0。整板工程验收缺证，历史两板局部检测 Micro-F1 为 58.65%（门槛 60%），六裁片精确计数为 21/60（门槛 48/60），扩展应用未达标。界面所示为预测数量，需复核。

**第一阶段 R155 统计勘误，已复算确认。** 去 S1 的三项派生差值更正为 Qwen3 B2-1 −1.857234、Qwen3 B2-2 −1.943579、Qwen2 B2-1 −0.868489 个百分点。42 行源表复算一致，主对照、原始预测和收益方向沿用原记录。见[统计勘误](docs/phase1_rounds/R155-statistical-erratum.md)。

**第二阶段 R156–R158 已复核历史预测与 96 窗结构筛查。** 冻结 R15 的已曝光开发回放复现两整图六核验窗口 39 TP、26 FP、29 FN，Micro-F1 58.65%。六张独立裁片的 60 题中 21 题精确计数，13 题数量和框同时正确。96 个目标域窗口完成结构预筛，按当时固定网格、抽样和跨边排除规则，两训练板剩 9/32、5/32 窗，合计 14，低于 16 窗放行线。R157 未放行，训练及新推理均为零，候选结果为 NA。系统按研究原型使用，预测数量需复核。

**第二阶段 R159–R162 数据验收已复核，正式接收 0 窗。** R155 三项勘误已复算确认。R158 的 14 窗上限仅适用于当时的固定网格、抽样和跨边排除规则。新批次在三张既有 FPIC 板上枚举 298,076 个几何起点，目视核读 42 窗，22 窗因边界、漏标线索或类别疑点被拒。暂留训练窗 Tesla 8、Ricoh 6，合计差 2 窗，已核对候选框包含 22 个电阻和 32 个电容。Epson 暂留 6 窗，含 23 个候选标注（8 个电阻、15 个电容）。已核样例中，部分 FICS 与 FPIC 的 IC 标注框对封装及引脚的覆盖范围不同，原源域拆分也发现跨角色纯白空片重复。所有窗维持未放行，新增训练、推理和 GPU 作业均为零。

**第二阶段 R163–R166 数据终检已复核，维持不放行。** 复核 953 张 FICS 源图块并从派生索引排除 121 张全白空片（训练 69、验证 52），固定两组各 24 张样本均保留。历史整板去重与本次派生图块去重的统计层级不同。几何复算覆盖 20 个暂留窗和 85 个已列实例，四例 Tesla IC 的派生本体框通过两次几何核读。源标注中的部分带频率标记器件列作 IC，目标板相似器件的类别定义仍待核实。来源隔离证据仍有缺口。本批接收 0 窗，新增候选预览、训练和推理均为 0，静态配对未生成。

**第二阶段 R167–R170 标签与来源复核完成，维持不放行。** WACV 至 R15 的权重谱系和祖先切片角色已核对，部分跨来源板型身份仍待确认。复核 58 个历史 IC 实物键，隔离候选源训练池 52 片及源验证池 35 片。固定源验证组中有一张空标签切片与类别未决器件的原框相交，原固定组保留，整批受阻。R169 跳过，正式接收 0 窗，新增训练、推理和浏览器调用均为 0，静态配对未生成。

**第二阶段 R171–R174 来源核证已完成并复核。** 重新核对权重和板卡来源，377 条祖先关系中，115 条跨角色关系有 111 条证据不足，42 条目标训练来源关系有 40 条证据不足。后续使用 WACV 衍生权重及 FICS 原始图像和标注的依据仍待核，沿现有 R15 谱系的候选路线按门槛受阻。复算 953 片和 1,686 行历史标签均一致；扣除语义禁区及全白片后的诊断池中，训练 159 片、验证 71 片仍含被历史规则裁掉的六类器件片段，仅作风险统计。R169 跳过和 R170 不放行的裁决保持有效，原保护组保留，新保护组跳过，模型调用与浏览器验收均为零。

**第二阶段 R175–R178 新起点与数据可行性核验已完成并复核。** R174 的 111/115 和 40/42 为原台账待证数，R173-B 跳过的裁决有效。核对了官方 YOLO11n 通用权重的本地文件指纹，后续使用条件仍待落实。两项新发布版本和 FPIC 备选均未达到整板实装、六类完整标注及家族隔离门槛，正式入围为 0。两板八格小样按条件跳过，未产生新精度结论。

独立复核确认，R175–R178 三项来源只完成发布层初筛，逐板资格未核。R177 跳过有效，四个轮次锁为事后封存。

**第二阶段 R179–R182 实拍整板来源核验已完成。** 在固定的 Boards in the Wild 1.0.0 版本核对身份索引，固定 12 项候选并按可得证据审查。候选仍缺同版实物身份依据或逐照片使用证据，项目级合格家族为 0。整板试标按条件跳过，取得实拍照片 0 张，核全 0 个板面。

**R179–R182 负责人复核。** 独立复算发现照片别名对应的文件摘要漏入家族图，原全局隔离证明不能用于放行。补算的跨分区关联没有进入原 12 项候选。原试标跳过有效，历史状态保留。

**第二阶段 R183–R186 别名闭包修正与补证结果已复核。** 生成侧完成闭包修正，21 个合成夹具通过。R184 的独立 SQL 核验两次因保留字解析错误中止。事后从原表复算，原 12 项候选的分量成员与发布分区一致。原批次的独立核验未完成，照片用途与实物版本仍缺证据，维持不放行。两项文字补证按条件跳过，新增取图、标注与模型调用均为零。

**R187–R190 检测与计数复算已完成。** 在六块已曝光 DSLR 板的 607 个固定提案上，逐框复原历史八视角基线。背景拒识与类别修正合用时，F1 从提案阶段的 57.98% 升至 81.49%。新增的逐板逐类计数决策将误报从 70 降至 59，同时使命中从 449 降至 430，F1 降至 80.22%，36 项计数的平均绝对误差从 3.33 升至 4.00，候选未入围。已曝光 FPIC12 的 72 项局部计数误差也上升，MAE 从 1.64 到 1.69。这些是历史预测的 CPU 对照。R189 和 R190 完成现有结果诊断，新尺度和新提示配对因输入来源用途条件未核全而未执行。新模型调用和训练均为零。

**R187–R190 独立复核。** 复核支持 R188 淘汰计数候选和 R189、R190 跳过新增推理。前述 81.49% 属于 Qwen3 增强流程，六板同协议原生切片 F1 为 16.95%。计数候选在六板只删了 30 框，其中 19 个是真阳性。27 个删在已经少报的板类项，3 个缓解多报，总绝对误差净增 24。增强基线的 134 个漏检中，94 个在原候选里没有 IoU ≥ 0.50 的框。上述开发结果无法证明独立泛化。

**R191–R194 候选互补对照复核完成，追加候选未保留。** 在同一组六块已曝光 FICS DSLR 开发板的 583 个标注上，冻结 Qwen3 基线为 449 TP、70 FP、134 FN，F1 81.49%。另一组历史提案经几何排除与固定三票一致核验后追加 41 框，补回原候选未覆盖的 22 件器件（4 个家族），新增 19 个误报。结果为 471 TP、89 FP、112 FN，F1 82.41%（+0.93 个百分点），低于事前 1.00 个百分点门槛。仅 2/6 板 F1 提高，去掉 S30 后差值为 −0.58 个百分点。36 个板类项的计数总绝对误差从 120 降至 105，有目标项的精确计数从 2/29 增至 3/29，未达到预设计数改善标准。逐框和计数独立复核一致。此次使用 CPU 回放，新增模型调用为零。若完整重建第二路历史输出，历史阶段耗时合计约 8,595 秒。以上结论限于本次开发对照。

**历史口径限定。** Qwen2 在 FPIC12 的两路核验输入合计 254 框，类别无关一对一覆盖 10/189。9/189 来自提前合并去重的代理池。格式失败产生的零框不代表正确空答。第一阶段后续仅关注纯 VLM 检测，原生主表保持不变。

## 1. 历史八板实验（与现行六板主表分开）

在统一基础任务契约（`xyxy_norm1000` JSON 数组、`max_new_tokens=512`、`do_sample=False`、同卡单步串行与双门限显存检查、不做预检丢弃与失败零填充）与冻结二阶段局部核验规格（`B_other`：对 `Qwen3` 切片去重候选框做 `10%` 外扩裁剪与单选分类过滤，保留 `other` 以外全部 6 类候选且**严格保留原候选类别、坐标、`score=1.0` 与相对顺序**）下，8 张 FICS-PCB DSLR 正面图像（总计 **375 GT**，均保持原始 64 个设计系列边界）的严格隔离评测结果如下：

### 1.1 历史基准与开发扩展阶段（6 张已观察参考图，共 268 GT；非最终盲测）
- **历史初始参考（`s18_front + s28_front`，64 GT，201 次三模型基础调用）**：Qwen3 切片 `T` 在 64 GT 上取得 `19 TP / 257 FP / 45 FN`（`F1=11.18%`），优于整图 `W`（`7.50%`）与 Qwen2/DeepSeek 基线。
- **前期未观察对照（`s29 + s27`，41 GT，306 次三模型基础调用）**：Qwen3 切片 `T` 虽将 Recall 从 `14.63%` 提升至 `29.27%`，但误报由 `16` 激增至 `235`，导致 F1 反由 `19.05%` 降至 `8.33%`（`diode` GT=0，Recall 记为 `N/A (GT=0)`），暴露高分辨率切片下的严重误报瓶颈。
- **新增开发板方法选型（`s4 + s20`，163 GT，186 次三模型基础调用 + 521 次 Qwen3 二阶段开发核验）**：
  - 基线 `Qwen3 T`：`19 TP / 502 FP / 144 FN`，`P=3.65%`，`R=11.66%`，`F1=5.56%`；
  - 方案 `A`（切片一致性跨切片投票过滤）：`14 TP / 188 FP / 149 FN`，`P=6.93%`，`R=8.59%`，`F1=7.67%`；
  - **预注册胜出并冻结方案 `B_other`**：`15 TP / 156 FP / 148 FN`，`P=8.77%`，`R=9.20%`，`F1=8.98%`（按预注册未舍入 micro-F1 胜出并冻结 10 项核心代码/配置 SHA-256）；
  - 方案 `B_exact`（严格同类确认，阴性对照）：`9 TP / 51 FP / 154 FN`，`P=15.00%`，`R=5.52%`，`F1=8.07%`（召回损失过大）。

### 1.2 历史协议当时的独立保留盲测集（`s19 + s16`，107 GT；单次盲评，未作任何事后调参）
三模型各自执行 `W=2, T=140`（batch 合计 `142` 次，三模型基础矩阵共 `426` 次调用）；冻结主方法 `Qwen3_T_plus_B_other` 实际执行 **`140` 次切片推理 + `508` 次去重候选裁剪核验**（剔除 `358` 个背景/非元器件 `other` 候选，保留 **`150`** 个最终预测框）：

| 模型 | 模式 / 方法 | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen2-VL-2B-Instruct` | `W` (整 ROI) | 0 | 11 | 107 | 0.00% | 0.00% | 0.00% |
| `Qwen2-VL-2B-Instruct` | `T` (切片+NMS) | 0 | 895 | 107 | 0.00% | 0.00% | 0.00% |
| `deepseek-vl-1.3b-chat` | `W` (整 ROI) | 0 | 0 | 107 | 0.00% | 0.00% | 0.00% |
| `deepseek-vl-1.3b-chat` | `T` (切片+NMS) | 0 | 0 | 107 | 0.00% | 0.00% | 0.00% |
| `Qwen3-VL-2B-Instruct` | `W` (整 ROI) | 4 | 25 | 103 | **13.79%** | 3.74% | 5.88% |
| `Qwen3-VL-2B-Instruct` | `T` (切片+NMS) | **12** | 496 | **95** | 2.36% | **11.21%** | 3.90% |
| `Qwen3-VL-2B-Instruct` | **`T + B_other`（冻结主方法）** | 10 | **140** | 97 | 6.67% | 9.35% | **7.78%** (`7.7821%`) |

> **关键研究结论与严格边界声明**
> - **误报抑制收益与召回代价并存**：在未见过任何参数调整的 `s19+s16` 上，`B_other` 将 `Qwen3 T` 的误报由 `496` 削减至 `140`（降幅 `71.77%`），Precision 由 `2.36%` 升至 `6.67%`，F1 由 `3.90%` 升至 `7.7821%`（同时超过 `W` 的 `5.88%`），但代价是真阳性由 `12` 降至 `10`（损失 `2` 个 TP）。开源轻量 VLM 在高密度 PCB 小目标零样本检测上仍远未达到工业可用精度。
> - **调用计量透明**：基础研究矩阵 4 批合计 `201 + 306 + 186 + 426 = 1119` 次基础调用（另含开发核验 `521` 次、最终保留核验 `508` 次、早期 `24` 项诊断、`3` 次集成 Smoke 与功能演示实时验证），本节八板对照未微调模型权重（训练次数 `= 0`）。
> - **数据集与硬件边界**：评测数据来自 **FICS-PCB**（Lu 等人，Cryptology ePrint Archive 2020/366，全集含 31 样本、9,912 张 DSLR/显微图，请勿与仓内 `papers/01_FICS-PCB_FPIC_Dataset_2022.pdf` 收录的 FPIC 数据集论文混淆）。本节八板对照覆盖 **DSLR 正面子集 8 张图像（375 GT）**；所有推理在 **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB, 8188 MiB)** 单卡串行完成，基础模型 `Qwen2/DeepSeek` 运行于 `transformers 4.46.3`，`Qwen3` 使用 `transformers 4.57.6` 隔离覆盖路径（`torch 2.5.1+cu121`）。不得将 2 块保留板差异外推为任意 PCB 设计家族通用泛化结论。

---

## 2. 本地工作台（R32 功能与回归记录）

在原有 8 板研究与无真值演示基础上，工作台已整合为三页签离线本地版本（`检测` / `三模型对比` / `历史结果`）：
- **日常检测默认（R15）**：采用 FICS-PCB 6 类域适配 `YOLO11n`（`fics_yolo11n_r15`，`640px / 20%` 切片、`conf=0.25`、跨片类内 `NMS=0.50`），支持单类、多类（如「找电阻和电容」）及半边区域查询（CPU 过滤已有预测，0 新增 GPU）与 JSON / 叠框 PNG 导出。
- **纯 VLM（锁定 R5/R8）**：保留 `Qwen3-VL-2B-Instruct`（`r5_qwen3_greedy_maxpx589824_tile768` 与单类指令 `r8_base`），并在「三模型对比」页同图串行对比 `Qwen3` / `Qwen2` / `DeepSeek`（如实标出截断、格式不合规与运行失败状态）。
- **严格事后 COCO GT 评分**：支持整图与显式 `eval_scope="partial_windows"` 局部已核窗口评分；局部窗口缺失、为空、越界或重叠时返回 `HTTP 400` 且保留已有合法评分，明确区分预测框数与实际器件标注数，局部窗口评分不生成整板 F1。查询导出中的 `unscored_query_predictions` 为原预测数减实际计分数，包含类别、区域及已核窗口筛选排除的预测。`outside_eval_windows` 只统计通过类别和区域筛选后落在已核窗口外的预测。
- **历史回归记录**：`pytest -rs`（含 `FICS_RESULTS_INDEX` 与 `FICS_HELDOUT_ARTIFACT_DIR` 夹具）**279 passed, 0 failed, 0 skipped**。

---

## 3. 架构、核心模块与演示闭环

- 模型架构与实验协议说明：[docs/model_architectures_and_fics_protocol.md](docs/model_architectures_and_fics_protocol.md)
- 自动汇总结果表（历史 4 板参考）：[docs/fics_results_tables.md](docs/fics_results_tables.md)
- FICS 6 类隔离配置：[configs/fics_six_classes.yaml](configs/fics_six_classes.yaml)
- 模型本地权重与覆盖路径模板：[configs/fics_local_runtime.example.yaml](configs/fics_local_runtime.example.yaml)（对应 `--runtime-config`，含 `models` 与 `gpu_gate`）
- 最终演示服务端启动配置模板：[configs/fics_final_demo.example.json](configs/fics_final_demo.example.json)（对应 `--config`，仅负责 `workspace_root`、`runtime_config`、`results_index`、`host`、`port`）
- 关键源码模块：
  - `src/pcb_vlm/data/fics_dslr.py` — FICS-PCB 官方元数据解析与 6 类隔离 COCO 构造
  - `src/pcb_vlm/geometry/tiling.py` — GT-free 白边 ROI 检测（像素 `<248 + 32px` 边距）与 `1024px / 20%` 切片生成
  - `src/pcb_vlm/evaluation/fics_replay.py` — SHA-256 计划绑定、`v2` 终止分离解析、`IoU >= 0.50` 类感知评价
  - `src/pcb_vlm/evaluation/tile_consistency.py` & `scripts/eval_tile_consistency.py` — 开发集候选对照方法 `A`（跨切片一致性过滤）
  - `src/pcb_vlm/evaluation/candidate_verifier.py` & `src/pcb_vlm/inference/candidate_verifier_runner.py` & `scripts/run_candidate_verifier.py` — 冻结方法 `B_other`（候选框 10% 外扩裁剪与二阶段分类核验）
  - `src/pcb_vlm/evaluation/gt_free_pipeline.py` — 无 GT 上传图重映射、切片去重与 `B_other` 过滤导出链路
  - `src/pcb_vlm/evaluation/final_demo_service.py` & `scripts/fics_final_demo.py` — 完整端到端演示后端与三页签 Web UI（无 GT 新图上传、单模型与三模型同图串行对比队列 `/api/comparisons`、6 类中英文筛选与颜色图例、原图/ROI 坐标对齐切换、轻量同图对比报告导出、前端会话代号与 `AbortController` 防跨任务迟到响应串台/停轮询、同会话单飞与终态锁防重叠轮询回退、只读回放示例前后端双重重推拦截、`--config relative_to` 便携路径锚点、后端取消与派发原子锁、可安全取消子进程树、可选事后 GT 身份核验、只读 8 板研究回放与离线轻量包只读回放降级提示）

---

## 4. 常用命令与复现流程

### 4.1 运行 CPU 合同与回归测试

查询范围、窗口匹配与应用协议可单独检查。

```bash
python -m pytest -q tests/test_round32_scope_validation_and_alignment.py tests/test_phase2_application_contract.py tests/test_phase2_query_scope.py
```

```bash
# 运行核心单元测试
python -m unittest discover -s tests -v

# 运行演示服务、无 GT 管道与方法对比 pytest 套件
python -m pytest tests/test_final_demo.py tests/test_gt_free_pipeline.py tests/test_candidate_verifier.py tests/test_tile_consistency.py -v
```
> 若同时设置环境变量 `FICS_HELDOUT_ARTIFACT_DIR` 与 `FICS_RESULTS_INDEX` 指向真实 Held-Out/8 板索引产物，可追加触发对应真实产物 CPU 重建完整性回归测试。

### 4.2 启动最终端到端演示与 8 板回放系统（GT-free）
1. **模型路径配置**（`--runtime-config` YAML）：将 `configs/fics_local_runtime.example.yaml` 复制到仓库外，按需填写 `qwen2`、`deepseek`、`qwen3` 权重目录和 `qwen3` 的 `overlay_dir`。默认 R15 检测另需在 `models.yolo11n_fics_r15.local_dir` 填写匹配的 `.pt` 文件绝对路径，`overlay_dir` 指向本机 Ultralytics 依赖目录。示例 YAML 仅列出三款 VLM，仓库未附 R15 权重。
2. **可选服务启动 JSON**（`--config` JSON，命令行参数优先级高于 JSON 字段）：复制 `configs/fics_final_demo.example.json` 并填入本机 `workspace_root`、`runtime_config`、`results_index`。
3. **启动服务端**（若仅做 8 板只读回放与功能测试，可省略 `--runtime-config`）：
```bash
# 方式 A：使用 --config 启动，必要时用 CLI 参数覆盖
python scripts/fics_final_demo.py --config /path/to/local_demo_startup.json --port 7862

# 方式 B：直接通过命令行参数启动
python scripts/fics_final_demo.py \
  --workspace-root /path/to/demo_workspace \
  --runtime-config /path/to/local_runtime.yaml \
  --results-index /path/to/results_index.json \
  --host 127.0.0.1 --port 7862
```
- 新图上传推理全过程**严格不读取 Ground Truth**（结果页默认标记“模型预测 / 未做精度评价”，不把预测框数等同于真实器件数，不展示 `score=1.0` 为 100% 置信度）；支持单模型运行与 **三模型（`Qwen2-VL-2B-Instruct`、`deepseek-vl-1.3b-chat（v1）`、`Qwen3-VL-2B-Instruct`）同图串行队列对比**，界面显式区分“完成（检出预测框）”、“无有效框（不等于板上无元器件）”与“运行失败/已取消（不生成伪造空成绩）”。
- 多图 COCO 可填写图像 ID。查询可单独评分，重读和导出使用同一结果。主任务更换标注、原图或目标图像 ID 后，不匹配的旧分数和匹配明细一并归档。
- 评分要求整数图像 ID、显式的 `annotations` 数组和图像范围内的有效边框。空数组表示无目标。校验失败时保留原评分。Markdown 标明评分范围及局部窗口坐标，未定义的指标显示为 `N/A`。类别名统一去除首尾空白并转为小写。若省略范围字段，默认按整图评分。误写成 `evalScope` 或 `evalWindows` 会被拒绝。
- “从所有元器件中只找电阻”只返回电阻。类别范围有歧义时请改写。实验性左右半区指令按原图框中心划分，中线归右。严格评分只匹配指定半区的目标类标注，跨区同类框计为误检。若指定局部已核窗口，仅在窗口内计分。上传的实例标注须省略 `iscrowd` 和 `ignore` 或将其设为 0。
- 复合查询请明确指定类别。查询左半图的六类器件可用“只统计左半边所有器件”，排除单类可用“除电阻外的所有器件”。未识别的目标、光耦、USB 端口、“不数电阻”和“最左边的一个电阻”等条件均需改写。
- 单类重推默认查找全图，实验入口还可限定左半图或右半图。“找电阻和散热片”“找大于 10 kΩ 的电阻”等请求会在入队前被拒绝。单类重推和复合查询均拒绝混合目标（如“找电阻和各类元件”）和指定数量（如 `find six resistors`）。复合查询可用“从所有元件中只找电阻”明确范围。
- 历史单类任务若无法确认原指令与记录的类别、区域一致，页面、JSON 和 Markdown 摘要会提示范围差异。单类分数只评价记录的目标和已核对的标注范围，原有预测保留。
- 事后上传可选 COCO GT 时，系统校验类别、像素尺寸及声明 SHA-256（**已知哈希冲突直接拒绝**）；无哈希时，尺寸须一致，且原始文件名（含扩展名）须唯一匹配才能自动关联，仍标记 `image_identity_verified=false`。仅板号相同、重名、原名不明、文件名被改写或使用通用占位名时须人工确认，指定图像 ID 也不能代替确认。当某类 GT 支持数为 `0` 时，Recall 与 F1 规范输出 `null` / `N/A (GT=0)` 并保留真实 `FP` 计数。
- 复合查询按原图划分半区。“电容左侧的电阻”“图像中部”、`outside the left half`、三分之一区域或“左侧 25%”等限定需改写。筛选、计数与评分统一处理类别名的大小写和首尾空格。查询和评分期间暂时锁定输入框与快捷按钮。条件改变或查询失败时，页面标明上次结果并暂停导出。
- 历史查询若无法确认原有类别或区域，页面显示原任务结果，需重新查询才能评分或导出 JSON / PNG。单图 VLM 筛选（F-V）的 JSON 分列基础模型调用次数和筛选调用次数（0），检测器权重与置信度阈值留空。
- YOLO + Qwen3 查询 JSON 分列核验开关、原任务核验调用次数和查询结果中经核验的框数。调用 0 次时 `qwen3_participated` 为 `false`，旧任务缺少调用记录时为 `null`。
- 半区查询中，`right-half` 与 `right half` 含义相同。含“不计电阻”、`skip resistors`、`non-resistors`、混用整块 PCB 和半区或包含 LED、电池等范围外类别的指令须改写。普通单类任务先显示目标类分数，再列同一标注范围的六类参考分。旧记录若无法确认当时的文件名匹配唯一，且没有哈希验证或人工确认，分数仅作历史留存，重新核对后才能用作当前结果。

### 4.3 集成推理入口与离线 CPU 回放
- **集成推理 CLI（默认安全 `--dry-run`）**：`python scripts/run_fics_matrix.py --plan <frozen_plan.json> --runtime-config <local_runtime.yaml> --output-dir <new_dir> [--execute]`
- **二阶段核验 CLI（默认仅校验，传入 `--execute` 才执行）**：`python scripts/run_candidate_verifier.py --manifest <verifier_manifest.json> --output-dir <new_dir> [--execute]`
- **可复现 CPU 回放评价**：`python scripts/replay_fics_eval.py --gt-coco <combined_coco.json> --replay-manifest <replay_identity_manifest.json> --runs-dir <runs_dir> --plan <frozen_plan.json> --output <new_report.json>`

### 4.4 外部运行依赖说明
仓库与小型 CPU 证据包均不包含数 GB 级本地预训练权重、`transformers 4.57.6` 覆盖包及 FICS-PCB 原图。真实 GPU 推理需预先在本地准备：`Qwen/Qwen2-VL-2B-Instruct`（本地 `snapshots/master`，`revision=null`）、`deepseek-ai/deepseek-vl-1.3b-chat`（本地 `snapshots/master`，`revision=null`）、`Qwen/Qwen3-VL-2B-Instruct`（commit `89644892e4d85e24eaac8bacfd4f463576704203`），以及 CUDA 12.1 环境（`>= 8 GB` 显存，双门限要求 `nvidia-smi >= 5500 MiB` 与 `torch.cuda.mem_get_info >= 6144 MiB`）。

---

## 5. 历史工作归档（WACV 2019 11 类 / QLoRA R6-R7）

以下单列 **WACV 2019 11 类 PCB 数据集** 的早期 VLM 基准探索、QLoRA 监督微调（R6 / R7）及旧版入口。当前 R15 六类复合检测器的初始化继承了经 WACV 微调的 YOLO11n 权重。
- 类别与任务旧配置：`configs/classes.yaml`、`configs/task.yaml`、`configs/lora*.yaml`
- 旧演示服务入口：`scripts/demo_app.py`、`scripts/fics_showcase.py`（分别面向早期 WACV 与 4 板回放）
- 旧批次评估与训练脚本：`scripts/train_lora.py`、`scripts/infer_batch.py`、`scripts/run_v2_comparison.py`、`scripts/run_v3_lora_comparison.py`、`scripts/train_yolo_v3.py`
