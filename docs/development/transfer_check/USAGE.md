# 复算与推理范围

## 无需模型权重的复算

在仓库根目录使用 Python 3.10 或更新版本。

~~~sh
python -B docs/development/transfer_check/recheck.py
python -B scripts/qwen3_transfer/tests_eval.py
~~~

第一条核对本次公开表格及逐件配对。第二条用已知答案检查 IoU、标签匹配、并列、空集、重复候选和部分标注保护。均不访问网络、模型或原始照片。

## 数据与口径

- 没有合格的独立 `external` 面板。未执行的部分没有表格行，也不以零分作替代。类别分母为零时召回留空。
- `regression5` 保留[上轮五板](../RECOVERY.md)的项目侧六类标注范围，用于迁移诊断。仅在这组参考下计算 FP、F1 和计数误差。它们曾经用于其他方法的评测，不能通过这次重新跑模型取得盲测身份。
- `cells.csv` 每行对应图、方法与类别，`geo` 是忽略类别的一对一位置命中数，`covered` 是至少有一个位置重叠达标的标注数。后者允许一个候选覆盖多个标注，不是检测成绩。按有效标注的真实类别分摊几何命中，所以单类几何数可以大于该类预测数。
- `positives.csv` 中 object 是每图范围内的匿名目标序号，行内比较同一目标的命中状态。空列代表该方法未在该组执行。0 和 1 是实际漏检和命中。`changes.csv` 按组、家族、图及类别汇总。`sensitivity.csv` 逐个去掉一整族，`none` 为全组。`actions.csv` 的改类数仅针对保留框，删除分背景判定和去重两项。
- `timing.csv` 每阶段逐图计时。wall_s 从解码到本阶段产物就绪，包含预处理、生成、保存原始回执等。batch_s 为同步模型批次的墙钟，峰值显存对应进程至当时的累计分配峰值。加载模型、进程退出、跨阶段等待与评分不含在逐图计时内。硬件结果不能换算成产线节拍。

## 受控本地推理

归档代码用于复核固定研究配置。公开仓库不含受限原照片、私有标签、缓存或权重。只有取得对应资源并校验指纹后才能重跑。新的推理不属于本次一次性验证，不能覆盖已封存结果。

1. 使用独立的本地环境，核对 `statement.json` 中的实验版本。先用 `scripts/qwen3_transfer/tests_eval.py` 验证统计口径。推理脚本使用仓库中既有的 `scripts/phase1_rounds/round107-110/dslr_tiling_r69.py`，与本次私有副本的 SHA-256 相同。将该目录及 `scripts/qwen3_transfer` 设在 Python 模块搜索路径上。
2. 输入目录仅含 `images.json` 和 EXIF 已核对的 JPEG。清单为对象列表，每项含 `id`（仅字母数字）、`path`（当前目录中的 jpg 文件名）、`sha256` 和 `controls`。无标签或目标数。主对照从原尺寸图像重新切片。controls 为 true 时还运行 C、D、E。谨慎核对目录权限，勿覆盖原证据。
3. 单独的本地 `assets.json` 记录 `base` 模型文件夹、`adapters` 三个按 R75、R88、R97 排列的文件夹、`detector` 可信 YOLO 检查点、`overlay` 依赖路径及 `checksums` 文件绝对路径到 SHA-256 的映射。禁止用未核实来源的权重。预备独立可写的缓存和输出目录。不同平台、算子或 GPU 未承诺逐位重现。
4. 每阶段用独立进程 `python -B scripts/qwen3_transfer/infer.py PHASE --assets ASSETS --manifest INPUT/images.json --output NEW_OUTPUT`。PHASE 按 G、C、v6、v8、E、join 顺序。若全表不需要对照，跳过 C 和 E。所有原始输出及配置保存完整后再由独立进程读标签。使用 `measures.evaluate_image`，按原标签顺序传入具有唯一 id、label 和 bbox 的记录，bbox 为连续像素 xyxy。用 `verify_match.verify_matches` 复核每个配对。输出的预运行标记 `--pilot` 仅用于接口检查，截取前四片及前两处位置，禁止作为结果。
5. 候选筛查资料来自 4TU.ResearchData 发布的 [PCB-MC 第 2 版](https://doi.org/10.4121/7c6e5bda-eecf-4feb-8a3a-7f823b1b0140.v2)，引用见[方法](METHOD.md)。使用 Task C 的 fold_0 原始 YOLO 标签文件而非无器件区域的缺件标注。读取器使用 HTTP 字节段，核对归档的中央目录、文件名、大小及各文件 CRC32，再保存本地 SHA-256。未下载全包，未核验整包 MD5。图片及其衍生版本不在本仓库分发。实际进入模型的五张回归照片和项目侧标注说明见[五板来源](../RECOVERY.md)。
