# 第一阶段 R107–R110 实验归档

负责人已限定范围复核。当前共同评测覆盖 6/6 板、583/583 个标注，已完成 1536/1536 条逻辑请求。

在已曝光的 DSLR 开发范围内比较三款基础模型。W512 使用单次整板 ROI 输入，T768/512 使用 768px 重叠切片及同类 NMS。共用标注、类别及评分。每次生成的 token 上限相同，两种方法的总调用和图像预算不同。

| 模型 | 输入 | TP / FP / FN | Micro-F1 | 调用秒 |
|---|---|---:|---:|---:|
| qwen3 | W | 7 / 67 / 576 | 2.13% | 183.51 |
| qwen3 | T | 250 / 2116 / 333 | 16.95% | 9225.73 |
| qwen2 | W | 1 / 5 / 582 | 0.34% | 50.76 |
| qwen2 | T | 35 / 593 / 548 | 5.78% | 12956.03 |
| deepseek | W | 0 / 0 / 583 | 0.00% | 59.33 |
| deepseek | T | 0 / 1 / 583 | 0.00% | 2315.76 |

本批新增模型子进程墙钟 26011.19 秒，含小样和加载。主表的“调用秒”按同步模型调用汇总。详细尺寸与失败分母见 [逐板逐类表](model_board_class.csv)、[响应统计](response_summary.csv)和[尺寸表](size_strata.csv)。未形成齐套的板保留未完成状态。

R107 从原始生成文本确认 R69 Qwen2 的 12 个历史显式空答字段实为不合规数字数组。检测分不变。NL60 的区域范围修正影响 21 条记录、多计 59 框。[勘误](errata.md) · [语言计数](nl60_counts_v2.csv) · [候选分布](candidate_stages_v2.csv)

增强流程 C 结果仍按各自真实配置与成本解释。[上一批归档](../round103-106/README.md) · [后续有限搜索草案](B2_protocol_draft.md)

## 复算和运行

在有 NumPy 与 SciPy 的 Python 环境运行以下命令，命令中的训练数据和权重均从合法本地快照取得。

```text
python -B scripts/phase1_rounds/round107-110/replay.py --self-test
python -B scripts/phase1_rounds/round107-110/replay.py --predictions PRED_JSONL --predictions-sha256 PRED_SHA256 --annotations R70_GT --annotations-sha256 GT_SHA256 --requests REQUEST_STATUS_CSV --requests-sha256 REQUEST_SHA256 --output NEW_CSV
python -B scripts/phase1_rounds/round107-110/run_matrix.py --inputs INPUTS_ONLY_MANIFEST --config MODEL_CONFIG --data-root DATA --weights-root WEIGHTS --output FRESH_RUN_DIR --python ENV_PYTHON
```

本地交接中的 `inputs_only.json` 和 `model_config.json` 提供格式。跨机器使用时把 `whole_roi_png`、`image_path` 改成相对数据根，`snapshot_dir` 与 `overlay` 改成相对模型资源根，保留源 SHA-256。DeepSeek 的 overlay 指向本地 deepseek_vl 包，Qwen3 的 overlay 指向 Transformers 4.57.6 的依赖覆盖目录，其他两款使用 4.46.3。公开运行入口生成全部 W/T 调用，历史小样复查、断点账本和预测封存由执行交接中的本地协调脚本负责。运行脚本仅接收无标注输入，评分需要已锁预测及单独的六板标注。

R111 补充空答、候选范围、源像素尺度与复现勘误。严格重放要求核对标注、预测、请求清单和完整矩阵。见 [本批勘误与复现说明](../round111-114/README.md)。
