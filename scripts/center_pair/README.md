# Qwen3 器件中心辅助监督的配对实验代码

[结果与证据](../../docs/development/center_pair/README.md) · [运行前约定](../../docs/development/center_pair/protocol.md)

## 公开复算

以下命令在仓库根目录运行。使用标准 Python 3.10+，不需要显卡、图片或模型权重。

```powershell
python -B scripts/center_pair/test_measures.py -v
python -B scripts/center_pair/publiccheck.py
```

前者检查网格遮罩、交并比临界值、并列顺序、重框、512 种小规模二分图、随机合成表与过拟合判据。后者核验公开文件 SHA-256，根据逐板逐类整数重新计算指标、四个家族、去一族、七项放行条件与监测告警。它能核对已汇总的几何容量加总，不能从这些汇总还原像素、训练过程或原始框。

## 代码与本地材料的分界

- `prepare.py`、`rebalance.py`、`isolation.py`、`isofinal.py`、`layoutcheck.py`、`source_verify.py` 重建并核对目标、物理家族和跨角色重复。非模型筛查用的缩略图仅留本机。
- `core.py` 的 `center_grid` 与 `train_pair.py` 的 `calc_aux` 定义位置和损失。`train_pair.py` 训练两组并保存纯 LoRA，推理时不加载辅助头。生成用 `generate.py`，解析与跨片归属沿用历史 [R69 实现](../phase1_rounds/round107-110/dslr_tiling_r69.py)。
- `lock.py`、`barrier.py` 约束执行顺序与摘要。`metrics.py` 从预测和参考框评分，`crosscheck.py` 是 Antigravity CLI 根据文字约定独立提供的第二套实现。`evaluate.py` 对齐原始目标、重新解析、逐框核对两套结果。`clip_diag.py` 只读训练日志检查裁剪系数。
- 时间以程序内记录为准。摘要是本地一致性证据，不构成外部时间戳或预训练数据排重证明。

## 原实验环境

原运行是 Windows、RTX 4060 Laptop 8 GB、Python 3.10、PyTorch 2.5.1+cu121、Transformers 4.57.6、PEFT 0.21.2、bitsandbytes 0.50.2。量化只用在语言层，未加载历史适配器。公共基座版本、优化参数、唯一改动和终止条件见运行前约定。准备训练和评分时环境需要 Pillow、NumPy、OpenCV、tokenizers 与 safetensors。

训练与真实逐框复核需要原版 FICS-PCB DSLR 图片和 CSV、R75 旧切片与清单、R108 处理网格和输入摘要、R70 六板参考、已核准的本地权重和各阶段私有回执。仓库中的代码快照用于核对实验实现。所有这些均需按来源权限本地准备。公开仓库提供执行代码和无需权重的汇总复算，不包含完整实验输入。

运行原实验程序前，要将本目录的脚本和上文链接的 R69 模块复制到全新专属缓存的 code 目录，使用与该目录对应的绝对路径 CP_ROOT，独立数据目录 CP_DATA，独立证据目录 CP_RESULT，六面参考文件 CP_REFERENCE。训练与推理在不同进程运行。原环境中 R69 文件字节摘要见 [versions.json](../../docs/development/center_pair/versions.json)。private.json 需提供基座与文件校验清单、已登记的各面图像和 CSV 路径、历史 600 片索引、R108 索引及对应的本地图片目录。禁止用同名文件跳过校验。程序中的封存清单绑定原本机路径，移机复验要对照原摘要和角色重新做输入登记。

原执行顺序为输入核对、标签重建、隔离检查、最终名单复核、网格探针与梯度等价、锁定训练、两臂等步训练、锁定推理、原始回复封存、分离评分、独立复核。验证集用于诊断，不按中间得分换步。进入已曝光开发比较前锁定流程，任何技术恢复均须保留前次记录。要继续验证新设计，必须另有独立数据资格与授权。
