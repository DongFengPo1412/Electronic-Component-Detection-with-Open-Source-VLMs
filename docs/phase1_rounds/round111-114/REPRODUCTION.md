# 复现输入与输出

## 环境和数据

使用本地合法取得的 FICS-PCB DSLR 正面原图和各模型官方发布的固定快照。数据来源及使用要求见仓库 papers/README.md 与数据说明。本归档含模式示例和统计，不含图像、原始标注、生成文本或权重。FPIC12 的统计仅用于已有局部范围的解释。没有使用封存家族训练或评价本批候选。

三款模型均在 PyTorch 2.5.1+cu121 环境运行。Qwen2 与 DeepSeek 使用 Transformers 4.46.3，Qwen3 使用 4.57.6 依赖覆盖路径。训练使用 PEFT 0.21.2、bitsandbytes 0.50.2，推理使用 BF16 基座及语言 LoRA。Qwen3 和 Qwen2 训练基座为 NF4，DeepSeek 基座为 BF16。

## R109 重新生成输入

从已获许可的本地原图生成 ROI 及切片清单。源清单以六个板 ID（s1、s2、s3、s4、s20、s30）为键，每项只填相对原图路径 path 和原文件 sha256。原图文件名为板 ID 后接 _front。由 scripts/phase1_rounds/round111-114/prepare_public.py 的 --sources、--data-root 和 --output 指定。对比历史结果时以冻结 PNG 哈希为准，解码和 PNG 调用环境不同可能导致文件字节差异。

本地矩阵运行入口位于 scripts/phase1_rounds/round107-110/run_matrix.py。用 --inputs 指向输入清单，--config 指向实际模型配置，--data-root 指向图片根目录，--weights-root 指向模型资源根目录，--output 指向新目录。模型配置示例有三款的提示词、权重根下相对目录、依赖覆盖路径、实际运行版本、512 token 和种子 69。复现可用另外的机器，但应复核输入和运行环境。预算不足时入口返回非零并留 run_status.json。

## CPU 重放

严格 R109 用 scripts/phase1_rounds/round107-110/replay.py。传入 --predictions、--annotations、--requests 和各文件的 --predictions-sha256、--annotations-sha256、--requests-sha256，再用 --output 指定新 CSV。核对的是原 R109 标注锁和精确 36 组、1,536 个请求。任何缺失组、少片或重复都会拒绝。坐标系为原图 xyxy，各类指标及 TP ID 可复算。需要按说明传入外部合法取得且与锁吻合的文件。预测框按发布程序的完整输出（含 logical_expected、logical_seen）或历史重放协议提供。

B2 只对冻结的局部位置重放，使用 scripts/phase1_rounds/round111-114/verify_replay.py 并添加 --protocol b2-core-windows-v1、--manifest 与 --manifest-sha256。标注 JSON 分板提供 annotations，预测 JSONL 包含 model、side_id、mode（A0/step24）、protocol、complete、logical_expected、logical_seen、call_ids、boxes。清单指明 protocol、models、boards（每板恰为八个已选位置），预测和标注各需对应 SHA。不使用 B2 的局部清单代替整板结果。

最小合成示例位于脚本目录，使用 --protocol synthetic-v1、synthetic.annotations.json、synthetic.predictions.jsonl、synthetic.manifest.json，文件散列见 synthetic.sha256.json。预期 A0 0 TP，候选 1 TP。测试命令为 python -B scripts/phase1_rounds/round111-114/test_replay.py。

## B2 适配重放

发布 b2_fit.py 及其依赖。复现需要合法训练图片、锁定训练顺序及无标签开发位置清单。本机重建详细过程在执行交接中。环境变量 PCB_B2_RUN_ROOT 指向实验工作目录（其中提供 training.json，training 为 192 个顺序固定样本，probes 为四个诊断样本）。样本含 tile_uid、board_id、side_id、family_id、image_path、image_sha256、targets，每个目标含 label 和 bbox_norm1000。PCB_B2_CONFIG_ROOT 指向包含实际 model_config.json 的目录，内部模型与依赖覆盖路径用本机解析后的路径。PCB_B2_TRAIN_ROOT 指向含 train_corpus/tiles 的数据包。训练用 b2_fit.py MODEL --end 1 --deadline UNIX_SECONDS，首步通过后同一目录用 --resume --end 24。MODEL 为 qwen3、qwen2 或 deepseek。训练提交代码只改了本地路径注入和依赖位置。输入记录及完整重放前提以批次封存为准。
