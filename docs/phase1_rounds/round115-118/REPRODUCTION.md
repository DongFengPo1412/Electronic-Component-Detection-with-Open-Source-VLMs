# R115–R118 复现

## 所需文件

GPU 训练与推理需要合法获得的图片、模型和对应软件环境。R109 的原始图转输入与 R111 的训练输入规格见 [原说明](../round111-114/REPRODUCTION.md)。历史表和当前 B2 的正式分数来自本地签入指纹所对应的输入，公开仓库包含汇总、脚本及合成夹具。模型权重与私人运行记录由本地交接管理。

- 运行目录内的 training.json 保持 192 条 training 及 4 条 probes，字段和排序沿用 R111。训练图片路径按本地授权根解释。格式验证另需同模型 tokens_MODEL.json。GPU 推理计划逐位置提供 call_id、image_sha256、image_path、approved_image_root、side_id、board_id、family_id、mode、tile_index、roi_w 和 roi_h。计划外层含 gt_included=false、同序 call_ids 和 attempt。
- 环境变量 PCB_B2_RUN_ROOT 指向独立训练输出目录，PCB_B2_CONFIG_ROOT 指向实际 model_config.json 所在目录，PCB_B2_TRAIN_ROOT 指向含 train_corpus/tiles 的根。配置示例给出原始提示和种子，快照及依赖覆盖必须在本地解析。版本使用 Torch 2.5.1+cu121、PEFT 0.21.2、bitsandbytes 0.50.2。Qwen2 和 DeepSeek 使用 Transformers 4.46.3，Qwen3 使用 4.57.6。
- 训练入口为 scripts/phase1_rounds/round115-118/train.py MODEL --end 1 --deadline UNIX_SECONDS。首步通过后同目录使用 --resume --end 24。使用各模型原始快照。推理入口为 scripts/phase1_rounds/round115-118/runner/worker.py MODEL PLAN CONFIG OUTPUT。调用时设 B2_PROCESS_DEADLINE 为 UNIX 秒，B2_CHECKPOINT 为 step06、step12、step18 或 step24。留空表示基座。已保存适配器需与状态 SHA 匹配后才会载入。从父进程施加实际累计预算。
- 授权历史清单的提取、首步等价预检、批次级进程记账、各类监控曲线、单请求归因和完整历史归档重建使用本地交接脚本，尚无独立发行的数据构建包。公开的训练与推理脚本供应同规格算子和入口。本次验证为本机正式执行、历史框 CPU 重放与公开合成样例。

## CPU 重放

历史 A 使用原 [R109 入口](../round107-110/README.md)，核对 36 组和 1,536 条主请求。该入口通过相邻 round111-114 目录中的 verify_replay.py 校验输入。第一波可走原 [局部协议](../round111-114/REPRODUCTION.md)。现有真实归档的公共重放命令如下。

```text
python -B scripts/phase1_rounds/round115-118/replay.py --mode partial --lock PATH_TO_LOCK --data INPUT_DIRECTORY --output NEW_CSV
```

数据目录含 predictions.jsonl、annotations.json、requests.csv、identity.json。identity 标定三款、三种配置、六板和固定位置。预测按模型、配置和板提供 call_ids、boxes、complete，框采用原图 xyxy。标注列表逐板含 ann_id、label、bbox。请求表只接受 received 或 not_run_or_incomplete。可信锁 SHA 随仓库提交固定，不能用另造索引覆盖。正式模式要求全部 54 组、432 个主请求。技术受阻时用 --mode partial 保留实际可计分组。两模式输出每组 Micro-F1、TP75、几何覆盖及标注 ID。

合成校验使用相同 CLI 并设 --mode synthetic、--data 为脚本目录的 synthetic、--lock 为该目录的 lock.json。期望三个方案分别命中 0、0、1。原图、模型和原始生成均无需载入。


从仓库根目录运行公开合成例。输出文件请使用首次写入的路径，Windows 下也可以将末项替换为独立缓存中的绝对文件名。

~~~text
python -B scripts/phase1_rounds/round115-118/replay.py --mode synthetic --data scripts/phase1_rounds/round115-118/synthetic --lock scripts/phase1_rounds/round115-118/synthetic/lock.json --output NEW_CSV
~~~

CPU 依赖 NumPy 和 SciPy，并加载相邻 scripts/phase1_rounds/round107-110/metrics.py。归档输入及合成输入的信任锚点在同目录 trusted_sha256.json 中。此前实际归档只满足 partial，formal 在该包上预期返回非零。权重、真实图像、标注和原始回执需按相关许可合法取得。R119 验证了已提交评分代码的 CPU 重放。异机 GPU 生成仍待单独验证。
