# R125–R128 离线启动、回归与回退

使用当前仓库、项目 Python 环境和有权限的既有权重。冻结模型、提示、题目和原始资料由本机研究交接提供。公开仓库只分发软件、合成测试与汇总数据。

1. 准备本机运行配置、R109 风格冻结协议、带 `id/text/labels/region/prompt` 的十题 JSON。协议里的 `models` 使用完整模型名，并给每项填写 `snapshot_dir`、`prompt` 和适用的 `overlay`。运行配置里的模型键使用 `qwen2`、`qwen3`、`deepseek` 和 `yolo11n_fics_r15`。三模型本机快照目录与冻结协议相同。
2. 从仓库执行下列命令。所有占位文件需由授权的本机资产填写，输出和工作区在任务专用目录。

```powershell
python -B scripts/prepare_phase2_candidate.py --runtime runtime.local.json --protocol frozen.local.json --questions questions.local.json --output <CONFIG_DIR> --workspace <EMPTY_RUN_DIR>
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:YOLO_OFFLINE = "true"
$env:PYTHONDONTWRITEBYTECODE = "1"
python -B scripts/fics_final_demo.py --config <CONFIG_DIR>/launch.json --check-only
python -B scripts/fics_final_demo.py --config <CONFIG_DIR>/launch.json
```

3. Chrome 打开 `http://127.0.0.1:8834/`。上传与推理使用网页控件。保留真实网络与任务回执，锁定原始预测后才可导入标注。对比页的已完成模型列可打开筛选，筛选耗时与已有模型调用分开统计。G 使用 Qwen3 固定原句重新推理。JSON 含完整原文。
4. 合成回归如下。保留历史标签索引的测试按环境跳过，正式样本回放需要本机已锁授权资料。

```powershell
$env:PYTHONPATH = "$(Get-Location)/src;$(Get-Location)/tests"
python -B -m pytest -p no:cacheprovider -q tests/test_phase2_application_contract.py tests/test_phase2_query_scope.py tests/test_round32_scope_validation_and_alignment.py tests/test_final_demo.py
node --check scripts/static_r28/r28_app.js
```

5. 如需回退，可在专用任务目录独立检出 `ed04022e51ff3e5a73591fdebf8a604fcd9ec671`（Git 归档或 detached worktree），用旧代码、独立空运行目录和本机授权配置启动。保留旧评分证据副本。不要在原 R121–R124 工作区执行回退或重放，也不要重置主仓。

[本批执行结果](README.md)
