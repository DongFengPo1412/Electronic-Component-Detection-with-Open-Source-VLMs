# 本地配置与复现

使用与第一阶段冻结记录相同的模型快照及环境。准备独立 workspace，保持旧版本入口可用。

1. 在独立目录建立运行配置和启动 JSON。启动 JSON 指定 `workspace_root`、`runtime_config`、`host: 127.0.0.1`、`port: 8833` 与 `allow_port_fallback: false`。历史页从此 workspace 的任务读取。公开版本中的旧研究索引需另行显式提供，申请本批数据访问时仅使用已批准清单。
2. 复合检测用 `models.yolo11n_fics_r15.weights`、`dependency_overlay` 与 `default_composite_detector_preset: fics_yolo11n_r15`。该网页路径为 640px 切片，20% 重叠，固定置信度 0.25，切片内和跨片同类 NMS 为 0.50。运行摘要为最终依据。
3. 可选的 `phase2_vlm_protocol` 和 `phase2_vlm_questions` 指向本机绝对路径。前者采用 [R109 工作器](../../../scripts/phase1_rounds/round107-110/worker.py) 的配置结构，含三个模型的快照、精确提示、依赖覆盖及 512 token 上限。后者为当前验收问题列表，每项提供 `text` 和同协议的 `prompt`。指定这两个文件后，基础 W 模式使用冻结单图调用，纯 VLM 指令以固定问题原句触发。VLM 的绝对路径、权重摘要、完整模板和本批数据条件留在本机交接清单。
4. 在无关目录预检并启动。Windows 使用 Bash 以外的适当转义和引号。

```text
python -B REPO/scripts/fics_final_demo.py --config LOCAL_LAUNCH_JSON --check-only
python -B REPO/scripts/fics_final_demo.py --config LOCAL_LAUNCH_JSON
```

局部评分先检查同图 COCO 标识，再按原图框中心分配唯一窗口。查询评分与板级评分各保留原结果。导出含局部范围与实际纳入数量。合成回归命令如下。

```text
python -B -m pytest --import-mode=prepend -q tests/test_phase2_query_scope.py tests/test_round32_scope_validation_and_alignment.py
```

完整应用实测需本机合法获得的公开图片、局部标注、GPU 和模型环境。构建与读取数据按实际授权执行。仓库提供代码、结果汇总和合成回归。
