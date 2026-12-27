# `A134 + 原 K11` 离线复算与运行说明

[实验结论与总表](../../docs/development/a_plus_k11/README.md) · [事前约定](../../docs/development/a_plus_k11/protocol.md)

## 离线复算（无需 GPU / 图片 / 权重）

```bash
python -B docs/development/a_plus_k11/recheck.py
```

脚本仅读取 `docs/development/a_plus_k11/` 下的公开 CSV/JSON 汇总，独立核验：
1. `totals.csv` 中所有方案的 `TP + FP = pred`、`TP + FN = 583`、`Precision / Recall / Micro-F1 / Macro6 / SAE / MAE`；
2. `by_board.csv`、`by_class.csv`、`count36.csv` 与 `totals.csv` 的逐项加总一致性；
3. `by_family.csv` 的四个家族 F1 与四个 LOFO 差值；
4. `decision.json` 中 5 项强制门槛、4 项建议保护项与最终裁决 `REJECT_KEEP_OLD_K11`。

## 原始推理依赖（仅限具备合法本地数据的环境）

原始运行在 Windows、RTX 4060 Laptop 8 GB、Python 3.10.20、PyTorch 2.5.1+cu121、Transformers 4.57.6、PEFT 0.21.2 上完成，依次执行四个阶段：
1. **身份核验与历史复现**：校验基座、`R88`、`R97`、6 份 `A134` 板级输出及 6 份原图摘要，离线复原 `G_direct / G_K10 / G_K01 / G_R88_1v_orig / G_K11 / A134_direct` 逐框一致；
2. **裁片准备与锁盘**：对 `A134` 的 595 个框按原图渲染 2,380 张 `R88`（448 px，1.8×）与 2,380 张 `R97`（504 px，2.6×）四方向视图（含几何旋转对齐自检），锁定输入清单与摘要；
3. **单次封存推理**：原生 BF16 下分两进程执行 `R88` 与 `R97`（共 4,760 次判读），显式记录批次构成与混合旋转警告；
4. **先锁盘后评分**：校验全部 4,760 条回复与 7 组预测摘要后读取参考标注，经双评分实现（`dual_scorers_r68` 与独立 `crosscheck.py`）零分歧核验后生成公开汇总表。

原始图像、参考标注、模型权重、适配器和原始回复均不在本仓库分发。
