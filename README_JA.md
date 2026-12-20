# Electronic Component Detection with Open-Source VLMs

[简体中文](README.md) · [English](README_EN.md) · [日本語](README_JA.md)

PCB 上の電子部品の位置と種類を判定するために、オープンな視覚言語モデルを比較する研究プロジェクトです。ローカルの実験用アプリで検出、モデル間の比較、保存済みの予測結果の再生ができます。

## 評価範囲

主比較には開発に使用した FICS-PCB の基板 6 枚の DSLR 画像を用いました。アノテーションは 583 件、リクエストは 1,536 件です。画像を分割してモデルに直接入力する条件と、候補を再検証する条件を区別しています。

| 処理方法 | Micro-F1 |
| --- | ---: |
| Qwen3、分割画像を直接入力 | 16.95% |
| Qwen2、分割画像を直接入力 | 5.78% |
| DeepSeek、分割画像を直接入力 | 0% |
| Qwen3、候補を再検証する K11 | 81.49% |

K11 の結果は上記 6 枚に対する値です。R191–R194 の追加案は採択基準に達しませんでした。過去の基板 8 枚の実験は評価条件が異なります。[研究のまとめ](docs/RESEARCH_CLOSEOUT.md)と[実験履歴](README.md)に詳細を記載しています。

## ローカル実験用アプリ

第 2 段階は研究用の試作です。基板 2 枚の確認済み領域 6 か所では、正検出 39 件、誤検出 26 件、見逃し 29 件で F1 は 58.65% でした。別の切り出し画像の実験では、60 問中 21 問で個数が正解と一致しました。いずれも評価した領域での結果です。

[評価処理](src/pcb_vlm/evaluation/final_demo_service.py)では対象クラスと指定範囲で絞り込んだ後、各検出枠を確認済み領域に割り当てます。出力の `unscored_query_predictions` は元の予測のうち採点対象から外れた総数です。`outside_eval_windows` はクラスと範囲の条件を満たした後に確認済み領域から外れた件数です。同じ領域内で IoU ≥ 0.50 を条件に照合します。

## 再現手順

リポジトリのルートで評価範囲とアプリのテストを実行します。

```bash
python -m pytest -q tests/test_round32_scope_validation_and_alignment.py tests/test_phase2_application_contract.py tests/test_phase2_query_scope.py
```

推論時は画像とモデルの重みをローカルに用意し、[実行設定の例](configs/fics_local_runtime.example.yaml)を参照してパスを指定します。[起動設定の例](configs/fics_final_demo.example.json)をコピーし、作業ディレクトリ、実行設定、結果の索引を指定します。再生コマンド、GPU の依存関係と過去の実験については[中国語版](README.md)を参照してください。
