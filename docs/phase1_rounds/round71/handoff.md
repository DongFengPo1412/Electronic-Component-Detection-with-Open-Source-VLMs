# Phase 1 Round 71 — DeepSeek L1/L2 Ablation & Qwen2 Native-Tag SFT Handoff

## 1. Protocol & Integrity
- **Pre-GT Lock**: `gt_read_during_inference=False`, `predictions.jsonl` SHA-256=`434e4a3c4b4cd079...`.
- **Dual Scorer Parity**: `all_dual_scorers_exact=True` (`repo_r41 == cleanroom_v1`, 0 discrepancies).
- **Train Corpus Isolation**: 240 tiles from strictly 19 pure `train_pool` board sides across 7 physical families (`0` overlap with `DSLR_DEV_6FAM`, `s28/s29`, `s23`, `s31_front`, or sealed boards).

## 2. Qwen2-VL-2B Native-Tag SFT on Unseen-Family `s20_front` (111 GT, 35 tiles @ 576 tokens)

| Checkpoint | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 | Geom 1-to-1 TP | Weak TP (`ind/dio/tra`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen2 Base T_768` (R69) | 5 | 68 | 106 | 0.0685 | 0.0450 | 0.0543 | - | - | ind:0/3, dio:0/9, tra:0/2 |
| `Qwen3 Base Compact1024` (R70) | 26 | 195 | 85 | 0.1176 | 0.2342 | 0.1566 | 0.1583 | 42 | - |
| **`Qwen2 R71 Native SFT`** | **10** | **136** | **101** | **0.0685** | **0.0901** | **0.0778** | **0.0525** | **27** | inductor:0/3, diode:0/9, transistor:0/2 |

- **Qwen2 Diagnostics**: `train=5956.043s` (`peak=8441.9 MiB`, `loss=1.3423 -> 0.4871`), `infer=2437.5s` (`peak=5469.0 MiB`), `patch_embed` float pre-hook verified (`['torch.float32']` + `35/35` infer calls), `parse_status={'ok': 31, 'explicit_empty': 4}`.

## 3. DeepSeek-VL-1.3B-Chat L1 Presence & L2 Quadrant Flip Ablation (Unseen `s20_front` & `DSLR_DEV` Family Controls)

| Arm | L1 Bal Acc | L1 Pos Rec | L1 Neg Spec | L1 Blank | L2 Acc (`/24`) | L2 3-Way Flip (`/8`) | L2 Const Collapse | L2 Blank (`none`) |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `Base Zero-Shot` (R70) | 50.00% | 100.00% | 0.00% | 0/4 | 29.17% (7/24) | 0/8 | 0/8 | 1/4 |
| `ds_llm_only` (R71) | 58.33% | 58.33% | 58.33% | 4/4 | 66.67% (16/24) | 2/8 | 0/8 | 4/4 |
| `ds_aligner_llm` (R71) | 54.16% | 83.33% | 25.00% | 4/4 | 79.17% (19/24) | 4/8 | 0/8 | 4/4 |
