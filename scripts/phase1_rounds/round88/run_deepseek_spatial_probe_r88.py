"""Round 88 Track A (Codex §5.3.2): DeepSeek-VL-1.3B-Chat Frozen-Vision Multi-Layer Spatial Readout Probe.
Strictly diagnostic (NOT native VLM detection score).
Extracts 24x24 (576-token) spatial maps from 4 frozen depths:
  1. early_vit_b5 (vision_tower.blocks[5])
  2. mid_vit_b11 (vision_tower.blocks[11])
  3. final_vision_model (model.vision_model output)
  4. post_aligner (model.aligner output)
Fits train-only 6x6-grid Dual Ridge Regression (5-fold board-grouped alpha CV) & PCA-128 2-layer MLP
on pure-train ds_zoom256_train.json (is_blank=False, board_id not in FORBIDDEN_IN_TRAIN),
and outputs strictly GT-free predictions on ds_zoom256_test_inputs_only.json + 3 negative controls:
  - shuffled_patch_control
  - shuffled_image_control
  - random_label_control
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

REPO_SRC = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R78_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\scripts")
for p in (R68_SCRIPTS, R78_SCRIPTS, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from prepare_r78_nl_corpora import FORBIDDEN_IN_TRAIN  # noqa: E402

DEEPSEEK_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\deepseek-ai--deepseek-vl-1.3b-chat\snapshots\master"
TRAIN_JSON = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\corpus\ds_zoom256_train.json")
TEST_IN_JSON = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\corpus\ds_zoom256_test_inputs_only.json")

R88_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round88-20261213")
RAW_DIR = R88_CACHE / "raw"
SEED = 88


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def _to_spatial_576(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().float().cpu()
    if arr.dim() == 2:
        arr = arr.unsqueeze(0)
    assert arr.dim() == 3 and arr.shape[0] == 1, f"Unexpected feature shape: {arr.shape}"
    if arr.shape[1] == 577:
        arr = arr[:, 1:, :]
    assert arr.shape[1] == 576, f"Expected 576 spatial tokens (24x24), got {arr.shape}"
    return arr[0].numpy()  # [576, D]


def _pool_6x6(tokens_576: np.ndarray, perm: np.ndarray | None = None) -> np.ndarray:
    if perm is not None:
        tokens_576 = tokens_576[perm]
    grid = tokens_576.reshape(24, 24, -1).reshape(6, 4, 6, 4, -1).mean(axis=(1, 3))
    return grid.reshape(-1).astype(np.float32)


def _xyxy_1000_to_cxcywh(bb: List[float]) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) / 1000.0 for v in bb]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    w = max(0.01, x2 - x1)
    h = max(0.01, y2 - y1)
    return np.array([cx, cy, w, h], dtype=np.float32)


def _cxcywh_to_xyxy_1000(pred: np.ndarray) -> List[float]:
    cx, cy, w, h = [float(v) for v in pred]
    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    w = min(max(w, 0.02), 1.0)
    h = min(max(h, 0.02), 1.0)
    x1 = max(0.0, (cx - 0.5 * w) * 1000.0)
    y1 = max(0.0, (cy - 0.5 * h) * 1000.0)
    x2 = min(1000.0, (cx + 0.5 * w) * 1000.0)
    y2 = min(1000.0, (cy + 0.5 * h) * 1000.0)
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def _fit_dual_ridge(X_tr: np.ndarray, Y_tr: np.ndarray, boards_tr: List[str], X_te: np.ndarray) -> Tuple[np.ndarray, float]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr = ((X_tr - mu) / sd).astype(np.float64)
    Z_te = ((X_te - mu) / sd).astype(np.float64)

    uniq_b = sorted(set(boards_tr))
    alphas = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
    best_alpha = 1000.0
    best_mse = float("inf")
    b_arr = np.array(boards_tr)

    for alpha in alphas:
        errs = []
        for b in uniq_b:
            va = b_arr == b
            tr = ~va
            if tr.sum() < 5 or va.sum() < 1:
                continue
            Xt, Yt = Z_tr[tr], Y_tr[tr].astype(np.float64)
            Xv, Yv = Z_tr[va], Y_tr[va].astype(np.float64)
            K = Xt @ Xt.T + alpha * np.eye(Xt.shape[0], dtype=np.float64)
            W_dual = np.linalg.solve(K, Yt)
            pv = (Xv @ Xt.T) @ W_dual
            errs.append(float(np.mean((pv - Yv) ** 2)))
        if errs and (sum(errs) / len(errs)) < best_mse:
            best_mse = sum(errs) / len(errs)
            best_alpha = alpha

    K_full = Z_tr @ Z_tr.T + best_alpha * np.eye(Z_tr.shape[0], dtype=np.float64)
    W_full = np.linalg.solve(K_full, Y_tr.astype(np.float64))
    pred_te = (Z_te @ Z_tr.T) @ W_full
    return pred_te.astype(np.float32), float(best_alpha)


def _fit_pca_mlp(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, seed: int = 88) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr = ((X_tr - mu) / sd).astype(np.float32)
    Z_te = ((X_te - mu) / sd).astype(np.float32)

    U, S, Vt = np.linalg.svd(Z_tr, full_matrices=False)
    k = min(128, Z_tr.shape[0] - 1, Vt.shape[0])
    proj = Vt[:k].T
    P_tr = torch.from_numpy((Z_tr @ proj).astype(np.float32))
    P_te = torch.from_numpy((Z_te @ proj).astype(np.float32))
    p_sd = P_tr.std(dim=0, keepdim=True) + 1e-6
    P_tr = P_tr / p_sd
    P_te = P_te / p_sd
    Y_t = torch.from_numpy(Y_tr.astype(np.float32))

    mlp = nn.Sequential(
        nn.Linear(k, 128),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(128, 4),
        nn.Sigmoid(),
    )
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-2)
    loss_fn = nn.SmoothL1Loss()
    mlp.train()
    for _ in range(400):
        opt.zero_grad()
        out = mlp(P_tr)
        loss = loss_fn(out, Y_t)
        loss.backward()
        opt.step()
    mlp.eval()
    with torch.inference_mode():
        return mlp(P_te).numpy()


def main() -> None:
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    train_raw = json.loads(TRAIN_JSON.read_text(encoding="utf-8"))["samples"]
    test_doc = json.loads(TEST_IN_JSON.read_text(encoding="utf-8"))
    assert test_doc.get("gt_included") is False
    test_raw = test_doc["samples"]

    train_pos = [x for x in train_raw if not x.get("is_blank", False)]
    test_pos = [x for x in test_raw if not x.get("is_blank", False)]
    assert len(test_pos) == 24, f"Expected 24 positive test views, got {len(test_pos)}"
    for x in train_pos:
        assert x["board_id"] not in FORBIDDEN_IN_TRAIN
        assert_not_sealed_board(x["board_id"])
        assert_not_sealed_path(Path(x["image_path"]))
    for x in test_pos:
        bid = x["query_id"].split("_")[2] if "s" in x["query_id"] else ""
        assert bid not in FORBIDDEN_SEALED_BOARDS
        assert_not_sealed_path(Path(x["image_path"]))

    t0 = time.perf_counter()
    processor = VLChatProcessor.from_pretrained(DEEPSEEK_DIR, local_files_only=True)
    model = MultiModalityCausalLM.from_pretrained(
        DEEPSEEK_DIR, local_files_only=True, torch_dtype=torch.bfloat16, device_map="cuda:0"
    ).eval()
    for p in model.parameters():
        p.requires_grad = False

    captured: Dict[str, torch.Tensor] = {}
    blocks = model.vision_model.vision_tower.blocks
    assert len(blocks) == 24

    def _hook(name: str):
        def fn(_mod, _inp, out):
            captured[name] = out.detach()
        return fn

    h1 = blocks[5].register_forward_hook(_hook("early_vit_b5"))
    h2 = blocks[11].register_forward_hook(_hook("mid_vit_b11"))

    layers = ("early_vit_b5", "mid_vit_b11", "final_vision_model", "post_aligner")
    train_tokens: Dict[str, List[np.ndarray]] = {ly: [] for ly in layers}
    test_tokens: Dict[str, List[np.ndarray]] = {ly: [] for ly in layers}
    Y_tr_list: List[np.ndarray] = []
    boards_tr: List[str] = []

    torch.cuda.reset_peak_memory_stats(0)

    def _extract_one(ip: Path, expected_sha: str) -> Dict[str, np.ndarray]:
        assert sha256_file(ip) == expected_sha
        with Image.open(ip) as im:
            rgb = im.convert("RGB")
        conv = [{"role": "User", "content": "<image_placeholder>Describe.", "images": ["img"]}, {"role": "Assistant", "content": ""}]
        prep = processor(conversations=conv, images=[rgb], force_batchify=True)
        px = prep.pixel_values
        if px.dim() == 5:
            px = px.squeeze(1)
        px = px.to("cuda:0", dtype=torch.bfloat16)
        captured.clear()
        with torch.inference_mode():
            vis_out = model.vision_model(px)
            al_out = model.aligner(vis_out)
        captured["final_vision_model"] = vis_out
        captured["post_aligner"] = al_out
        return {ly: _to_spatial_576(captured[ly]) for ly in layers}

    for ex in train_pos:
        feats = _extract_one(Path(ex["image_path"]), ex["image_sha256"])
        for ly in layers:
            train_tokens[ly].append(feats[ly])
        bb = json.loads(ex["target_text"])["bbox_2d"]
        Y_tr_list.append(_xyxy_1000_to_cxcywh(bb))
        boards_tr.append(ex["board_id"])

    for ex in test_pos:
        feats = _extract_one(Path(ex["image_path"]), ex["image_sha256"])
        for ly in layers:
            test_tokens[ly].append(feats[ly])

    h1.remove()
    h2.remove()
    peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    extract_s = round(time.perf_counter() - t0, 3)

    Y_tr = np.stack(Y_tr_list, axis=0)
    rng = np.random.default_rng(SEED)
    perm_patch = rng.permutation(576)
    perm_img = np.roll(np.arange(len(test_pos)), 3)  # shifts across distinct pair_ids (24 views = 8 pairs * 3)
    perm_lbl = rng.permutation(len(Y_tr))

    probe_outputs: Dict[str, Any] = {}
    test_qids = [ex["query_id"] for ex in test_pos]
    test_pair_ids = [ex["pair_id"] for ex in test_pos]
    test_variants = [ex["variant"] for ex in test_pos]

    def _pack_preds(pred_cxcywh: np.ndarray) -> List[Dict[str, Any]]:
        out = []
        for idx in range(len(test_qids)):
            out.append({
                "query_id": test_qids[idx],
                "pair_id": test_pair_ids[idx],
                "variant": test_variants[idx],
                "pred_bbox_2d": _cxcywh_to_xyxy_1000(pred_cxcywh[idx]),
            })
        return out

    layer_alphas: Dict[str, float] = {}
    for ly in layers:
        X_tr = np.stack([_pool_6x6(tk) for tk in train_tokens[ly]], axis=0)
        X_te = np.stack([_pool_6x6(tk) for tk in test_tokens[ly]], axis=0)
        p_ridge, alpha = _fit_dual_ridge(X_tr, Y_tr, boards_tr, X_te)
        p_mlp = _fit_pca_mlp(X_tr, Y_tr, X_te, seed=SEED)
        layer_alphas[ly] = alpha
        probe_outputs[f"{ly}__ridge"] = {"layer": ly, "head": "ridge_6x6", "control": "none", "alpha": alpha, "preds": _pack_preds(p_ridge)}
        probe_outputs[f"{ly}__mlp"] = {"layer": ly, "head": "mlp_pca128", "control": "none", "preds": _pack_preds(p_mlp)}

        if ly in ("final_vision_model", "post_aligner"):
            X_te_sp = np.stack([_pool_6x6(tk, perm=perm_patch) for tk in test_tokens[ly]], axis=0)
            p_sp_r, _ = _fit_dual_ridge(X_tr, Y_tr, boards_tr, X_te_sp)
            p_sp_m = _fit_pca_mlp(X_tr, Y_tr, X_te_sp, seed=SEED)
            probe_outputs[f"{ly}__ridge__shuffled_patch"] = {"layer": ly, "head": "ridge_6x6", "control": "shuffled_patch", "preds": _pack_preds(p_sp_r)}
            probe_outputs[f"{ly}__mlp__shuffled_patch"] = {"layer": ly, "head": "mlp_pca128", "control": "shuffled_patch", "preds": _pack_preds(p_sp_m)}

            X_te_si = X_te[perm_img]
            p_si_r, _ = _fit_dual_ridge(X_tr, Y_tr, boards_tr, X_te_si)
            p_si_m = _fit_pca_mlp(X_tr, Y_tr, X_te_si, seed=SEED)
            probe_outputs[f"{ly}__ridge__shuffled_image"] = {"layer": ly, "head": "ridge_6x6", "control": "shuffled_image", "preds": _pack_preds(p_si_r)}
            probe_outputs[f"{ly}__mlp__shuffled_image"] = {"layer": ly, "head": "mlp_pca128", "control": "shuffled_image", "preds": _pack_preds(p_si_m)}

            Y_tr_rl = Y_tr[perm_lbl]
            p_rl_r, _ = _fit_dual_ridge(X_tr, Y_tr_rl, boards_tr, X_te)
            p_rl_m = _fit_pca_mlp(X_tr, Y_tr_rl, X_te, seed=SEED)
            probe_outputs[f"{ly}__ridge__random_label"] = {"layer": ly, "head": "ridge_6x6", "control": "random_label", "preds": _pack_preds(p_rl_r)}
            probe_outputs[f"{ly}__mlp__random_label"] = {"layer": ly, "head": "mlp_pca128", "control": "random_label", "preds": _pack_preds(p_rl_m)}

    preds_p = RAW_DIR / "r88_ds_spatial_probe_preds.json"
    preds_doc = {
        "schema_version": "r88_ds_spatial_probe_preds_v1",
        "diagnostic_probe_not_native_detection": True,
        "gt_read_during_probe_fit_and_infer": False,
        "train_samples": len(train_pos),
        "test_samples": len(test_pos),
        "probes": probe_outputs,
    }
    preds_p.write_text(json.dumps(preds_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    meta = {
        "arm": "deepseek_r88_frozen_vision_spatial_probe",
        "train_samples": len(train_pos),
        "test_samples": len(test_pos),
        "token_dims": {ly: int(train_tokens[ly][0].shape[1]) for ly in layers},
        "ridge_cv_alphas": layer_alphas,
        "wall_s": extract_s,
        "peak_vram_mib": peak_vram,
        "preds_sha256": sha256_file(preds_p),
        "gt_read_during_probe_fit_and_infer": False,
    }
    (RAW_DIR / "r88_ds_spatial_probe_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DS_SPATIAL_PROBE_R88_OK train={len(train_pos)} test={len(test_pos)} probes={len(probe_outputs)} dims={meta['token_dims']} wall={extract_s}s peak={peak_vram} MiB")


if __name__ == "__main__":
    main()
