"""Prepare Round 79 Simulated Mobile-Capture Robustness Dataset:
- Select 18 rich unseen 768x768 tiles (3 per board across all 6 DSLR_DEV_6FAM families)
- Render 5 deterministic conditions per tile = 90 images:
  clean, blur_sigma1_5, jpeg_q25, lowlight_glare, perspective_tilt
- Verify H_fwd @ H_inv == I (<1e-6) and project GT bounding boxes cleanly
- Write GT-free r79_robust_90_inputs_only.json & sealed_r79_robust_90_gt.json
"""
from __future__ import annotations

import io
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import file_sha256  # noqa: E402
from dslr_lib_r70 import PAD_RGB, TileSpec  # noqa: E402

R70_INPUTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\r70_inputs_only.json")
R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R77_INPUTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round77-20261213\inputs\r77_5board_t768_inputs_only.json")

R79_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213")
R79_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round79-20261213")

SEED = 79
CONDITIONS = ("clean", "blur_sigma1_5", "jpeg_q25", "lowlight_glare", "perspective_tilt")

SRC_QUAD = [(0.0, 0.0), (768.0, 0.0), (768.0, 768.0), (0.0, 768.0)]
DST_QUAD = [(54.0, 18.0), (714.0, 42.0), (748.0, 750.0), (22.0, 726.0)]


def solve_perspective_pair(
    src_pts: Sequence[Tuple[float, float]],
    dst_pts: Sequence[Tuple[float, float]],
) -> Tuple[Tuple[float, ...], np.ndarray, np.ndarray]:
    """Solve H_inv mapping dst -> src (Pillow PERSPECTIVE coeffs) and H_fwd = inv(H_inv)."""
    A = []
    b = []
    for (xs, ys), (xd, yd) in zip(src_pts, dst_pts):
        A.append([xd, yd, 1.0, 0.0, 0.0, 0.0, -xd * xs, -yd * xs])
        b.append(xs)
        A.append([0.0, 0.0, 0.0, xd, yd, 1.0, -xd * ys, -yd * ys])
        b.append(ys)
    coeffs = np.linalg.solve(np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64))
    a, bb, c, d, e, f, g, h = coeffs.tolist()
    H_inv = np.array([[a, bb, c], [d, e, f], [g, h, 1.0]], dtype=np.float64)
    H_fwd = np.linalg.inv(H_inv)
    eye_err = float(np.max(np.abs(H_fwd @ H_inv - np.eye(3, dtype=np.float64))))
    assert eye_err < 1e-6, f"Homography inverse check failed: err={eye_err}"
    # Also verify forward mapping of SRC_QUAD hits DST_QUAD
    for (xs, ys), (xd, yd) in zip(src_pts, dst_pts):
        p = H_fwd @ np.array([xs, ys, 1.0], dtype=np.float64)
        px, py = p[0] / p[2], p[1] / p[2]
        assert abs(px - xd) < 1e-4 and abs(py - yd) < 1e-4
    return (a, bb, c, d, e, f, g, h), H_inv, H_fwd


def project_box_homography(bb: Sequence[float], H_fwd: np.ndarray, w: int = 768, h: int = 768) -> List[float] | None:
    x1, y1, x2, y2 = [float(v) for v in bb]
    corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    pxs, pys = [], []
    for x, y in corners:
        p = H_fwd @ np.array([x, y, 1.0], dtype=np.float64)
        pxs.append(float(p[0] / p[2]))
        pys.append(float(p[1] / p[2]))
    nx1 = max(0.0, min(float(w), min(pxs)))
    ny1 = max(0.0, min(float(h), min(pys)))
    nx2 = max(0.0, min(float(w), max(pxs)))
    ny2 = max(0.0, min(float(h), max(pys)))
    if nx2 - nx1 <= 2.0 or ny2 - ny1 <= 2.0:
        return None
    return [round(nx1, 3), round(ny1, 3), round(nx2, 3), round(ny2, 3)]


def apply_lowlight_glare(rgb: Image.Image, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    # Dimming + warm tint + contrast reduction
    arr[:, :, 0] *= 0.66
    arr[:, :, 1] *= 0.62
    arr[:, :, 2] *= 0.56
    mean_v = float(arr.mean())
    arr = (arr - mean_v) * 0.88 + mean_v
    # Soft radial glare in upper-right quadrant
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - 0.82 * w) / (0.35 * w)
    dy = (yy - 0.18 * h) / (0.35 * h)
    glare = 28.0 * np.exp(-(dx * dx + dy * dy))
    arr += glare[:, :, None]
    # Sensor noise
    noise = rng.normal(0.0, 6.0, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def apply_jpeg_q25(rgb: Image.Image) -> Image.Image:
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=25, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as dec:
        return dec.convert("RGB")


def main() -> None:
    R79_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    deg_dir = R79_CACHE / "inputs" / "degraded"
    deg_dir.mkdir(parents=True, exist_ok=True)

    coeffs, _, H_fwd = solve_perspective_pair(SRC_QUAD, DST_QUAD)
    rng = np.random.default_rng(SEED)

    r77_boards = json.loads(R77_INPUTS.read_text(encoding="utf-8"))["boards"]
    r70_s20 = json.loads(R70_INPUTS.read_text(encoding="utf-8"))["s20_front_t768"]
    spec_fields = set(TileSpec.__dataclass_fields__.keys())

    tiles_by_sid: Dict[str, List[Dict[str, Any]]] = {}
    for b in r77_boards:
        tiles_by_sid[b["side_id"]] = b["tiles"]
    tiles_by_sid["s20_front"] = [
        {
            "side_id": "s20_front",
            "board_id": "s20",
            "family_id": "FICS_UNIQ_S20",
            "tile_index": int(t["tile_index"]),
            "tile_spec": {k: v for k, v in t.items() if k in spec_fields},
            "image_path": t["image_path"],
            "image_sha256": t["image_sha256"],
        }
        for t in r70_s20["tiles"]
    ]

    w6_raw = json.loads(R70_SEALED_GT.read_text(encoding="utf-8"))["w_roi_6board"]
    gt_by_sid = w6_raw if isinstance(w6_raw, dict) else {b["side_id"]: b for b in w6_raw}

    selected_tiles: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
    for sid in ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front"):
        assert_not_sealed_board(gt_by_sid[sid]["board_id"])
        anns = gt_by_sid[sid]["annotations"]
        cands = []
        for t_rec in tiles_by_sid[sid]:
            t = TileSpec(**t_rec["tile_spec"])
            local_boxes: List[Dict[str, Any]] = []
            for a in anns:
                x1, y1, x2, y2 = [float(v) for v in a["bbox"]]
                ix1, iy1 = max(x1, float(t.roi_x1)), max(y1, float(t.roi_y1))
                ix2, iy2 = min(x2, float(t.roi_x2)), min(y2, float(t.roi_y2))
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                frac = ((ix2 - ix1) * (iy2 - iy1)) / max(1e-6, (x2 - x1) * (y2 - y1))
                if frac < 0.70:
                    continue
                lx1, ly1, lx2, ly2 = ix1 - t.roi_x1, iy1 - t.roi_y1, ix2 - t.roi_x1, iy2 - t.roi_y1
                local_boxes.append({"id": a["ann_id"], "label": a["label"], "bbox_xyxy": [round(lx1, 3), round(ly1, 3), round(lx2, 3), round(ly2, 3)]})
            if len(local_boxes) < 4:
                continue
            cls_set = {b["label"] for b in local_boxes}
            rare_cnt = sum(1 for b in local_boxes if b["label"] in ("inductor", "diode", "transistor", "ic"))
            score = len(cls_set) * 12 + rare_cnt * 6 + min(15, len(local_boxes))
            cands.append((score, t_rec, local_boxes))

        cands.sort(key=lambda x: (-x[0], x[1]["tile_index"]))
        # Pick 3 diverse non-adjacent tiles if available
        picked: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
        used_idx: List[int] = []
        for _, t_rec, lboxes in cands:
            ti = int(t_rec["tile_index"])
            if all(abs(ti - ui) >= 2 for ui in used_idx):
                picked.append((t_rec, lboxes))
                used_idx.append(ti)
            if len(picked) == 3:
                break
        if len(picked) < 3:
            for _, t_rec, lboxes in cands:
                if int(t_rec["tile_index"]) not in used_idx:
                    picked.append((t_rec, lboxes))
                    used_idx.append(int(t_rec["tile_index"]))
                if len(picked) == 3:
                    break
        assert len(picked) == 3, f"Could not pick 3 tiles for {sid}"
        selected_tiles.extend(picked)

    assert len(selected_tiles) == 18

    eval_cases: List[Dict[str, Any]] = []
    sealed_gt: Dict[str, Any] = {}
    cond_gt_counts: Counter = Counter()

    for t_rec, local_boxes in selected_tiles:
        sid = t_rec["side_id"]
        tidx = int(t_rec["tile_index"])
        tkey = f"{sid}_t{tidx:03d}"
        ip = Path(t_rec["image_path"])
        assert_not_sealed_path(ip)
        assert file_sha256(ip) == t_rec["image_sha256"]
        with Image.open(ip) as im:
            clean_rgb = im.convert("RGB")

        variants: Dict[str, Tuple[Image.Image, List[Dict[str, Any]]]] = {
            "clean": (clean_rgb, local_boxes),
            "blur_sigma1_5": (clean_rgb.filter(ImageFilter.GaussianBlur(radius=1.5)), local_boxes),
            "jpeg_q25": (apply_jpeg_q25(clean_rgb), local_boxes),
            "lowlight_glare": (apply_lowlight_glare(clean_rgb, rng), local_boxes),
        }

        persp_img = clean_rgb.transform(
            (768, 768),
            Image.Transform.PERSPECTIVE,
            coeffs,
            resample=Image.Resampling.BICUBIC,
            fillcolor=PAD_RGB,
        )
        persp_boxes: List[Dict[str, Any]] = []
        for b in local_boxes:
            pb = project_box_homography(b["bbox_xyxy"], H_fwd, 768, 768)
            if pb is not None:
                persp_boxes.append({"id": b["id"], "label": b["label"], "bbox_xyxy": pb})
        variants["perspective_tilt"] = (persp_img, persp_boxes)

        for cond in CONDITIONS:
            img_out, gt_boxes = variants[cond]
            cid = f"rob_{cond}__{tkey}"
            out_p = deg_dir / f"{cid}.png"
            img_out.save(out_p, format="PNG")
            tspec = TileSpec(**t_rec["tile_spec"])
            eval_cases.append(
                {
                    "case_id": cid,
                    "condition": cond,
                    "tile_key": tkey,
                    "side_id": sid,
                    "board_id": t_rec["board_id"],
                    "family_id": t_rec["family_id"],
                    "tile_index": tidx,
                    "valid_w": 768 if cond == "perspective_tilt" else int(tspec.valid_w),
                    "valid_h": 768 if cond == "perspective_tilt" else int(tspec.valid_h),
                    "image_path": str(out_p),
                    "image_sha256": file_sha256(out_p),
                }
            )
            sealed_gt[cid] = {"condition": cond, "side_id": sid, "width": 768, "height": 768, "boxes": gt_boxes}
            cond_gt_counts[cond] += len(gt_boxes)

    assert len(eval_cases) == 90
    in_p = R79_CACHE / "inputs" / "r79_robust_90_inputs_only.json"
    in_p.write_text(
        json.dumps({"schema_version": "r79_robust_90_inputs_only_v1", "gt_included": False, "conditions": list(CONDITIONS), "total_cases": len(eval_cases), "cases": eval_cases}, indent=2),
        encoding="utf-8",
    )
    gt_p = R79_CACHE / "inputs" / "sealed_r79_robust_90_gt.json"
    gt_p.write_text(
        json.dumps({"schema_version": "r79_sealed_robust_90_gt_v1", "cond_gt_counts": dict(cond_gt_counts), "gt_by_case": sealed_gt}, indent=2),
        encoding="utf-8",
    )

    protocol = {
        "round": "phase1_round79",
        "seed": SEED,
        "objective": "Part A: Simulated Smartphone-Capture Robustness (18 unseen tiles across 6 families x 5 conditions = 90 images) + Part B: 6-Family (583 GT) Error Ceiling Decomposition",
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS),
        "conditions": list(CONDITIONS),
        "perspective_src_quad": SRC_QUAD,
        "perspective_dst_quad": DST_QUAD,
        "robust_inputs_90": {"path": str(in_p), "sha256": file_sha256(in_p), "gt_included": False},
        "arms": ["qwen3_s1_600", "qwen3_s1_600_crop7v3_pure", "qwen2_s1_600", "qwen2_s1_600_2stage_pure"],
    }
    (R79_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("cond_gt_counts:", json.dumps(dict(cond_gt_counts)))
    print("STEP1_R79_OK")


if __name__ == "__main__":
    main()
