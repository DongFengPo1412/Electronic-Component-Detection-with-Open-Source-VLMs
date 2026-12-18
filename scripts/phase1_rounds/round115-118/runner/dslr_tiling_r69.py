"""Fixed W/T ROI tiling, midline ownership, same-class NMS, and native VLM parsers for Round 69."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

CANONICAL_SIX: Tuple[str, ...] = (
    "capacitor",
    "resistor",
    "inductor",
    "diode",
    "transistor",
    "ic",
)

LABEL_ALIASES: Dict[str, str] = {
    "capacitor": "capacitor",
    "capacitors": "capacitor",
    "cap": "capacitor",
    "resistor": "resistor",
    "resistors": "resistor",
    "res": "resistor",
    "inductor": "inductor",
    "inductors": "inductor",
    "ind": "inductor",
    "coil": "inductor",
    "choke": "inductor",
    "diode": "diode",
    "diodes": "diode",
    "led": "diode",
    "zener": "diode",
    "transistor": "transistor",
    "transistors": "transistor",
    "mosfet": "transistor",
    "bjt": "transistor",
    "fet": "transistor",
    "ic": "ic",
    "ics": "ic",
    "integrated circuit": "ic",
    "integrated_circuit": "ic",
    "chip": "ic",
    "microchip": "ic",
    "microcontroller": "ic",
}

PAD_RGB: Tuple[int, int, int] = (127, 127, 127)
TILE_SIZE_DEFAULT = 768
OVERLAP_DEFAULT = 0.20
STRIDE_DEFAULT = int(round(TILE_SIZE_DEFAULT * (1.0 - OVERLAP_DEFAULT)))  # 614


@dataclass(frozen=True)
class TileSpec:
    tile_index: int
    row: int
    col: int
    roi_x1: int
    roi_y1: int
    roi_x2: int  # global inclusive-bound end in full image coords
    roi_y2: int
    valid_w: int
    valid_h: int
    tile_size: int
    own_gx1: float  # global midline ownership [own_gx1, own_gx2)
    own_gy1: float
    own_gx2: float
    own_gy2: float
    is_last_col: bool
    is_last_row: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_component_label(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    s = re.sub(r"[\s\-_]+", " ", s).strip()
    if s in LABEL_ALIASES:
        return LABEL_ALIASES[s]
    s_under = s.replace(" ", "_")
    if s_under in LABEL_ALIASES:
        return LABEL_ALIASES[s_under]
    return None


def compute_board_roi(
    img_path: Path | str,
    *,
    roi_pad: int = 32,
    white_thresh: int = 248,
) -> Dict[str, Any]:
    """Compute foreground PCB ROI bbox [x1, y1, x2, y2] where any RGB < white_thresh."""
    p = Path(img_path)
    with Image.open(p) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        arr = np.asarray(rgb, dtype=np.uint8)
    mask = np.any(arr < white_thresh, axis=2)
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        x1, y1, x2, y2 = 0, 0, w, h
    else:
        x1 = max(0, int(xs.min()) - roi_pad)
        y1 = max(0, int(ys.min()) - roi_pad)
        x2 = min(w, int(xs.max()) + 1 + roi_pad)
        y2 = min(h, int(ys.max()) + 1 + roi_pad)
    return {
        "image_w": int(w),
        "image_h": int(h),
        "roi_box": [int(x1), int(y1), int(x2), int(y2)],
        "roi_w": int(x2 - x1),
        "roi_h": int(y2 - y1),
        "roi_pad": int(roi_pad),
        "white_thresh": int(white_thresh),
    }


def generate_padded_tiles_768(
    roi_box: Sequence[int],
    *,
    tile_size: int = TILE_SIZE_DEFAULT,
    overlap: float = OVERLAP_DEFAULT,
) -> Tuple[List[TileSpec], int]:
    """Partition ROI using fixed stride + (127,127,127) edge padding and midline ownership."""
    rx1, ry1, rx2, ry2 = [int(v) for v in roi_box]
    roi_w = rx2 - rx1
    roi_h = ry2 - ry1
    if roi_w <= 0 or roi_h <= 0:
        raise ValueError(f"Invalid ROI dimensions: {roi_box}")

    stride = int(round(tile_size * (1.0 - overlap)))
    if stride <= 0 or stride > tile_size:
        raise ValueError(f"Invalid stride={stride} for tile_size={tile_size}, overlap={overlap}")

    x_starts: List[int] = [0]
    while x_starts[-1] + tile_size < roi_w:
        x_starts.append(x_starts[-1] + stride)

    y_starts: List[int] = [0]
    while y_starts[-1] + tile_size < roi_h:
        y_starts.append(y_starts[-1] + stride)

    n_cols = len(x_starts)
    n_rows = len(y_starts)
    tiles: List[TileSpec] = []
    idx = 0
    for r, dy in enumerate(y_starts):
        gy1 = ry1 + dy
        valid_h = min(tile_size, roi_h - dy)
        gy2 = gy1 + valid_h
        if r == 0:
            own_gy1 = float(ry1)
        else:
            prev_end = ry1 + y_starts[r - 1] + tile_size
            own_gy1 = 0.5 * (prev_end + gy1)
        if r == n_rows - 1:
            own_gy2 = float(ry2)
        else:
            next_start = ry1 + y_starts[r + 1]
            cur_end = gy1 + tile_size
            own_gy2 = 0.5 * (cur_end + next_start)

        for c, dx in enumerate(x_starts):
            gx1 = rx1 + dx
            valid_w = min(tile_size, roi_w - dx)
            gx2 = gx1 + valid_w
            if c == 0:
                own_gx1 = float(rx1)
            else:
                prev_end = rx1 + x_starts[c - 1] + tile_size
                own_gx1 = 0.5 * (prev_end + gx1)
            if c == n_cols - 1:
                own_gx2 = float(rx2)
            else:
                next_start = rx1 + x_starts[c + 1]
                cur_end = gx1 + tile_size
                own_gx2 = 0.5 * (cur_end + next_start)

            tiles.append(
                TileSpec(
                    tile_index=idx,
                    row=r,
                    col=c,
                    roi_x1=gx1,
                    roi_y1=gy1,
                    roi_x2=gx2,
                    roi_y2=gy2,
                    valid_w=valid_w,
                    valid_h=valid_h,
                    tile_size=tile_size,
                    own_gx1=own_gx1,
                    own_gy1=own_gy1,
                    own_gx2=own_gx2,
                    own_gy2=own_gy2,
                    is_last_col=(c == n_cols - 1),
                    is_last_row=(r == n_rows - 1),
                )
            )
            idx += 1
    return tiles, stride


def render_tile_image(
    board_rgb: Image.Image,
    tile: TileSpec,
    *,
    pad_rgb: Tuple[int, int, int] = PAD_RGB,
) -> Image.Image:
    """Crop valid region from full board image and pad bottom/right with pad_rgb to tile_size^2."""
    crop = board_rgb.crop((tile.roi_x1, tile.roi_y1, tile.roi_x2, tile.roi_y2))
    if crop.size == (tile.tile_size, tile.tile_size):
        return crop
    canvas = Image.new("RGB", (tile.tile_size, tile.tile_size), pad_rgb)
    canvas.paste(crop, (0, 0))
    return canvas


def inverse_map_box_from_tile(
    norm_box: Sequence[float],
    tile: TileSpec,
    *,
    coord_scale: float = 1000.0,
) -> Optional[Dict[str, Any]]:
    """Map [0,1000] box in padded tile space to global coords; reject if center lies in pad."""
    if len(norm_box) != 4:
        return None
    nx1, ny1, nx2, ny2 = [float(v) for v in norm_box]
    if not all(math.isfinite(v) for v in (nx1, ny1, nx2, ny2)):
        return None
    if nx2 < nx1:
        nx1, nx2 = nx2, nx1
    if ny2 < ny1:
        ny1, ny2 = ny2, ny1
    if nx1 < 0.0 or ny1 < 0.0 or nx2 > coord_scale or ny2 > coord_scale:
        # Clamp mild numeric drift only if box overlaps [0, coord_scale]; reject completely outside
        if nx2 <= 0.0 or ny2 <= 0.0 or nx1 >= coord_scale or ny1 >= coord_scale:
            return None
        nx1 = max(0.0, nx1)
        ny1 = max(0.0, ny1)
        nx2 = min(coord_scale, nx2)
        ny2 = min(coord_scale, ny2)

    tx1 = (nx1 / coord_scale) * tile.tile_size
    ty1 = (ny1 / coord_scale) * tile.tile_size
    tx2 = (nx2 / coord_scale) * tile.tile_size
    ty2 = (ny2 / coord_scale) * tile.tile_size

    cx_tile = 0.5 * (tx1 + tx2)
    cy_tile = 0.5 * (ty1 + ty2)
    # Reject predictions whose center lies inside gray padding region
    if cx_tile >= tile.valid_w or cy_tile >= tile.valid_h or cx_tile < 0.0 or cy_tile < 0.0:
        return None

    # Clip corners to valid tile content before shifting to global image coordinates
    tx1_c = max(0.0, min(float(tile.valid_w), tx1))
    ty1_c = max(0.0, min(float(tile.valid_h), ty1))
    tx2_c = max(0.0, min(float(tile.valid_w), tx2))
    ty2_c = max(0.0, min(float(tile.valid_h), ty2))
    if tx2_c <= tx1_c or ty2_c <= ty1_c:
        return None

    gx1 = tile.roi_x1 + tx1_c
    gy1 = tile.roi_y1 + ty1_c
    gx2 = tile.roi_x1 + tx2_c
    gy2 = tile.roi_y1 + ty2_c
    cgx = tile.roi_x1 + cx_tile
    cgy = tile.roi_y1 + cy_tile
    return {
        "bbox": [round(gx1, 3), round(gy1, 3), round(gx2, 3), round(gy2, 3)],
        "center_global": [round(cgx, 3), round(cgy, 3)],
        "tile_box": [round(tx1_c, 3), round(ty1_c, 3), round(tx2_c, 3), round(ty2_c, 3)],
    }


def inverse_map_box_from_whole(
    norm_box: Sequence[float],
    roi_box: Sequence[int],
    *,
    coord_scale: float = 1000.0,
    expand_square: bool = False,
) -> Optional[List[float]]:
    """Map [0,1000] W-mode ROI box to global image coordinates."""
    if len(norm_box) != 4:
        return None
    nx1, ny1, nx2, ny2 = [float(v) for v in norm_box]
    if not all(math.isfinite(v) for v in (nx1, ny1, nx2, ny2)):
        return None
    if nx2 < nx1:
        nx1, nx2 = nx2, nx1
    if ny2 < ny1:
        ny1, ny2 = ny2, ny1

    rx1, ry1, rx2, ry2 = [float(v) for v in roi_box]
    roi_w = rx2 - rx1
    roi_h = ry2 - ry1
    if roi_w <= 0 or roi_h <= 0:
        return None

    if expand_square:
        sq = max(roi_w, roi_h)
        pad_x = 0.5 * (sq - roi_w)
        pad_y = 0.5 * (sq - roi_h)
        lx1 = (nx1 / coord_scale) * sq - pad_x
        ly1 = (ny1 / coord_scale) * sq - pad_y
        lx2 = (nx2 / coord_scale) * sq - pad_x
        ly2 = (ny2 / coord_scale) * sq - pad_y
    else:
        lx1 = (nx1 / coord_scale) * roi_w
        ly1 = (ny1 / coord_scale) * roi_h
        lx2 = (nx2 / coord_scale) * roi_w
        ly2 = (ny2 / coord_scale) * roi_h

    lx1 = max(0.0, min(roi_w, lx1))
    ly1 = max(0.0, min(roi_h, ly1))
    lx2 = max(0.0, min(roi_w, lx2))
    ly2 = max(0.0, min(roi_h, ly2))
    if lx2 <= lx1 or ly2 <= ly1:
        return None
    return [round(rx1 + lx1, 3), round(ry1 + ly1, 3), round(rx1 + lx2, 3), round(ry1 + ly2, 3)]


def box_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def tile_owns_center(tile: TileSpec, cx_global: float, cy_global: float) -> bool:
    """Left-closed, right-open midline ownership [own_gx1, own_gx2) x [own_gy1, own_gy2)."""
    in_x = (tile.own_gx1 <= cx_global < tile.own_gx2) or (
        tile.is_last_col and abs(cx_global - tile.own_gx2) <= 1e-6
    )
    in_y = (tile.own_gy1 <= cy_global < tile.own_gy2) or (
        tile.is_last_row and abs(cy_global - tile.own_gy2) <= 1e-6
    )
    return bool(in_x and in_y)


def same_class_nms(
    items: Sequence[Mapping[str, Any]],
    *,
    iou_thresh: float = 0.50,
) -> List[Dict[str, Any]]:
    """Deterministic greedy same-class NMS sorted by descending score (or area/order tie-break)."""
    by_label: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for idx, it in enumerate(items):
        lbl = str(it["label"])
        by_label.setdefault(lbl, []).append((idx, dict(it)))

    kept: List[Dict[str, Any]] = []
    for lbl in sorted(by_label.keys()):
        bucket = by_label[lbl]
        bucket.sort(
            key=lambda pair: (
                -float(pair[1].get("score", 1.0)),
                pair[0],
            )
        )
        selected: List[Dict[str, Any]] = []
        for _, cand in bucket:
            cbox = cand["bbox"]
            if any(box_iou_xyxy(cbox, k["bbox"]) >= iou_thresh for k in selected):
                continue
            selected.append(cand)
        kept.extend(selected)

    kept.sort(
        key=lambda d: (
            CANONICAL_SIX.index(d["label"]) if d["label"] in CANONICAL_SIX else 99,
            float(d["bbox"][1]),
            float(d["bbox"][0]),
        )
    )
    return kept


def reconstruct_board_from_tile_preds(
    tile_specs: Sequence[TileSpec],
    tile_parsed_items: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    iou_thresh: float = 0.50,
) -> Dict[str, Any]:
    """Reconstruct global detections in 3 logged stages: raw_global, midline_owned, post_nms."""
    spec_by_idx = {t.tile_index: t for t in tile_specs}
    raw_global: List[Dict[str, Any]] = []
    midline_owned: List[Dict[str, Any]] = []
    dropped_in_padding = 0

    for t_idx in sorted(spec_by_idx.keys()):
        tile = spec_by_idx[t_idx]
        for item_i, item in enumerate(tile_parsed_items.get(t_idx, ())):
            lbl = normalize_component_label(item.get("label"))
            if lbl is None:
                continue
            mapped = inverse_map_box_from_tile(item["norm_box"], tile)
            if mapped is None:
                dropped_in_padding += 1
                continue
            rec = {
                "label": lbl,
                "bbox": mapped["bbox"],
                "score": float(item.get("score", 1.0)),
                "tile_index": t_idx,
                "item_index": item_i,
            }
            raw_global.append(rec)
            cgx, cgy = mapped["center_global"]
            if tile_owns_center(tile, cgx, cgy):
                midline_owned.append(rec)

    post_nms = same_class_nms(midline_owned, iou_thresh=iou_thresh)
    return {
        "raw_global_boxes": raw_global,
        "midline_owned_boxes": midline_owned,
        "post_nms_boxes": post_nms,
        "counts": {
            "raw_global": len(raw_global),
            "midline_owned": len(midline_owned),
            "post_nms": len(post_nms),
            "dropped_in_padding": dropped_in_padding,
        },
    }


def _strip_code_fences(text: str) -> str:
    s = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return s


def _extract_json_objects_tolerant(text: str) -> Tuple[List[Dict[str, Any]], bool]:
    """Try strict json.loads first; if truncated, recover complete JSON objects."""
    cleaned = _strip_code_fences(text)
    if not cleaned:
        return [], False

    # Try direct array/object parse
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)], True
        if isinstance(parsed, dict):
            if isinstance(parsed.get("detections"), list):
                return [x for x in parsed["detections"] if isinstance(x, dict)], True
            if isinstance(parsed.get("objects"), list):
                return [x for x in parsed["objects"] if isinstance(x, dict)], True
            return [parsed], True
    except json.JSONDecodeError:
        pass

    # Look for first '[' and parse complete {...} objects inside
    objs: List[Dict[str, Any]] = []
    decoder = json.JSONDecoder()
    pos = cleaned.find("[")
    idx = pos + 1 if pos != -1 else 0
    n = len(cleaned)
    while idx < n:
        ch = cleaned[idx]
        if ch in " \t\r\n,":
            idx += 1
            continue
        if ch == "]":
            break
        if ch == "{":
            try:
                obj, end_idx = decoder.raw_decode(cleaned, idx)
                if isinstance(obj, dict):
                    objs.append(obj)
                idx = end_idx
                continue
            except json.JSONDecodeError:
                break
        idx += 1
    return objs, False


def _extract_norm_box_from_dict(d: Mapping[str, Any]) -> Optional[List[float]]:
    for key in ("bbox_2d", "box_2d", "bbox", "box", "coordinates"):
        val = d.get(key)
        if isinstance(val, (list, tuple)) and len(val) == 4:
            try:
                nums = [float(v) for v in val]
                if all(math.isfinite(x) for x in nums):
                    return nums
            except (TypeError, ValueError):
                continue
    return None


def _is_explicit_empty_text(text: str) -> bool:
    s = _strip_code_fences(text).strip()
    if s in ("[]", "{}", "none", "None", "NONE", "no components detected", "no detections"):
        return True
    if re.fullmatch(r"\[\s*\]", s):
        return True
    low = s.lower()
    if low in ("no components", "no electronic components detected.", "no electronic components detected"):
        return True
    return False


def _extract_items_from_json_text(raw_text: str, *, stopped_cleanly: bool = True) -> Dict[str, Any]:
    raw = str(raw_text or "")
    for tok in ("<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>"):
        raw = raw.replace(tok, "")
    raw = raw.strip()

    if not raw:
        return {
            "items": [],
            "parse_status": "parse_fail",
            "explicit_empty": False,
            "dropped_invalid": 0,
            "strict_json": False,
        }

    if _is_explicit_empty_text(raw):
        return {
            "items": [],
            "parse_status": "explicit_empty" if stopped_cleanly else "truncated_empty",
            "explicit_empty": True,
            "dropped_invalid": 0,
            "strict_json": True,
        }

    objs, strict_ok = _extract_json_objects_tolerant(raw)
    items: List[Dict[str, Any]] = []
    dropped = 0
    for o in objs:
        lbl = normalize_component_label(o.get("label") or o.get("category") or o.get("class"))
        box = _extract_norm_box_from_dict(o)
        if lbl is None or box is None:
            dropped += 1
            continue
        items.append({"label": lbl, "norm_box": box, "score": float(o.get("score", 1.0))})

    if items:
        status = "ok" if strict_ok else "partial_recovered"
    elif strict_ok and stopped_cleanly and len(objs) == 0:
        status = "explicit_empty"
    else:
        status = "parse_fail"

    return {
        "items": items,
        "parse_status": status,
        "explicit_empty": status == "explicit_empty",
        "dropped_invalid": dropped,
        "strict_json": strict_ok,
    }


def parse_qwen3_json_output(raw_text: str, *, stopped_cleanly: bool = True) -> Dict[str, Any]:
    out = _extract_items_from_json_text(raw_text, stopped_cleanly=stopped_cleanly)
    out["format_used"] = "qwen3_json"
    return out


_QWEN2_BOX_PATTERN = re.compile(
    r"(?:<\|object_ref_start\|>\s*([^<]+?)\s*<\|object_ref_end\|>\s*)?"
    r"<\|box_start\|>\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\s*,\s*"
    r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\s*<\|box_end\|>",
    flags=re.IGNORECASE,
)


def parse_qwen2_native_output(raw_text: str, *, stopped_cleanly: bool = True) -> Dict[str, Any]:
    """Parse Qwen2 native <|object_ref_start|>...<|box_start|>...<|box_end|> or fallback JSON."""
    raw = str(raw_text or "")
    for tok in ("<|im_end|>", "<|endoftext|>"):
        raw = raw.replace(tok, "")
    raw = raw.strip()

    if not raw:
        return {
            "items": [],
            "parse_status": "parse_fail",
            "explicit_empty": False,
            "dropped_invalid": 0,
            "format_used": "qwen2_empty",
        }

    matches = list(_QWEN2_BOX_PATTERN.finditer(raw))
    if matches:
        items: List[Dict[str, Any]] = []
        dropped = 0
        for m in matches:
            lbl = normalize_component_label(m.group(1))
            box = [float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))]
            if lbl is None:
                dropped += 1
                continue
            items.append({"label": lbl, "norm_box": box, "score": 1.0})
        return {
            "items": items,
            "parse_status": "ok" if items else "parse_fail",
            "explicit_empty": False,
            "dropped_invalid": dropped,
            "format_used": "qwen2_native_tags",
        }

    # Try Qwen2 JSON fallback
    out = _extract_items_from_json_text(raw, stopped_cleanly=stopped_cleanly)
    out["format_used"] = "qwen2_json_fallback"
    return out


_DEEPSEEK_TAG_PATTERN = re.compile(
    r"<\|ref\|>\s*([^<]+?)\s*<\|/ref\|>\s*<\|det\|>\s*\[\s*\[\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)"
    r"\s*\]\s*\]\s*<\|/det\|>",
    flags=re.IGNORECASE,
)


def parse_deepseek_json_output(raw_text: str, *, stopped_cleanly: bool = True) -> Dict[str, Any]:
    """Parse DeepSeek JSON array output (with <|ref|>/<|det|> tag fallback)."""
    raw = str(raw_text or "")
    for tok in ("<｜end▁of▁sentence｜>", "<|im_end|>", "<|endoftext|>"):
        raw = raw.replace(tok, "")
    raw = raw.strip()

    # Check JSON first (requested format in Table A unified prompt)
    out = _extract_items_from_json_text(raw, stopped_cleanly=stopped_cleanly)
    if out["items"] or out["explicit_empty"]:
        out["format_used"] = "deepseek_json"
        return out

    # Check DeepSeek grounding tags fallback
    tag_matches = list(_DEEPSEEK_TAG_PATTERN.finditer(raw))
    if tag_matches:
        items: List[Dict[str, Any]] = []
        dropped = 0
        for m in tag_matches:
            lbl = normalize_component_label(m.group(1))
            box = [float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))]
            if lbl is None:
                dropped += 1
                continue
            items.append({"label": lbl, "norm_box": box, "score": 1.0})
        return {
            "items": items,
            "parse_status": "ok" if items else "parse_fail",
            "explicit_empty": False,
            "dropped_invalid": dropped,
            "format_used": "deepseek_ref_det_fallback",
        }

    out["format_used"] = "deepseek_parse_fail"
    return out
