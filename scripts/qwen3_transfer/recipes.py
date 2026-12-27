# Exact recipes extracted from earlier project revisions, no training or dataset access.
from __future__ import annotations
import math, re
from typing import Any, Dict, List, Sequence
from PIL import Image, ImageEnhance, ImageDraw
from dslr_tiling_r69 import PAD_RGB, CANONICAL_SIX
VALID_7 = CANONICAL_SIX + ('background',)
labels = list(VALID_7)
COMPACT_T768_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    "Output a single-line compact JSON array with NO markdown fences and NO whitespace indentation: "
    '[{"bbox_2d":[x1,y1,x2,y2],"label":"class_name"}] with integer coordinates in [0,1000], or [] if none.'
)

def _trim_at_first_eos(toks: List[int], eos_set: set, max_new: int) -> tuple[List[int], bool, bool]:
    for idx, tid in enumerate(toks):
        if tid in eos_set:
            return toks[: idx + 1], True, False
    return toks, False, len(toks) >= max_new
CROP7_V4_PROMPT = (
    "Classify the electronic component inside the red box in this zoomed PCB crop. "
    "Use package and pin cues: capacitor (tan/brown ceramic block or cylindrical electrolytic), "
    "resistor (flat rectangular body often dark with printed digits), "
    "inductor (wire coil, ferrite bead, or chunky shielded core), "
    "diode (2-terminal body with cathode stripe/band), "
    "transistor (3-terminal SOT-23/DPAK/TO package), "
    "ic (multi-pin >=4 leads DIP/SOIC/QFP/BGA chip), or "
    "background (empty PCB/via/pad/misaligned). "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)

def render_redbox_crop_v5(
    board_rgb: Image.Image,
    bbox_xyxy: List[float],
    *,
    out_size: int = 504,
    context_scale: float = 2.0,
    min_side: float = 112.0,
    aug: str = "orig",
    box_expand: float = 0.05,
    box_width: int = 2,
    bright_factor: float = 1.0,
    contrast_factor: float = 1.0,
) -> Image.Image:
    img_w, img_h = board_rgb.size
    bx1, by1, bx2, by2 = [float(v) for v in bbox_xyxy]
    bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
    cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    side = max(float(min_side), context_scale * max(bw, bh))
    sx1, sy1 = cx - 0.5 * side, cy - 0.5 * side
    sx2, sy2 = sx1 + side, sy1 + side

    side_i = max(2, int(round(side)))
    canvas = Image.new("RGB", (side_i, side_i), PAD_RGB)
    cx1, cy1 = max(0, int(math.floor(sx1))), max(0, int(math.floor(sy1)))
    cx2, cy2 = min(img_w, int(math.ceil(sx2))), min(img_h, int(math.ceil(sy2)))
    if cx2 > cx1 and cy2 > cy1:
        sub = board_rgb.crop((cx1, cy1, cx2, cy2))
        canvas.paste(sub, (int(round(cx1 - sx1)), int(round(cy1 - sy1))))

    out = canvas.resize((out_size, out_size), Image.Resampling.BICUBIC)
    rx1 = ((bx1 - sx1) / side) * out_size
    ry1 = ((by1 - sy1) / side) * out_size
    rx2 = ((bx2 - sx1) / side) * out_size
    ry2 = ((by2 - sy1) / side) * out_size

    if aug == "hflip":
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rx1, rx2 = out_size - rx2, out_size - rx1
    elif aug == "vflip":
        out = out.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        ry1, ry2 = out_size - ry2, out_size - ry1
    elif aug == "rot90":
        out = out.transpose(Image.Transpose.ROTATE_90)
        rx1, ry1, rx2, ry2 = ry1, out_size - rx2, ry2, out_size - rx1
    elif aug == "rot180":
        out = out.transpose(Image.Transpose.ROTATE_180)
        rx1, rx2 = out_size - rx2, out_size - rx1
        ry1, ry2 = out_size - ry2, out_size - ry1
    elif aug == "rot270":
        out = out.transpose(Image.Transpose.ROTATE_270)
        rx1, ry1, rx2, ry2 = out_size - ry2, rx1, out_size - ry1, rx2
    elif aug != "orig":
        raise ValueError(f"Unsupported aug={aug}")

    if box_expand > 0.0:
        pad = box_expand * max(rx2 - rx1, ry2 - ry1)
        rx1 -= pad
        ry1 -= pad
        rx2 += pad
        ry2 += pad

    if abs(bright_factor - 1.0) > 1e-3:
        out = ImageEnhance.Brightness(out).enhance(bright_factor)
    if abs(contrast_factor - 1.0) > 1e-3:
        out = ImageEnhance.Contrast(out).enhance(contrast_factor)

    rx1 = max(0.0, min(out_size - 3.0, rx1))
    ry1 = max(0.0, min(out_size - 3.0, ry1))
    rx2 = max(rx1 + 3.0, min(out_size - 1.0, rx2))
    ry2 = max(ry1 + 3.0, min(out_size - 1.0, ry2))
    ImageDraw.Draw(out).rectangle([rx1, ry1, rx2, ry2], outline=(255, 30, 30), width=box_width)
    return out
def parse_crop7_label(raw_clean: str) -> Dict[str, Any]:
    s = str(raw_clean or "").strip().lower().strip(" .,:;'\"`")
    if s in VALID_7:
        return {"pred_label": s, "parse_status": "ok"}
    for lbl in VALID_7:
        if re.search(rf"\b{lbl}\b", s):
            return {"pred_label": lbl, "parse_status": "extracted"}
    return {"pred_label": "parse_fail", "parse_status": "parse_fail"}

def extract_7class_confidence(step0_logits, first_tok_ids: Dict[str, int], pred_label: str) -> Dict[str, Any]:
    import torch

    logits = step0_logits.float()
    probs_full = torch.softmax(logits, dim=-1)
    idx_list = [first_tok_ids[k] for k in VALID_7]
    sub_logits = torch.stack([logits[idx] for idx in idx_list])
    sub_probs = torch.softmax(sub_logits, dim=-1).tolist()
    p7 = {lbl: float(p) for lbl, p in zip(VALID_7, sub_probs)}
    sorted_p = sorted(p7.values(), reverse=True)
    return {
        "p_pred_7": round(p7.get(pred_label, 0.0), 6),
        "p_fg_7": round(1.0 - p7["background"], 6),
        "p_bg_7": round(p7["background"], 6),
        "p_pred_full": round(float(probs_full[first_tok_ids[pred_label]]) if pred_label in first_tok_ids else 0.0, 6),
        "margin_top2": round(float(sorted_p[0] - sorted_p[1]), 6),
        "probs_7": {k: round(v, 6) for k, v in p7.items()},
    }
CROP7_V8_WIDE_PROMPT = (
    "Classify the electronic component inside the red box in this wide-context PCB crop. "
    "Inspect BOTH the component body/leads AND nearby PCB silkscreen reference designators "
    "(C=capacitor, R=resistor, L/FB=inductor, D/CR=diode, Q=transistor, U/IC=ic): "
    "capacitor (tan/brown ceramic block, cylindrical electrolytic, or C-labeled part), "
    "resistor (flat rectangular chip with digits/bands, or R-labeled part), "
    "inductor (wire coil, ferrite bead, chunky square shielded power inductor with digits like 4R7/100/220, or L/FB-labeled part), "
    "diode (2-terminal cylindrical/SMA/SMB/SOD package with cathode stripe, 3-pin dual diode, or D/CR-labeled part), "
    "transistor (3-terminal SOT-23/SOT-223/DPAK/TO-252/TO-220 or Q-labeled power MOSFET/SO-8 transistor), "
    "ic (multi-pin >=4 leads DIP/SOIC/QFP/BGA chip with U/IC label, excluding Q-labeled MOSFETs and D-labeled diodes), "
    "or background (empty PCB, trace, via, pad, or severely misaligned box). "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)
E_PROMPT = (
    "Classify the electronic component inside the red box in this wide-context PCB crop. "
    "Inspect BOTH the component body/leads AND nearby PCB silkscreen reference designators "
    "(C=capacitor, R=resistor, L/FB=inductor, D/CR=diode, Q=transistor, U/IC=ic): "
    "capacitor (tan/brown ceramic block, cylindrical electrolytic, or C-labeled part), "
    "resistor (flat rectangular chip with digits/bands, or R-labeled part), "
    "inductor (wire coil, ferrite bead, chunky square shielded power inductor with digits like 4R7/100/220, or L/FB-labeled part), "
    "diode (2-terminal cylindrical/SMA/SMB/SOD package with cathode stripe, 3-pin dual diode, or D/CR-labeled part), "
    "transistor (3-terminal SOT-23/SOT-223/DPAK/TO-252/TO-220 or Q-labeled power MOSFET/SO-8 transistor), "
    "ic (multi-pin >=4 leads DIP/SOIC/QFP/BGA chip with U/IC label, excluding Q-labeled MOSFETs and D-labeled diodes), "
    "or background (empty PCB, trace, via, pad, or severely misaligned box). "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)

def render_wide_redbox_crop(whole_rgb: Image.Image, roi_box: Sequence[int], bbox_global: Sequence[float], ctx: float = 2.6, out_side: int = 504) -> Image.Image:
    rx1, ry1, _, _ = [float(v) for v in roi_box]
    bx1, by1, bx2, by2 = [float(v) - rx1 if i % 2 == 0 else float(v) - ry1 for i, v in enumerate(bbox_global)]
    cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    bw, bh = max(8.0, bx2 - bx1), max(8.0, by2 - by1)
    side = max(96.0, max(bw, bh) * ctx)
    half = 0.5 * side
    w, h = whole_rgb.size
    x1, y1 = int(round(cx - half)), int(round(cy - half))
    x2, y2 = int(round(cx + half)), int(round(cy + half))

    canvas = Image.new("RGB", (max(1, x2 - x1), max(1, y2 - y1)), (127, 127, 127))
    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(w, x2), min(h, y2)
    if sx2 > sx1 and sy2 > sy1:
        canvas.paste(whole_rgb.crop((sx1, sy1, sx2, sy2)), (sx1 - x1, sy1 - y1))

    draw = ImageDraw.Draw(canvas)
    rx_box = [bx1 - x1, by1 - y1, bx2 - x1, by2 - y1]
    line_w = max(2, int(round(canvas.size[0] / out_side * 2.0)))
    draw.rectangle(rx_box, outline=(255, 0, 0), width=line_w)
    if canvas.size != (out_side, out_side):
        canvas = canvas.resize((out_side, out_side), Image.Resampling.BICUBIC)
    return canvas

def parse_crop7(raw_text: str) -> str:
    s = str(raw_text or "").replace("<|im_end|>", "").replace("<|endoftext|>", "").strip().lower().strip(" .,:;'\"`")
    if s in VALID_7:
        return s
    for lbl in VALID_7:
        if re.search(rf"\b{lbl}\b", s):
            return lbl
    return "parse_fail"
def intersection(x,y):
    return max(0,min(x[2],y[2])-max(x[0],y[0]))*max(0,min(x[3],y[3])-max(x[1],y[1]))

def iou(x,y):
    v=intersection(x,y)
    return v/((x[2]-x[0])*(x[3]-x[1])+(y[2]-y[0])*(y[3]-y[1])-v) if v else 0.

def output_sort(b):
    return labels.index(b['label']),b['bbox'][1],b['bbox'][0]

def nms(items):
    keep=[]
    for p in sorted(items,key=lambda p:(p['label'],-p['score'],p['index'])):
        if not any(p['label']==q['label'] and iou(p['bbox'],q['bbox'])>=.5 for q in keep):
            keep.append(p)
    return sorted(keep,key=output_sort)
