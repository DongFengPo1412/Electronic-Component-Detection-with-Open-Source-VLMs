"""Round 70 shared DSLR geometry/NMS (re-exported from R69) plus upgraded parsers & L1/L2 probes."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

R69_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round69-20261213\scripts")
if str(R69_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(R69_SCRIPTS))

import dslr_tiling_r69 as _r69  # noqa: E402
from dslr_tiling_r69 import (  # noqa: F401,E402
    CANONICAL_SIX,
    LABEL_ALIASES,
    OVERLAP_DEFAULT,
    PAD_RGB,
    STRIDE_DEFAULT,
    TILE_SIZE_DEFAULT,
    TileSpec,
    box_iou_xyxy,
    compute_board_roi,
    generate_padded_tiles_768,
    inverse_map_box_from_tile,
    inverse_map_box_from_whole,
    normalize_component_label,
    reconstruct_board_from_tile_preds,
    render_tile_image,
    same_class_nms,
    tile_owns_center,
)


def strip_code_fences_any(text: str) -> str:
    """Strip any markdown code fence header such as ```json, ```python, or bare ```."""
    s = str(text or "").strip()
    m = re.search(r"```[a-zA-Z0-9_-]*\s*([\s\S]*?)```", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return s


# Patch R69's _strip_code_fences dynamically in-process so all R69 JSON/Qwen2/DeepSeek parsers inherit the fix cleanly
_r69._strip_code_fences = strip_code_fences_any

parse_qwen3_json_output = _r69.parse_qwen3_json_output
parse_qwen2_native_output = _r69.parse_qwen2_native_output
parse_deepseek_json_output = _r69.parse_deepseek_json_output


def parse_yes_no_r70(raw_text: str) -> Dict[str, Any]:
    """Parse strict Yes/No response for Charter §5.3 L1 presence probe."""
    raw = str(raw_text or "")
    for tok in ("<｜end▁of▁sentence｜>", "<|im_end|>", "<|endoftext|>"):
        raw = raw.replace(tok, "")
    cleaned = strip_code_fences_any(raw).strip()
    low = cleaned.lower()
    if low in ("yes", "yes.", "y"):
        return {"answer": "yes", "strict": True, "parse_status": "ok"}
    if low in ("no", "no.", "n"):
        return {"answer": "no", "strict": True, "parse_status": "ok"}
    m = re.match(r"^(yes|no)\b", low)
    if m:
        return {"answer": m.group(1), "strict": False, "parse_status": "leading_word"}
    # Also handle "Yes, ..." or "... does not contain ..."
    has_yes = bool(re.search(r"\byes\b", low))
    has_no = bool(re.search(r"\bno\b", low))
    if has_yes and not has_no:
        return {"answer": "yes", "strict": False, "parse_status": "contains_word"}
    if has_no and not has_yes:
        return {"answer": "no", "strict": False, "parse_status": "contains_word"}
    return {"answer": "invalid", "strict": False, "parse_status": "parse_fail"}


QUADRANTS = ("top-left", "top-right", "bottom-left", "bottom-right")


def parse_quadrant_r70(raw_text: str) -> Dict[str, Any]:
    """Parse L2 quadrant response: top-left, top-right, bottom-left, bottom-right, or none."""
    raw = str(raw_text or "")
    for tok in ("<｜end▁of▁sentence｜>", "<|im_end|>", "<|endoftext|>"):
        raw = raw.replace(tok, "")
    cleaned = strip_code_fences_any(raw).strip().lower()
    norm = re.sub(r"[\s_]+", "-", cleaned).strip(" .,:;")
    if norm in QUADRANTS or norm == "none":
        return {"answer": norm, "strict": True, "parse_status": "ok"}

    # Canonical aliases: upper-left, lower-right, etc.
    alias_text = re.sub(r"\bupper\b", "top", cleaned)
    alias_text = re.sub(r"\blower\b", "bottom", alias_text)
    found: List[str] = []
    for q in QUADRANTS:
        pat = q.replace("-", r"[\s_-]+")
        if re.search(rf"\b{pat}\b", alias_text):
            found.append(q)
    if len(found) == 1:
        return {"answer": found[0], "strict": False, "parse_status": "extracted_quadrant"}
    if re.search(r"\bnone\b|\bno\s+\w+\s+(?:present|found|visible|detected)\b", alias_text) and not found:
        return {"answer": "none", "strict": False, "parse_status": "extracted_none"}
    return {"answer": "invalid", "strict": False, "parse_status": "parse_fail"}
