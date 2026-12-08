"""Phase 1 Round 61 Step 1: Mine real 384x384 Refiner v3 (R58 armA) positives & hard negatives on R22 training tiles (Zero Eval GT Read)."""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

QWEN3_OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R14_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round14-20261129\scripts"
R20_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round20-20261129\scripts"
R37_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round37-20261129\scripts"
R50_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round50-20261129\scripts"
R58_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round58-20261129\scripts"
for _p in (QWEN3_OVERLAY, R14_SCRIPTS, R20_SCRIPTS, R37_SCRIPTS, R50_SCRIPTS, R58_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from PIL import Image  # noqa: E402
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig  # noqa: E402
from build_phase1_round50_protocol import _rot_box_ccw90_1000  # noqa: E402
from build_phase1_round58_protocol import render_refiner_crop_384  # noqa: E402
from run_stage1_qwen3_r14 import QWEN3_DIR, check_dual_vram_gate, sha256_file  # noqa: E402
from run_stage1_qwen3_r20 import load_verified_peft  # noqa: E402
from run_stage1_qwen3_r37 import _iou  # noqa: E402

R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
EXPECTED_R22_SHA = "aaef6578e016de8e8fa6483fa279f8ea1c3cf4c259c707df059ebedc4959bd3b"
R13_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129")
R18_CACHE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129")
R55_MINED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round55-20261129\r55_mined_crops_meta.json")
R60_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round60-20261129\phase1_round60_frozen_protocol.json")
CACHE_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round61-20261129")

CLS_TO_LETTER = {
    "capacitor": "A", "resistor": "B", "inductor": "C",
    "transistor": "D", "diode": "E", "ic": "F", "none": "N",
}
VALID_CLASSES = {"capacitor", "resistor", "inductor", "transistor", "diode", "ic"}
REFINER_PROMPT = (
    "Inspect the red bounding box in this zoomed PCB crop. If a real SMD component "
    "(capacitor, resistor, inductor, transistor, diode, or ic) is centered or partially inside the red box, "
    "output its exact tight bounding box in [0,1000] crop coordinates and true class as JSON: "
    '{"label": "<class>", "bbox_2d": [x1, y1, x2, y2]}. '
    'If the red box contains only background, via, trace, silkscreen, or no valid component, output: {"label": "none"}.'
)


def _parse_refiner_json(raw: str) -> Tuple[str, Optional[List[int]]]:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        obj = json.loads(txt)
        lbl = str(obj.get("label", "")).strip().lower()
        if lbl == "none":
            return "none", None
        bb = obj.get("bbox_2d")
        if lbl in VALID_CLASSES and isinstance(bb, list) and len(bb) == 4:
            vals = [int(round(float(v))) for v in bb]
            if vals[2] > vals[0] and vals[3] > vals[1]:
                return lbl, vals
    except Exception:
        pass
    m_lbl = re.search(r'"label"\s*:\s*"([a-z]+)"', txt)
    if m_lbl:
        lbl = m_lbl.group(1)
        if lbl == "none":
            return "none", None
        m_bb = re.search(r'"bbox_2d"\s*:\s*\[(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\]', txt)
        if lbl in VALID_CLASSES and m_bb:
            vals = [int(m_bb.group(i)) for i in range(1, 5)]
            if vals[2] > vals[0] and vals[3] > vals[1]:
                return lbl, vals
    return "malformed", None


def main() -> None:
    check_dual_vram_gate()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    assert sha256_file(R22_SCHED) == EXPECTED_R22_SHA
    steps = json.loads(R22_SCHED.read_text(encoding="utf-8"))["steps"]

    six_tiles: Dict[str, Dict[str, Any]] = {}
    train_boards = set()
    for st in steps:
        for ms in st["micro_steps"]:
            train_boards.add(ms["physical_board"])
            p = ms["tile_png_path"]
            if ms["category"] == "six" and p not in six_tiles:
                boxes = []
                for m in re.finditer(r'"bbox_2d":\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\],\s*"label":\s*"([a-z]+)"', ms["target_text"]):
                    x1, y1, x2, y2 = [int(v) * 768.0 / 1000.0 for v in m.groups()[:4]]
                    boxes.append({"label": m.group(5), "bbox_xyxy": [x1, y1, x2, y2]})
                six_tiles[p] = {"tile_path": p, "boxes": boxes}

    eval_boards = set()
    for p, key in (
        (R13_CACHE / "qwen3_r13_fics_dev6_inputs_only.json", "cases_768"),
        (R13_CACHE / "qwen3_r13_nat6_inputs_only.json", "cases_768"),
        (R18_CACHE / "qwen3_r18_fpic_extra6_inputs_only.json", "cases_768"),
        (R18_CACHE / "qwen3_r18_phone2_inputs_only.json", "cases"),
    ):
        for c in json.loads(p.read_text(encoding="utf-8"))[key]:
            eval_boards.add(c["family"])
    assert len(train_boards & eval_boards) == 0

    m55 = json.loads(R55_MINED.read_text(encoding="utf-8"))
    seed_boxes = m55["mined_pos"] + m55["mined_hard_nm"] + m55["mined_hard_bg"]
    tasks = [(x["tile_path"], x["bbox_xyxy"], rk) for x in seed_boxes for rk in (0, 2)]

    p60 = json.loads(R60_PROTO.read_text(encoding="utf-8"))
    ckpt = p60["refiners_r58"]["armA_r58_ref384_vis_s60"]
    cp = p60["crop_params"]

    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    processor.tokenizer.padding_side = "left"
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()
    model = load_verified_peft(base_model, ckpt["dir"], ckpt["weights_file"], ckpt["weights_sha256"])
    assert isinstance(model, PeftModel)
    model.eval()
    torch.cuda.empty_cache()

    base_gen = model.generation_config
    gen_cfg = GenerationConfig(
        max_new_tokens=40, do_sample=False, repetition_penalty=1.0,
        eos_token_id=base_gen.eos_token_id, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    def _gen_batch(crops: List[Image.Image]) -> List[str]:
        msgs_list = [[{"role": "user", "content": [{"type": "image", "image": c}, {"type": "text", "text": REFINER_PROMPT}]}] for c in crops]
        txts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
        inputs = processor(text=txts, images=crops, padding=True, return_tensors="pt").to("cuda:0")
        assert int(inputs["pixel_values"].shape[0] // 4) == 144 * len(crops)
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
        res = [processor.decode(out_ids[j, in_len:].tolist(), skip_special_tokens=True) for j in range(len(crops))]
        del inputs, out_ids
        return res

    img_cache: Dict[str, Image.Image] = {}
    bs = 1
    pcrops = []
    for tp, bb, rk in tasks[:4]:
        if tp not in img_cache:
            with Image.open(tp) as im:
                img_cache[tp] = im.convert("RGB")
        c, _, _ = render_refiner_crop_384(img_cache[tp], bb, None, out_size=384, context_scale=2.5, min_crop_side=96.0, rot_k=rk, apply_photo_aug=False)
        pcrops.append(c)
    b1 = [_gen_batch([c])[0] for c in pcrops]
    if _gen_batch(pcrops) == b1:
        bs = 4
    elif _gen_batch(pcrops[:2]) + _gen_batch(pcrops[2:4]) == b1:
        bs = 2
    print(f"[R61_MINE] tasks={len(tasks)} selected bs={bs}", flush=True)

    t0 = time.perf_counter()
    pos_out: List[Dict[str, Any]] = []
    nm_out: List[Dict[str, Any]] = []
    bg_out: List[Dict[str, Any]] = []

    for start in range(0, len(tasks), bs):
        chunk = tasks[start : start + bs]
        crops, metas = [], []
        for tp, bb, rk in chunk:
            if tp not in img_cache:
                with Image.open(tp) as im:
                    img_cache[tp] = im.convert("RGB")
            c, meta, _ = render_refiner_crop_384(img_cache[tp], bb, None, out_size=int(cp["out_size"]), context_scale=float(cp["context_scale"]), min_crop_side=float(cp["min_crop_side"]), rot_k=rk, apply_photo_aug=False)
            crops.append(c)
            metas.append(meta)
        raws = _gen_batch(crops)
        for (tp, _, rk), meta, raw in zip(chunk, metas, raws):
            lbl, box_1000 = _parse_refiner_json(raw)
            if lbl not in VALID_CLASSES or box_1000 is None:
                continue
            unrot = _rot_box_ccw90_1000(box_1000, (4 - rk) % 4)
            rx1 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + unrot[0] * meta["cw"] / 1000.0))
            ry1 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + unrot[1] * meta["ch"] / 1000.0))
            rx2 = max(0.0, min(float(meta["w_img"]), meta["ix1"] + unrot[2] * meta["cw"] / 1000.0))
            ry2 = max(0.0, min(float(meta["h_img"]), meta["iy1"] + unrot[3] * meta["ch"] / 1000.0))
            if rx2 - rx1 < 3.0 or ry2 - ry1 < 3.0:
                continue
            rbox = [round(rx1, 2), round(ry1, 2), round(rx2, 2), round(ry2, 2)]
            gt_boxes = six_tiles[tp]["boxes"]
            best_i, best_g = 0.0, None
            for g in gt_boxes:
                iv = _iou(rbox, g["bbox_xyxy"])
                if iv > best_i:
                    best_i, best_g = iv, g
            if best_i >= 0.68 and best_g is not None:
                gl = best_g["label"]
                pos_out.append({"tile_path": tp, "bbox_xyxy": rbox, "label": gl, "letter": CLS_TO_LETTER[gl], "kind": "r61_ref384_pos"})
            elif 0.22 <= best_i < 0.48:
                nm_out.append({"tile_path": tp, "bbox_xyxy": rbox, "label": "none", "letter": "N", "kind": "r61_ref384_nm"})
            elif best_i < 0.22:
                bg_out.append({"tile_path": tp, "bbox_xyxy": rbox, "label": "none", "letter": "N", "kind": "r61_ref384_bg"})

    wall_s = round(time.perf_counter() - t0, 2)
    out = {
        "wall_seconds": wall_s,
        "counts": {"pos": len(pos_out), "nm": len(nm_out), "bg": len(bg_out)},
        "mined_pos": pos_out,
        "mined_nm": nm_out,
        "mined_bg": bg_out,
    }
    (CACHE_DIR / "r61_mined_ref384_meta.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"R61_MINE_OK pos={len(pos_out)} nm={len(nm_out)} bg={len(bg_out)} wall_s={wall_s}", flush=True)


if __name__ == "__main__":
    main()
