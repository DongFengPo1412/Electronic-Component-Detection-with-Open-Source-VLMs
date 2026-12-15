"""Qwen3-VL-2B-Instruct Round 79 Robustness Inference (90 degraded/clean images):
Uses frozen R75 qwen3_s1_600 (infer_s1) + frozen R76 qwen3_crop7_v3 (infer_s2).
Stage-2 crops are rendered strictly from the DEGRADED image (zero clean leakage).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R76_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\scripts")
for p in (OVERLAY, R68_SCRIPTS, R70_SCRIPTS, R76_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX  # noqa: E402
from dslr_lib_r70 import normalize_component_label, parse_qwen3_json_output, same_class_nms  # noqa: E402
from prepare_r76_corpora import render_redbox_crop_aug  # noqa: E402

QWEN3_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\models\Qwen--Qwen3-VL-2B-Instruct\89644892e4d85e24eaac8bacfd4f463576704203"
R75_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\qwen3_s1_600")
R75_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\raw\r75_qwen3_s1_600_train_meta.json")
R76_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen3_crop7_v3")
R76_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\raw\r76_qwen3_crop7_v3_train_meta.json")

R79_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213")
INPUTS_DIR = R79_CACHE / "inputs"
RAW_DIR = R79_CACHE / "raw"
CROPS_DIR = R79_CACHE / "stage2_crops" / "q3"

COMPACT_T768_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    "Output a single-line compact JSON array with NO markdown fences and NO whitespace indentation: "
    '[{"bbox_2d":[x1,y1,x2,y2],"label":"class_name"}] with integer coordinates in [0,1000], or [] if none.'
)
VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")
CROP7_PROMPT = (
    "Identify the electronic component inside the red box in this zoomed PCB crop. "
    "Answer with exactly one label from: capacitor, resistor, inductor, diode, transistor, ic, background."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def norm_boxes_to_tile_px(items: List[Dict[str, Any]], valid_w: int, valid_h: int) -> List[Dict[str, Any]]:
    raw_boxes: List[Dict[str, Any]] = []
    for it in items:
        lbl = normalize_component_label(it.get("label"))
        if lbl not in CANONICAL_SIX:
            continue
        nb = it.get("norm_box")
        if not nb or len(nb) != 4:
            continue
        nx1, ny1, nx2, ny2 = [float(v) for v in nb]
        if nx2 < nx1:
            nx1, nx2 = nx2, nx1
        if ny2 < ny1:
            ny1, ny2 = ny2, ny1
        tx1 = (max(0.0, min(1000.0, nx1)) / 1000.0) * 768.0
        ty1 = (max(0.0, min(1000.0, ny1)) / 1000.0) * 768.0
        tx2 = (max(0.0, min(1000.0, nx2)) / 1000.0) * 768.0
        ty2 = (max(0.0, min(1000.0, ny2)) / 1000.0) * 768.0
        cx, cy = 0.5 * (tx1 + tx2), 0.5 * (ty1 + ty2)
        if cx < 0.0 or cy < 0.0 or cx >= valid_w or cy >= valid_h:
            continue
        tx1c = max(0.0, min(float(valid_w), tx1))
        ty1c = max(0.0, min(float(valid_h), ty1))
        tx2c = max(0.0, min(float(valid_w), tx2))
        ty2c = max(0.0, min(float(valid_h), ty2))
        if tx2c <= tx1c + 1.0 or ty2c <= ty1c + 1.0:
            continue
        raw_boxes.append({"label": lbl, "bbox": [round(tx1c, 3), round(ty1c, 3), round(tx2c, 3), round(ty2c, 3)], "score": float(it.get("score", 1.0))})
    return same_class_nms(raw_boxes, iou_thresh=0.50)


def parse_crop7_label(raw_clean: str) -> Dict[str, Any]:
    s = str(raw_clean or "").strip().lower().strip(" .,:;'\"`")
    if s in VALID_7:
        return {"pred_label": s, "parse_status": "ok"}
    for lbl in VALID_7:
        if re.search(rf"\b{lbl}\b", s):
            return {"pred_label": lbl, "parse_status": "extracted"}
    return {"pred_label": "parse_fail", "parse_status": "parse_fail"}


def do_infer_s1() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)

    tr_meta = json.loads(R75_META.read_text(encoding="utf-8"))
    assert sha256_file(R75_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    doc = json.loads((INPUTS_DIR / "r79_robust_90_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    cases = doc["cases"]

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(R75_ADAPTER), is_trainable=False).eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    eos_raw = base_gen.eos_token_id
    eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
    gen_cfg = GenerationConfig(
        max_new_tokens=768, do_sample=False, repetition_penalty=1.0,
        eos_token_id=eos_raw, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    out_jsonl = RAW_DIR / "r79_qwen3_s1_calls.jsonl"
    props_by_case: Dict[str, List[Dict[str, Any]]] = {}
    s2_items: List[Dict[str, Any]] = []

    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for i, c in enumerate(cases):
            ip = Path(c["image_path"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == c["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": COMPACT_T768_PROMPT}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            toks = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
            eos_hit = bool(toks and toks[-1] in eos_set)
            raw_clean = processor.decode(toks, skip_special_tokens=True)
            parsed = parse_qwen3_json_output(raw_clean, stopped_cleanly=eos_hit)
            cid = c["case_id"]
            case_preds = norm_boxes_to_tile_px(parsed["items"], c["valid_w"], c["valid_h"])
            props_by_case[cid] = case_preds
            for pidx, p in enumerate(case_preds):
                crid = f"q3_{cid}_p{pidx:03d}"
                cp = CROPS_DIR / f"{crid}.png"
                render_redbox_crop_aug(rgb, p["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug="orig").save(cp, format="PNG")
                s2_items.append(
                    {
                        "crop_id": crid,
                        "case_id": cid,
                        "condition": c["condition"],
                        "orig_label": p["label"],
                        "bbox": p["bbox"],
                        "score": p["score"],
                        "image_path": str(cp),
                        "image_sha256": sha256_file(cp),
                    }
                )
            f.write(
                json.dumps(
                    {
                        "call_id": f"q3_rob_s1__{cid}",
                        "arm": "qwen3_s1_600",
                        "case_id": cid,
                        "condition": c["condition"],
                        "gpu_s": gpu_s,
                        "raw_clean_text": raw_clean,
                        "parsed": parsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()
            if (i + 1) % 18 == 0 or i + 1 == len(cases):
                print(f"[qwen3_rob_s1] {i + 1}/90 ({c['condition']}) st={parsed['parse_status']} n={len(case_preds)}", flush=True)

    (RAW_DIR / "r79_qwen3_s1_proposals.json").write_text(json.dumps(props_by_case, indent=2), encoding="utf-8")
    (INPUTS_DIR / "r79_q3_s2_inputs_only.json").write_text(
        json.dumps({"gt_included": False, "proposals": s2_items}, indent=2),
        encoding="utf-8",
    )
    meta = {
        "arm": "qwen3_s1_600",
        "gt_read_during_inference": False,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(cases),
        "total_proposals": len(s2_items),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r79_qwen3_s1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_QWEN3_ROBUST_S1_OK calls={len(cases)} proposals={len(s2_items)} infer_s={meta['total_infer_s']}", flush=True)


def do_infer_s2() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    s2_doc = json.loads((INPUTS_DIR / "r79_q3_s2_inputs_only.json").read_text(encoding="utf-8"))
    assert s2_doc.get("gt_included") is False
    props = s2_doc["proposals"]

    out_jsonl = RAW_DIR / "r79_qwen3_s2_calls.jsonl"
    meta_p = RAW_DIR / "r79_qwen3_s2_meta.json"
    if not props:
        out_jsonl.write_text("", encoding="utf-8")
        meta_p.write_text(json.dumps({"arm": "qwen3_s1_600_crop7v3_pure", "calls": 0, "total_infer_s": 0.0, "peak_vram_mib": 0.0}, indent=2), encoding="utf-8")
        print("INFER_QWEN3_ROBUST_S2_OK calls=0", flush=True)
        return

    tr_meta = json.loads(R76_META.read_text(encoding="utf-8"))
    assert sha256_file(R76_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 200704, "longest_edge": 200704})
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(R76_ADAPTER), is_trainable=False).eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    gen_cfg = GenerationConfig(
        max_new_tokens=8, do_sample=False, repetition_penalty=1.0,
        eos_token_id=base_gen.eos_token_id, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for i, p in enumerate(props):
            ip = Path(p["image_path"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == p["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_PROMPT}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            raw_clean = processor.decode(out_ids[0, inputs["input_ids"].shape[1] :].tolist(), skip_special_tokens=True)
            parsed = parse_crop7_label(raw_clean)
            f.write(
                json.dumps(
                    {
                        "call_id": f"q3_rob_s2__{p['crop_id']}",
                        "arm": "qwen3_s1_600_crop7v3_pure",
                        "case_id": p["case_id"],
                        "crop_id": p["crop_id"],
                        "gpu_s": gpu_s,
                        "raw_clean_text": raw_clean,
                        **parsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()
            if (i + 1) % 150 == 0 or i + 1 == len(props):
                print(f"[qwen3_rob_s2] {i + 1}/{len(props)} last={parsed['pred_label']}", flush=True)

    meta = {
        "arm": "qwen3_s1_600_crop7v3_pure",
        "gt_read_during_inference": False,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(props),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_QWEN3_ROBUST_S2_OK calls={len(props)} infer_s={meta['total_infer_s']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("infer_s1", "infer_s2", "all"), default="all")
    args = parser.parse_args()
    if args.phase == "all":
        for ph in ("infer_s1", "infer_s2"):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
        print("QWEN3_ROBUST_R79_OK", flush=True)
    elif args.phase == "infer_s1":
        do_infer_s1()
    else:
        do_infer_s2()


if __name__ == "__main__":
    main()
