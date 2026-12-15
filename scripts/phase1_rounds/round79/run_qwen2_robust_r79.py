"""Qwen2-VL-2B-Instruct Round 79 Robustness Inference (90 degraded/clean images):
Uses frozen R76 qwen2_s1_600 (skip_special_tokens=False!) + frozen R74 qwen2_crop7_v2.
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

# NO dependency-overlay for Qwen2
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R74_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R74_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX  # noqa: E402
from dslr_lib_r70 import normalize_component_label, parse_qwen2_native_output, same_class_nms  # noqa: E402
from prepare_r74_corpora import render_redbox_crop  # noqa: E402

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
R76_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen2_s1_600")
R76_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\raw\r76_qwen2_s1_600_train_meta.json")
R74_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\adapters\qwen2_crop7_v2")
R74_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\raw\r74_qwen2_crop7_v2_train_meta.json")

R79_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213")
INPUTS_DIR = R79_CACHE / "inputs"
RAW_DIR = R79_CACHE / "raw"
CROPS_DIR = R79_CACHE / "stage2_crops" / "q2"

QWEN2_NATIVE_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    "Output using Qwen2 grounding tags for every component as "
    "<|object_ref_start|>label<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|> "
    "with integer coordinates in [0, 1000], or output [] if none are visible."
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
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)

    tr_meta = json.loads(R76_META.read_text(encoding="utf-8"))
    assert sha256_file(R76_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(R76_ADAPTER / "visual_merger_bf16.safetensors") == tr_meta["merger_sha256"]

    doc = json.loads((INPUTS_DIR / "r79_robust_90_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    cases = doc["cases"]

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=65536, max_pixels=451584)
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(R76_ADAPTER), is_trainable=False)
    model.base_model.model.visual.merger.load_state_dict(load_file(str(R76_ADAPTER / "visual_merger_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    eos_raw = base_gen.eos_token_id
    eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
    gen_cfg = GenerationConfig(
        max_new_tokens=768, do_sample=False, repetition_penalty=1.0,
        eos_token_id=eos_raw, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    out_jsonl = RAW_DIR / "r79_qwen2_s1_calls.jsonl"
    done_rows: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                if "case_id" in obj and "parsed" in obj:
                    done_rows[obj["case_id"]] = obj
            except json.JSONDecodeError:
                pass
    if done_rows:
        print(f"[qwen2_rob_s1] Resuming with {len(done_rows)} completed cases from disk", flush=True)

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
            cid = c["case_id"]
            if cid in done_rows:
                row_obj = done_rows[cid]
                parsed = row_obj["parsed"]
                gpu_s = float(row_obj["gpu_s"])
                tot_gpu_s += gpu_s
            else:
                msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": QWEN2_NATIVE_PROMPT}]}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
                torch.cuda.synchronize()
                ts = time.perf_counter()
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, generation_config=gen_cfg)
                torch.cuda.synchronize()
                gpu_s = round(time.perf_counter() - ts, 3)
                tot_gpu_s += gpu_s
                toks = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
                eos_hit = bool(toks and toks[-1] in eos_set)
                raw_special = processor.decode(toks, skip_special_tokens=False)
                raw_clean = processor.decode(toks, skip_special_tokens=True)
                parsed = parse_qwen2_native_output(raw_special, stopped_cleanly=eos_hit)
                row_obj = {
                    "call_id": f"q2_rob_s1__{cid}",
                    "arm": "qwen2_s1_600",
                    "case_id": cid,
                    "condition": c["condition"],
                    "gpu_s": gpu_s,
                    "raw_special_text": raw_special,
                    "raw_clean_text": raw_clean,
                    "parsed": parsed,
                }
            case_preds = norm_boxes_to_tile_px(parsed["items"], c["valid_w"], c["valid_h"])
            props_by_case[cid] = case_preds
            for pidx, p in enumerate(case_preds):
                crid = f"q2_{cid}_p{pidx:03d}"
                cp = CROPS_DIR / f"{crid}.png"
                if not cp.is_file():
                    render_redbox_crop(rgb, p["bbox"], out_size=320, context_scale=2.5, min_side=128.0).save(cp, format="PNG")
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
            f.write(json.dumps(row_obj, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 18 == 0 or i + 1 == len(cases):
                print(f"[qwen2_rob_s1] {i + 1}/90 ({c['condition']}) st={parsed['parse_status']} n={len(case_preds)}", flush=True)

    (RAW_DIR / "r79_qwen2_s1_proposals.json").write_text(json.dumps(props_by_case, indent=2), encoding="utf-8")
    (INPUTS_DIR / "r79_q2_s2_inputs_only.json").write_text(
        json.dumps({"gt_included": False, "proposals": s2_items}, indent=2),
        encoding="utf-8",
    )
    meta = {
        "arm": "qwen2_s1_600",
        "gt_read_during_inference": False,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(cases),
        "total_proposals": len(s2_items),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r79_qwen2_s1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_QWEN2_ROBUST_S1_OK calls={len(cases)} proposals={len(s2_items)} infer_s={meta['total_infer_s']}", flush=True)


def do_infer_s2() -> None:
    import torch
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    s2_doc = json.loads((INPUTS_DIR / "r79_q2_s2_inputs_only.json").read_text(encoding="utf-8"))
    assert s2_doc.get("gt_included") is False
    props = s2_doc["proposals"]

    out_jsonl = RAW_DIR / "r79_qwen2_s2_calls.jsonl"
    meta_p = RAW_DIR / "r79_qwen2_s2_meta.json"
    if not props:
        out_jsonl.write_text("", encoding="utf-8")
        meta_p.write_text(json.dumps({"arm": "qwen2_s1_600_2stage_pure", "calls": 0, "total_infer_s": 0.0, "peak_vram_mib": 0.0}, indent=2), encoding="utf-8")
        print("INFER_QWEN2_ROBUST_S2_OK calls=0", flush=True)
        return

    tr_meta = json.loads(R74_META.read_text(encoding="utf-8"))
    assert sha256_file(R74_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(R74_ADAPTER / "visual_merger_bf16.safetensors") == tr_meta["merger_sha256"]

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=102400, max_pixels=102400)
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(R74_ADAPTER), is_trainable=False)
    model.base_model.model.visual.merger.load_state_dict(load_file(str(R74_ADAPTER / "visual_merger_bf16.safetensors")), strict=True)
    model.eval()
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
                out_ids = model.generate(**inputs, generation_config=gen_cfg)
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            raw_clean = processor.decode(out_ids[0, inputs["input_ids"].shape[1] :].tolist(), skip_special_tokens=True)
            parsed = parse_crop7_label(raw_clean)
            f.write(
                json.dumps(
                    {
                        "call_id": f"q2_rob_s2__{p['crop_id']}",
                        "arm": "qwen2_s1_600_2stage_pure",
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
                print(f"[qwen2_rob_s2] {i + 1}/{len(props)} last={parsed['pred_label']}", flush=True)

    meta = {
        "arm": "qwen2_s1_600_2stage_pure",
        "gt_read_during_inference": False,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(props),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_QWEN2_ROBUST_S2_OK calls={len(props)} infer_s={meta['total_infer_s']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("infer_s1", "infer_s2", "all"), default="all")
    args = parser.parse_args()
    if args.phase == "all":
        for ph in ("infer_s1", "infer_s2"):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
        print("QWEN2_ROBUST_R79_OK", flush=True)
    elif args.phase == "infer_s1":
        do_infer_s1()
    else:
        do_infer_s2()


if __name__ == "__main__":
    main()
