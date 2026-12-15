"""Qwen2-VL-2B-Instruct Round 89 Track B (base transformers 4.46.x, NEVER add dependency-overlay):
Test the small-object visual-token granularity hypothesis on s20_front (111 GT) via pure-VLM 2x2 448px sub-tiling:
  --phase s1_sub448  : Run frozen R76 qwen2_s1_600 on 140 sub-tiles (448px, max_pixels=451584), reconstruct s20_front boxes, render Stage-2 crops.
  --phase s2_crop7v4 : Run frozen R81 qwen2_r81_crop7v4 (320px, 7-class softmax) on reconstructed proposals.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R84_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dslr_lib_r70 import TileSpec, parse_qwen2_native_output, reconstruct_board_from_tile_preds  # noqa: E402
from prepare_r84_corpora import CROP7_V4_PROMPT, render_redbox_crop_v5  # noqa: E402

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
R76_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen2_s1_600")
R76_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\raw\r76_qwen2_s1_600_train_meta.json")
R81_S2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\adapters\qwen2_r81_crop7v4")
R81_S2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_crop7v4_train_meta.json")
S20_TIF = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-final-dev-expansion-20261116\extracted\s20\DSLR\img\s20_front.tif")

R89_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round89-20261213")
INPUTS_DIR = R89_CACHE / "inputs"
RAW_DIR = R89_CACHE / "raw"

QWEN2_NATIVE_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    "Output using Qwen2 grounding tags for every component as "
    "<|object_ref_start|>label<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|> "
    "with integer coordinates in [0, 1000], or output [] if none are visible."
)
VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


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


def do_s1_sub448() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46")
    tr_m = json.loads(R76_S1_META.read_text(encoding="utf-8"))
    assert sha256_file(R76_S1_ADAPTER / "adapter_model.safetensors") == tr_m["lora_sha256"]
    assert sha256_file(R76_S1_ADAPTER / "visual_merger_bf16.safetensors") == tr_m["merger_sha256"]

    doc = json.loads((INPUTS_DIR / "r89_q2_s20_sub448_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False and len(doc["subtiles"]) == 140
    subtiles = doc["subtiles"]

    out_jsonl = RAW_DIR / "r89_q2_s20_sub448_s1_calls.jsonl"
    existing: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["sub_id"]] = r

    rem = [st for st in subtiles if st["sub_id"] not in existing]
    load_s, peak_vram = 0.0, 0.0
    if rem:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=65536, max_pixels=451584)
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True, device_map={"": "cuda:0"}
        )
        model = PeftModel.from_pretrained(base_model, str(R76_S1_ADAPTER), is_trainable=False)
        model.base_model.model.visual.merger.load_state_dict(load_file(str(R76_S1_ADAPTER / "visual_merger_bf16.safetensors")), strict=True)
        model.eval()
        load_s = round(time.perf_counter() - t0, 3)

        base_gen = model.generation_config
        eos_raw = base_gen.eos_token_id
        eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
        gen_cfg = GenerationConfig(
            max_new_tokens=512, do_sample=False, repetition_penalty=1.0,
            eos_token_id=eos_raw, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )
        torch.cuda.reset_peak_memory_stats(0)
        mode = "a" if existing else "w"
        with out_jsonl.open(mode, encoding="utf-8") as f:
            for st in rem:
                assert_not_sealed_board(st["board_id"])
                ip = Path(st["image_path"])
                assert_not_sealed_path(ip)
                assert sha256_file(ip) == st["image_sha256"]
                with Image.open(ip) as im:
                    rgb = im.convert("RGB")
                msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": QWEN2_NATIVE_PROMPT}]}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
                torch.cuda.synchronize()
                ts = time.perf_counter()
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, generation_config=gen_cfg)
                torch.cuda.synchronize()
                gpu_s = round(time.perf_counter() - ts, 3)
                toks = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
                eos_hit = bool(toks and toks[-1] in eos_set)
                trunc = bool((not eos_hit) and len(toks) >= 512)
                raw_special = processor.decode(toks, skip_special_tokens=False)
                raw_clean = processor.decode(toks, skip_special_tokens=True)
                parsed = parse_qwen2_native_output(raw_special, stopped_cleanly=eos_hit)
                row = {
                    "call_id": f"q2_r89_sub448__{st['sub_id']}",
                    "arm": "qwen2_r89_s20_sub448_s1",
                    "sub_id": st["sub_id"],
                    "tile_index": int(st["tile_index"]),
                    "gen_tokens": len(toks),
                    "eos_hit": eos_hit,
                    "truncated": trunc,
                    "gpu_s": gpu_s,
                    "raw_special_text": raw_special,
                    "raw_clean_text": raw_clean,
                    "parsed": parsed,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                existing[st["sub_id"]] = row
                if len(existing) % 20 == 0 or len(existing) == 140:
                    print(f"[q2_s1_sub448] {len(existing)}/140 last={len(parsed['items'])} {gpu_s}s", flush=True)
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    spec_fields = set(TileSpec.__dataclass_fields__.keys())
    sub_specs = [TileSpec(**{k: v for k, v in st["tile_spec"].items() if k in spec_fields}) for st in subtiles]
    sub_parsed = {int(st["tile_index"]): existing[st["sub_id"]]["parsed"]["items"] for st in subtiles}
    recon = reconstruct_board_from_tile_preds(sub_specs, sub_parsed, iou_thresh=0.50)
    (RAW_DIR / "r89_q2_s20_sub448_proposals.json").write_text(json.dumps(recon, indent=2), encoding="utf-8")

    # Render 448px ctx=1.8 crops on s20_front.tif matching R81 Stage-2 input specification
    crops_dir = INPUTS_DIR / "q2_s20_sub448_s2_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    s2_props: List[Dict[str, Any]] = []
    with Image.open(S20_TIF) as im:
        board_rgb = im.convert("RGB")
        for idx, p in enumerate(recon["post_nms_boxes"]):
            cid = f"q2_sub448_p{idx:04d}"
            cp = crops_dir / f"{cid}.png"
            if not cp.is_file():
                render_redbox_crop_v5(
                    board_rgb, p["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug="orig", box_expand=0.0, box_width=3
                ).save(cp, format="PNG")
            s2_props.append(
                {
                    "crop_id": cid, "side_id": "s20_front", "board_id": "s20",
                    "orig_label": p["label"], "bbox": p["bbox"], "score": 1.0,
                    "image_path": str(cp), "image_sha256": sha256_file(cp),
                }
            )
    (INPUTS_DIR / "r89_q2_s20_sub448_s2_inputs_only.json").write_text(
        json.dumps({"schema_version": "r89_q2_sub448_s2_v1", "gt_included": False, "total": len(s2_props), "proposals": s2_props}, indent=2),
        encoding="utf-8",
    )
    all_rows = [existing[st["sub_id"]] for st in subtiles]
    meta = {
        "arm": "qwen2_r89_s20_sub448_s1", "load_s": load_s,
        "total_infer_s": round(sum(r["gpu_s"] for r in all_rows), 3),
        "calls": len(all_rows), "proposals_reconstructed": len(s2_props),
        "peak_vram_mib": peak_vram, "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r89_q2_s20_sub448_s1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_Q2_SUB448_S1_OK calls=140 props={len(s2_props)} infer_s={meta['total_infer_s']}s peak={peak_vram} MiB")


def do_s2_crop7v4() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46")
    tr_m = json.loads(R81_S2_META.read_text(encoding="utf-8"))
    assert sha256_file(R81_S2_ADAPTER / "adapter_model.safetensors") == tr_m["lora_sha256"]
    assert sha256_file(R81_S2_ADAPTER / "visual_merger_bf16.safetensors") == tr_m["merger_sha256"]

    doc = json.loads((INPUTS_DIR / "r89_q2_s20_sub448_s2_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    props = doc["proposals"]
    out_jsonl = RAW_DIR / "r89_q2_s20_sub448_s2_calls.jsonl"

    existing: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["crop_id"]] = r

    rem = [p for p in props if p["crop_id"] not in existing]
    load_s, peak_vram = 0.0, 0.0
    if rem:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=102400, max_pixels=102400)
        first_tok_ids = {lbl: processor.tokenizer.encode(lbl, add_special_tokens=False)[0] for lbl in VALID_7}
        assert len(set(first_tok_ids.values())) == 7
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True, device_map={"": "cuda:0"}
        )
        model = PeftModel.from_pretrained(base_model, str(R81_S2_ADAPTER), is_trainable=False)
        model.base_model.model.visual.merger.load_state_dict(load_file(str(R81_S2_ADAPTER / "visual_merger_bf16.safetensors")), strict=True)
        model.eval()
        load_s = round(time.perf_counter() - t0, 3)

        base_gen = model.generation_config
        gen_cfg = GenerationConfig(
            max_new_tokens=8, do_sample=False, repetition_penalty=1.0,
            eos_token_id=base_gen.eos_token_id, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )
        torch.cuda.reset_peak_memory_stats(0)
        mode = "a" if existing else "w"
        with out_jsonl.open(mode, encoding="utf-8") as f:
            for p in rem:
                ip = Path(p["image_path"])
                assert_not_sealed_board(p["board_id"])
                assert sha256_file(ip) == p["image_sha256"]
                with Image.open(ip) as im:
                    rgb = im.convert("RGB")
                msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_V4_PROMPT}]}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
                torch.cuda.synchronize()
                ts = time.perf_counter()
                with torch.inference_mode():
                    gen_out = model.generate(**inputs, generation_config=gen_cfg, output_scores=True, return_dict_in_generate=True)
                torch.cuda.synchronize()
                gpu_s = round(time.perf_counter() - ts, 3)
                raw_clean = processor.decode(gen_out.sequences[0, inputs["input_ids"].shape[1] :].tolist(), skip_special_tokens=True)
                parsed = parse_crop7_label(raw_clean)
                conf = extract_7class_confidence(gen_out.scores[0][0], first_tok_ids, parsed["pred_label"])
                row = {
                    "call_id": f"q2_r89_sub448_s2__{p['crop_id']}",
                    "arm": "qwen2_r89_s20_sub448_2stage",
                    "crop_id": p["crop_id"],
                    "side_id": p["side_id"],
                    "gpu_s": gpu_s,
                    "raw_clean_text": raw_clean,
                    **parsed,
                    **conf,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                existing[p["crop_id"]] = row
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    all_rows = [existing[p["crop_id"]] for p in props]
    meta = {
        "arm": "qwen2_r89_s20_sub448_2stage", "load_s": load_s,
        "total_infer_s": round(sum(r["gpu_s"] for r in all_rows), 3),
        "calls": len(all_rows), "peak_vram_mib": peak_vram,
        "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r89_q2_s20_sub448_s2_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_Q2_SUB448_S2_OK calls={len(all_rows)} infer_s={meta['total_infer_s']}s peak={peak_vram} MiB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("s1_sub448", "s2_crop7v4"), required=True)
    args = parser.parse_args()
    if args.phase == "s1_sub448":
        do_s1_sub448()
    else:
        do_s2_crop7v4()


if __name__ == "__main__":
    main()
