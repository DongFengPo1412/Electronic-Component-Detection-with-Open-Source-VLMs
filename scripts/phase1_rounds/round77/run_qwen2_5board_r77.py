"""Qwen2-VL-2B-Instruct Round 77:
Zero-training frozen 5-board generalization (s1, s2, s3, s4, s30; 471 tiles)
using frozen R76 qwen2_s1_600 (decoded with skip_special_tokens=False) + frozen R74 qwen2_crop7_v2.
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

# NO dependency-overlay for Qwen2 (uses base transformers 4.46.3)
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R74_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R74_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_path  # noqa: E402
from dslr_lib_r70 import TileSpec, parse_qwen2_native_output, reconstruct_board_from_tile_preds  # noqa: E402
from prepare_r74_corpora import render_redbox_crop  # noqa: E402

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
R76_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen2_s1_600")
R76_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\raw\r76_qwen2_s1_600_train_meta.json")
R74_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\adapters\qwen2_crop7_v2")
R74_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\raw\r74_qwen2_crop7_v2_train_meta.json")

R77_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round77-20261213")
INPUTS_DIR = R77_CACHE / "inputs"
RAW_DIR = R77_CACHE / "raw"
CROPS_DIR = R77_CACHE / "stage2_crops" / "q2"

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

    doc = json.loads((INPUTS_DIR / "r77_5board_t768_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False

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

    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    tot_calls = 0
    per_board_meta: Dict[str, Any] = {}
    all_s2_proposals: List[Dict[str, Any]] = []

    for board in doc["boards"]:
        sid = board["side_id"]
        tiles = board["tiles"]
        b_calls_p = RAW_DIR / f"r77_qwen2_s1_{sid}_calls.jsonl"
        b_props_p = RAW_DIR / f"r77_qwen2_s1_{sid}_proposals.json"
        b_s2_json = RAW_DIR / f"r77_qwen2_s2_inputs_{sid}.json"

        if b_calls_p.is_file() and b_props_p.is_file() and b_s2_json.is_file():
            existing_calls = [ln for ln in b_calls_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(existing_calls) == len(tiles):
                b_s2_items = json.loads(b_s2_json.read_text(encoding="utf-8"))
                all_s2_proposals.extend(b_s2_items)
                per_board_meta[sid] = {"tiles": len(tiles), "post_nms": len(b_s2_items), "resumed": True}
                print(f"[qwen2_5b_s1] {sid}: resumed ({len(tiles)} tiles, {len(b_s2_items)} proposals)", flush=True)
                continue

        tile_parsed_items: Dict[int, List[Dict[str, Any]]] = {}
        tile_specs = [TileSpec(**t["tile_spec"]) for t in tiles]
        b_gpu_s = 0.0
        trunc_c = 0

        with b_calls_p.open("w", encoding="utf-8") as f:
            for t in tiles:
                ip = Path(t["image_path"])
                assert_not_sealed_path(ip)
                assert sha256_file(ip) == t["image_sha256"]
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
                b_gpu_s += gpu_s
                tot_gpu_s += gpu_s
                tot_calls += 1
                toks = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
                eos_hit = bool(toks and toks[-1] in eos_set)
                trunc = bool((not eos_hit) and len(toks) >= 768)
                if trunc:
                    trunc_c += 1
                raw_special = processor.decode(toks, skip_special_tokens=False)
                raw_clean = processor.decode(toks, skip_special_tokens=True)
                parsed = parse_qwen2_native_output(raw_special, stopped_cleanly=eos_hit)
                tidx = int(t["tile_index"])
                tile_parsed_items[tidx] = parsed["items"]
                f.write(
                    json.dumps(
                        {
                            "call_id": f"qwen2_r77_s1__{sid}_T{tidx:03d}",
                            "arm": "qwen2_r77_s1_600",
                            "model_key": "qwen2",
                            "side_id": sid,
                            "board_id": board["board_id"],
                            "tile_index": tidx,
                            "gen_tokens": len(toks),
                            "eos_hit": eos_hit,
                            "truncated": trunc,
                            "gpu_s": gpu_s,
                            "raw_special_text": raw_special,
                            "raw_clean_text": raw_clean,
                            "parsed": parsed,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                f.flush()
                if (tidx + 1) % 20 == 0 or tidx + 1 == len(tiles):
                    print(f"[qwen2_5b_s1] {sid} T{tidx + 1:03d}/{len(tiles)} st={parsed['parse_status']} n={len(parsed['items'])} {gpu_s}s", flush=True)

        recon = reconstruct_board_from_tile_preds(tile_specs, tile_parsed_items, iou_thresh=0.50)
        b_props_p.write_text(json.dumps(recon, indent=2), encoding="utf-8")

        b_crop_dir = CROPS_DIR / sid
        b_crop_dir.mkdir(parents=True, exist_ok=True)
        b_s2_items: List[Dict[str, Any]] = []
        tif_p = Path(board["tif_path"])
        assert_not_sealed_path(tif_p)
        with Image.open(tif_p) as im:
            board_rgb = im.convert("RGB")
            for idx, p in enumerate(recon["post_nms_boxes"]):
                cid = f"{sid}_q2p{idx:04d}"
                cp = b_crop_dir / f"{cid}.png"
                render_redbox_crop(board_rgb, p["bbox"], out_size=320, context_scale=2.5, min_side=128.0).save(cp, format="PNG")
                b_s2_items.append(
                    {
                        "crop_id": cid,
                        "side_id": sid,
                        "board_id": board["board_id"],
                        "orig_label": p["label"],
                        "bbox": p["bbox"],
                        "score": p["score"],
                        "image_path": str(cp),
                        "image_sha256": sha256_file(cp),
                    }
                )
        b_s2_json.write_text(json.dumps(b_s2_items, indent=2), encoding="utf-8")
        all_s2_proposals.extend(b_s2_items)
        per_board_meta[sid] = {
            "tiles": len(tiles),
            "infer_gpu_s": round(b_gpu_s, 3),
            "truncated": trunc_c,
            "counts": recon["counts"],
            "resumed": False,
        }
        print(f"[qwen2_5b_s1] {sid} DONE post_nms={recon['counts']['post_nms']} gpu_s={round(b_gpu_s, 1)}", flush=True)

    (INPUTS_DIR / "r77_q2_s2_inputs_only.json").write_text(
        json.dumps({"gt_included": False, "proposals": all_s2_proposals}, indent=2),
        encoding="utf-8",
    )
    meta = {
        "arm": "qwen2_r77_s1_600",
        "gt_read_during_inference": False,
        "exact_reload_verified": True,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": tot_calls,
        "total_proposals": len(all_s2_proposals),
        "per_board": per_board_meta,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
    }
    (RAW_DIR / "r77_qwen2_s1_5board_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_QWEN2_5BOARD_S1_OK proposals={len(all_s2_proposals)} infer_s={meta['total_infer_s']}", flush=True)


def do_infer_s2() -> None:
    import torch
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    s2_doc = json.loads((INPUTS_DIR / "r77_q2_s2_inputs_only.json").read_text(encoding="utf-8"))
    assert s2_doc.get("gt_included") is False
    props = s2_doc["proposals"]

    out_jsonl = RAW_DIR / "r77_qwen2_s2_5board_calls.jsonl"
    meta_p = RAW_DIR / "r77_qwen2_s2_5board_meta.json"
    if not props:
        out_jsonl.write_text("", encoding="utf-8")
        meta = {"arm": "qwen2_r77_s1_600_2stage_pure", "gt_read_during_inference": False, "exact_reload_verified": True, "load_s": 0.0, "total_infer_s": 0.0, "calls": 0, "peak_vram_mib": 0.0, "calls_sha256": sha256_file(out_jsonl)}
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("INFER_QWEN2_5BOARD_S2_OK calls=0", flush=True)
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
                        "call_id": f"qwen2_r77_s2__{p['crop_id']}",
                        "arm": "qwen2_r77_s1_600_2stage_pure",
                        "model_key": "qwen2",
                        "side_id": p["side_id"],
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
            if (i + 1) % 100 == 0 or i + 1 == len(props):
                print(f"[qwen2_5b_s2] {i + 1}/{len(props)} last={parsed['pred_label']}", flush=True)

    meta = {
        "arm": "qwen2_r77_s1_600_2stage_pure",
        "stage2_adapter": "r74_qwen2_crop7_v2",
        "gt_read_during_inference": False,
        "exact_reload_verified": True,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(props),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_QWEN2_5BOARD_S2_OK calls={len(props)} infer_s={meta['total_infer_s']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("infer_s1", "infer_s2", "all"), default="all")
    args = parser.parse_args()
    if args.phase == "all":
        for ph in ("infer_s1", "infer_s2"):
            print(f"=== Subprocess Qwen2 5-Board R77 [{ph}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
        print("QWEN2_5BOARD_R77_OK", flush=True)
    elif args.phase == "infer_s1":
        do_infer_s1()
    else:
        do_infer_s2()


if __name__ == "__main__":
    main()
