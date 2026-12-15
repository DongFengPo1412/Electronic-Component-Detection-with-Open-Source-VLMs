"""DeepSeek-VL-1.3B-Chat Round 77:
Zero-training frozen s4_front (264 384x384 sub-tiles) generalization test
using frozen R75 ds_sub384_s1 + frozen R74 ds_crop7_v2.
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

REPO_SRC = Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R74_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS, R74_SCRIPTS, REPO_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_path  # noqa: E402
from dslr_lib_r70 import TileSpec, parse_deepseek_json_output, reconstruct_board_from_tile_preds  # noqa: E402
from prepare_r74_corpora import render_redbox_crop  # noqa: E402

DEEPSEEK_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\deepseek-ai--deepseek-vl-1.3b-chat\snapshots\master"
R75_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\ds_sub384_s1")
R75_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\raw\r75_ds_sub384_s1_train_meta.json")
R74_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\adapters\ds_crop7_v2")
R74_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round74-20261213\raw\r74_ds_crop7_v2_train_meta.json")

R77_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round77-20261213")
INPUTS_DIR = R77_CACHE / "inputs"
RAW_DIR = R77_CACHE / "raw"
CROPS_DIR = R77_CACHE / "stage2_crops" / "ds" / "s4_front"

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
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)

    tr_meta = json.loads(R75_META.read_text(encoding="utf-8"))
    assert sha256_file(R75_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(R75_ADAPTER / "aligner_bf16.safetensors") == tr_meta["aligner_sha256"]

    doc = json.loads((INPUTS_DIR / "r77_s4_sub384_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    tiles = doc["tiles"]

    t0 = time.perf_counter()
    processor = VLChatProcessor.from_pretrained(DEEPSEEK_DIR, local_files_only=True)
    model = MultiModalityCausalLM.from_pretrained(DEEPSEEK_DIR, local_files_only=True, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.language_model = PeftModel.from_pretrained(model.language_model, str(R75_ADAPTER), is_trainable=False)
    model.aligner.load_state_dict(load_file(str(R75_ADAPTER / "aligner_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    tok = processor.tokenizer
    eos_id = int(tok.eos_token_id)
    out_jsonl = RAW_DIR / "r77_ds_s4_s1_calls.jsonl"
    tile_parsed_items: Dict[int, List[Dict[str, Any]]] = {}
    tile_specs = [TileSpec(**t["tile_spec"]) for t in tiles]

    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    trunc_c = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for t in tiles:
            ip = Path(t["image_path"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == t["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            conv = [{"role": "User", "content": f"<image_placeholder>{COMPACT_T768_PROMPT}", "images": ["img"]}, {"role": "Assistant", "content": ""}]
            prep = processor(conversations=conv, images=[rgb], force_batchify=True).to("cuda:0", dtype=torch.bfloat16)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                inputs_embeds = model.prepare_inputs_embeds(**prep)
                gen_out = model.language_model.generate(
                    inputs_embeds=inputs_embeds, attention_mask=prep.attention_mask,
                    pad_token_id=eos_id, bos_token_id=tok.bos_token_id, eos_token_id=eos_id,
                    max_new_tokens=256, do_sample=False, use_cache=True,
                )
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            toks = gen_out[0].cpu().tolist()
            eos_hit = bool(toks and toks[-1] == eos_id)
            trunc = bool((not eos_hit) and len(toks) >= 256)
            if trunc:
                trunc_c += 1
            raw_clean = tok.decode(toks, skip_special_tokens=True)
            parsed = parse_deepseek_json_output(raw_clean, stopped_cleanly=eos_hit)
            tidx = int(t["tile_index"])
            tile_parsed_items[tidx] = parsed["items"]
            f.write(
                json.dumps(
                    {
                        "call_id": f"ds_r77_s4_s1__T{tidx:03d}",
                        "arm": "deepseek_r77_sub384_s1",
                        "model_key": "deepseek",
                        "side_id": "s4_front",
                        "tile_index": tidx,
                        "gen_tokens": len(toks),
                        "eos_hit": eos_hit,
                        "truncated": trunc,
                        "gpu_s": gpu_s,
                        "raw_clean_text": raw_clean,
                        "parsed": parsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()
            if (tidx + 1) % 40 == 0 or tidx + 1 == len(tiles):
                print(f"[ds_s4_s1] T{tidx + 1:03d}/{len(tiles)} st={parsed['parse_status']} n={len(parsed['items'])} {gpu_s}s", flush=True)

    recon = reconstruct_board_from_tile_preds(tile_specs, tile_parsed_items, iou_thresh=0.50)
    (RAW_DIR / "r77_ds_s4_s1_proposals.json").write_text(json.dumps(recon, indent=2), encoding="utf-8")

    stage2_items: List[Dict[str, Any]] = []
    tif_p = Path(doc["tif_path"])
    assert_not_sealed_path(tif_p)
    with Image.open(tif_p) as im:
        board_rgb = im.convert("RGB")
        for idx, p in enumerate(recon["post_nms_boxes"]):
            cid = f"s4_dsp{idx:04d}"
            cp = CROPS_DIR / f"{cid}.png"
            render_redbox_crop(board_rgb, p["bbox"], out_size=320, context_scale=2.5, min_side=128.0).save(cp, format="PNG")
            stage2_items.append(
                {
                    "crop_id": cid,
                    "side_id": "s4_front",
                    "board_id": "s4",
                    "orig_label": p["label"],
                    "bbox": p["bbox"],
                    "score": p["score"],
                    "image_path": str(cp),
                    "image_sha256": sha256_file(cp),
                }
            )

    (INPUTS_DIR / "r77_ds_s4_s2_inputs_only.json").write_text(
        json.dumps({"gt_included": False, "side_id": "s4_front", "proposals": stage2_items}, indent=2),
        encoding="utf-8",
    )
    meta = {
        "arm": "deepseek_r77_sub384_s1",
        "gt_read_during_inference": False,
        "exact_reload_verified": True,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(tiles),
        "truncated": trunc_c,
        "reconstructed_counts": recon["counts"],
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r77_ds_s4_s1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_DS_S4_S1_OK calls={len(tiles)} post_nms={recon['counts']['post_nms']} infer_s={meta['total_infer_s']}", flush=True)


def do_infer_s2() -> None:
    import torch
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor

    s2_doc = json.loads((INPUTS_DIR / "r77_ds_s4_s2_inputs_only.json").read_text(encoding="utf-8"))
    assert s2_doc.get("gt_included") is False
    props = s2_doc["proposals"]

    out_jsonl = RAW_DIR / "r77_ds_s4_s2_calls.jsonl"
    meta_p = RAW_DIR / "r77_ds_s4_s2_meta.json"
    if not props:
        out_jsonl.write_text("", encoding="utf-8")
        meta = {"arm": "deepseek_r77_sub384_2stage_pure", "gt_read_during_inference": False, "exact_reload_verified": True, "load_s": 0.0, "total_infer_s": 0.0, "calls": 0, "peak_vram_mib": 0.0, "calls_sha256": sha256_file(out_jsonl)}
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("INFER_DS_S4_S2_OK calls=0", flush=True)
        return

    tr_meta = json.loads(R74_META.read_text(encoding="utf-8"))
    assert sha256_file(R74_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]
    assert sha256_file(R74_ADAPTER / "aligner_bf16.safetensors") == tr_meta["aligner_sha256"]

    t0 = time.perf_counter()
    processor = VLChatProcessor.from_pretrained(DEEPSEEK_DIR, local_files_only=True)
    model = MultiModalityCausalLM.from_pretrained(DEEPSEEK_DIR, local_files_only=True, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.language_model = PeftModel.from_pretrained(model.language_model, str(R74_ADAPTER), is_trainable=False)
    model.aligner.load_state_dict(load_file(str(R74_ADAPTER / "aligner_bf16.safetensors")), strict=True)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    tok = processor.tokenizer
    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for p in props:
            ip = Path(p["image_path"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == p["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            conv = [{"role": "User", "content": f"<image_placeholder>{CROP7_PROMPT}", "images": ["img"]}, {"role": "Assistant", "content": ""}]
            prep = processor(conversations=conv, images=[rgb], force_batchify=True).to("cuda:0", dtype=torch.bfloat16)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.inference_mode():
                inputs_embeds = model.prepare_inputs_embeds(**prep)
                gen_out = model.language_model.generate(
                    inputs_embeds=inputs_embeds, attention_mask=prep.attention_mask,
                    pad_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                    max_new_tokens=8, do_sample=False, use_cache=True,
                )
            torch.cuda.synchronize()
            gpu_s = round(time.perf_counter() - ts, 3)
            tot_gpu_s += gpu_s
            raw_clean = tok.decode(gen_out[0].cpu().tolist(), skip_special_tokens=True)
            parsed = parse_crop7_label(raw_clean)
            f.write(
                json.dumps(
                    {
                        "call_id": f"ds_r77_s4_s2__{p['crop_id']}",
                        "arm": "deepseek_r77_sub384_2stage_pure",
                        "model_key": "deepseek",
                        "side_id": "s4_front",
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

    meta = {
        "arm": "deepseek_r77_sub384_2stage_pure",
        "stage2_adapter": "r74_ds_crop7_v2",
        "gt_read_during_inference": False,
        "exact_reload_verified": True,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(props),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_DS_S4_S2_OK calls={len(props)} infer_s={meta['total_infer_s']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("infer_s1", "infer_s2", "all"), default="all")
    args = parser.parse_args()
    if args.phase == "all":
        for ph in ("infer_s1", "infer_s2"):
            print(f"=== Subprocess DeepSeek s4_front R77 [{ph}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
        print("DEEPSEEK_S4_R77_OK", flush=True)
    elif args.phase == "infer_s1":
        do_infer_s1()
    else:
        do_infer_s2()


if __name__ == "__main__":
    main()
