"""Qwen2-VL-2B-Instruct Round 94 3-Board Sub-448 Scaling (s2_front, s3_front, s4_front = 1,000 sub-tiles):
- --phase s1_sub448: Run frozen R93 qwen2_r93_s1_sub448 (bs=1, min=65536, max=200704, max_new_tokens=512),
  reconstruct global proposals per board, render 448px ctx=1.8 Rot4 Stage-2 crops.
- --phase s2_v4: Run frozen R81 qwen2_r81_crop7v4 (bs=4 with automatic bs=1 fallback) on reconstructed Rot4 views.
- --phase s2_v6: Run frozen R91 qwen2_r91_crop7v6 (bs=4 with automatic bs=1 fallback) on reconstructed Rot4 views.
CRITICAL ENV ISOLATION: NEVER add dependency-overlay; base transformers 4.46.x only.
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
from collections import defaultdict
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
from prepare_r84_corpora import CROP7_V4_PROMPT, SIDE_TIF_MAP, render_redbox_crop_v5  # noqa: E402

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
R93_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\adapters\qwen2_r93_s1_sub448")
R93_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\raw\r93_q2_s1_sub448_train_meta.json")
R81_S2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\adapters\qwen2_r81_crop7v4")
R81_S2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213\raw\r81_q2_crop7v4_train_meta.json")
R91_S2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\adapters\qwen2_r91_crop7v6")
R91_S2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213\raw\r91_q2_crop7v6_train_meta.json")

R94_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round94-20261213")
INPUTS_DIR = R94_CACHE / "inputs"
RAW_DIR = R94_CACHE / "raw"

TARGET_SIDES = ("s2_front", "s3_front", "s4_front")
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


def do_s1_sub448(side_filter: str) -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46")
    tr_m = json.loads(R93_S1_META.read_text(encoding="utf-8"))
    assert sha256_file(R93_S1_ADAPTER / "adapter_model.safetensors") == tr_m["lora_sha256"]
    assert sha256_file(R93_S1_ADAPTER / "visual_merger_bf16.safetensors") == tr_m["merger_sha256"]

    doc = json.loads((INPUTS_DIR / "r94_q2_3boards_sub448_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False and len(doc["subtiles"]) == 1000
    subtiles = doc["subtiles"]
    target_subtiles = subtiles if side_filter == "all" else [s for s in subtiles if s["side_id"] == side_filter]

    out_jsonl = RAW_DIR / "r94_q2_3boards_sub448_s1_calls.jsonl"
    existing: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["sub_id"]] = r

    rem = [st for st in target_subtiles if st["sub_id"] not in existing]
    load_s, peak_vram = 0.0, 0.0
    if rem:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=65536, max_pixels=200704)
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True, device_map={"": "cuda:0"}
        )
        model = PeftModel.from_pretrained(base_model, str(R93_S1_ADAPTER), is_trainable=False)
        model.base_model.model.visual.merger.load_state_dict(load_file(str(R93_S1_ADAPTER / "visual_merger_bf16.safetensors")), strict=True)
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
                parsed = parse_qwen2_native_output(raw_special, stopped_cleanly=eos_hit)
                row = {
                    "call_id": f"q2_r94_sub448__{st['sub_id']}",
                    "arm": "qwen2_r94_sub448_s1",
                    "sub_id": st["sub_id"], "side_id": st["side_id"], "tile_index": int(st["tile_index"]),
                    "gen_tokens": len(toks), "eos_hit": eos_hit, "truncated": trunc,
                    "gpu_s": gpu_s, "raw_special_text": raw_special, "parsed": parsed,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                existing[st["sub_id"]] = row
                if len(existing) % 100 == 0 or len(existing) == 1000:
                    avg_s = round(sum(r["gpu_s"] for r in existing.values()) / len(existing), 2)
                    print(f"[q2_r94_s1] {len(existing)}/1000 avg_s={avg_s}s last={len(parsed['items'])}/{gpu_s}s", flush=True)
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    if len(existing) < 1000:
        print(f"PARTIAL_R94_S1 done={len(existing)}/1000", flush=True)
        return

    # Reconstruct per board and render Rot4 Stage-2 crops
    by_side_subs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for st in subtiles:
        by_side_subs[st["side_id"]].append(st)

    spec_fields = set(TileSpec.__dataclass_fields__.keys())
    recon_by_side: Dict[str, Any] = {}
    all_props: List[Dict[str, Any]] = []
    rot4_views: List[Dict[str, Any]] = []
    crops_dir = INPUTS_DIR / "q2_3boards_s2_rot4_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    for sid in TARGET_SIDES:
        subs = by_side_subs[sid]
        specs = [TileSpec(**{k: v for k, v in st["tile_spec"].items() if k in spec_fields}) for st in subs]
        parsed_map = {int(st["tile_index"]): existing[st["sub_id"]]["parsed"]["items"] for st in subs}
        recon = reconstruct_board_from_tile_preds(specs, parsed_map, iou_thresh=0.50)
        recon_by_side[sid] = recon
        tif_p = SIDE_TIF_MAP[sid]
        assert_not_sealed_path(tif_p)
        with Image.open(tif_p) as im:
            board_rgb = im.convert("RGB")
            for idx, p in enumerate(recon["post_nms_boxes"]):
                cid = f"{sid}_r94sub_p{idx:04d}"
                all_props.append({"crop_id": cid, "side_id": sid, "board_id": sid.split("_")[0], "orig_label": p["label"], "bbox": p["bbox"], "score": 1.0})
                for rot_tag in ("orig", "rot90", "rot180", "rot270"):
                    cp = crops_dir / f"{cid}__{rot_tag}.png"
                    if not cp.is_file():
                        render_redbox_crop_v5(
                            board_rgb, p["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug=rot_tag, box_expand=0.0, box_width=3
                        ).save(cp, format="PNG")
                    rot4_views.append({
                        "view_id": f"{cid}__{rot_tag}", "crop_id": cid, "view": rot_tag,
                        "side_id": sid, "board_id": sid.split("_")[0], "orig_label": p["label"],
                        "bbox": p["bbox"], "image_path": str(cp), "image_sha256": sha256_file(cp),
                    })

    (RAW_DIR / "r94_q2_3boards_sub448_proposals.json").write_text(json.dumps(recon_by_side, indent=2), encoding="utf-8")
    (INPUTS_DIR / "r94_q2_3boards_sub448_s2_rot4_inputs_only.json").write_text(
        json.dumps({"schema_version": "r94_q2_3boards_s2_rot4_v1", "gt_included": False, "proposals": all_props, "views": rot4_views}, indent=2),
        encoding="utf-8",
    )
    all_rows = [existing[st["sub_id"]] for st in subtiles]
    meta = {
        "arm": "qwen2_r94_sub448_s1", "load_s": load_s,
        "total_infer_s": round(sum(r["gpu_s"] for r in all_rows), 3),
        "calls": len(all_rows), "proposals_reconstructed": len(all_props),
        "props_by_side": {sid: len(recon_by_side[sid]["post_nms_boxes"]) for sid in TARGET_SIDES},
        "peak_vram_mib": peak_vram, "calls_sha256": sha256_file(out_jsonl),
    }
    (RAW_DIR / "r94_q2_3boards_s1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_Q2_S1_3BOARDS_R94_OK calls=1000 props={len(all_props)} by_side={meta['props_by_side']} infer_s={meta['total_infer_s']}s peak={peak_vram} MiB", flush=True)


def do_s2(tag: str, adapter_dir: Path, meta_p_in: Path, out_name: str, meta_name: str) -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46")
    tr_m = json.loads(meta_p_in.read_text(encoding="utf-8"))
    assert sha256_file(adapter_dir / "adapter_model.safetensors") == tr_m["lora_sha256"]
    assert sha256_file(adapter_dir / "visual_merger_bf16.safetensors") == tr_m["merger_sha256"]

    doc = json.loads((INPUTS_DIR / "r94_q2_3boards_sub448_s2_rot4_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    views = doc["views"]
    out_jsonl = RAW_DIR / out_name
    meta_p = RAW_DIR / meta_name

    existing: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["view_id"]] = r

    rem = [v for v in views if v["view_id"] not in existing]
    load_s, bs, oom_fb, parse_fb, peak_vram = 0.0, 4, 0, 0, 0.0
    if rem:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=102400, max_pixels=102400)
        processor.tokenizer.padding_side = "left"
        first_tok_ids = {lbl: processor.tokenizer.encode(lbl, add_special_tokens=False)[0] for lbl in VALID_7}
        assert len(set(first_tok_ids.values())) == 7

        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        )
        model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
        model.base_model.model.visual.merger.load_state_dict(load_file(str(adapter_dir / "visual_merger_bf16.safetensors")), strict=True)
        model.eval()
        load_s = round(time.perf_counter() - t0, 3)

        base_gen = model.generation_config
        gen_cfg = GenerationConfig(
            max_new_tokens=8, do_sample=False, repetition_penalty=1.0,
            eos_token_id=base_gen.eos_token_id, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )
        torch.cuda.reset_peak_memory_stats(0)
        idx = 0
        mode = "a" if existing else "w"
        with out_jsonl.open(mode, encoding="utf-8") as f:
            while idx < len(rem):
                chunk = rem[idx : idx + bs]
                try:
                    texts, rgbs = [], []
                    for v in chunk:
                        ip = Path(v["image_path"])
                        assert_not_sealed_board(v["board_id"])
                        assert_not_sealed_path(ip)
                        assert sha256_file(ip) == v["image_sha256"]
                        with Image.open(ip) as im:
                            rgb = im.convert("RGB")
                        msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": CROP7_V4_PROMPT}]}]
                        texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                        rgbs.append(rgb)
                    inputs = processor(text=texts, images=rgbs, padding=True, return_tensors="pt").to("cuda:0")
                    prompt_len = int(inputs["input_ids"].shape[1])
                    torch.cuda.synchronize()
                    ts = time.perf_counter()
                    with torch.inference_mode():
                        gen_out = model.generate(**inputs, generation_config=gen_cfg, output_scores=True, return_dict_in_generate=True)
                    torch.cuda.synchronize()
                    per_s = round((time.perf_counter() - ts) / max(1, len(chunk)), 4)

                    batch_rows = []
                    batch_pf = 0
                    for bi, v in enumerate(chunk):
                        raw_clean = processor.decode(gen_out.sequences[bi, prompt_len:].tolist(), skip_special_tokens=True)
                        parsed = parse_crop7_label(raw_clean)
                        if parsed["parse_status"] == "parse_fail":
                            batch_pf += 1
                        conf = extract_7class_confidence(gen_out.scores[0][bi], first_tok_ids, parsed["pred_label"])
                        batch_rows.append({
                            "call_id": f"q2_r94_{tag}__{v['view_id']}", "arm": f"qwen2_r94_{tag}",
                            "view_id": v["view_id"], "crop_id": v["crop_id"], "view": v["view"],
                            "side_id": v["side_id"], "board_id": v["board_id"],
                            "batch_size": len(chunk), "gpu_s_amortized": per_s, "raw_clean_text": raw_clean,
                            **parsed, **conf,
                        })
                    if bs > 1 and batch_pf > 0:
                        parse_fb += 1
                        bs = 1
                        continue
                    for row in batch_rows:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        existing[row["view_id"]] = row
                    f.flush()
                    idx += len(chunk)
                    if len(existing) % 400 < bs or len(existing) == len(views):
                        tot_s = sum(r["gpu_s_amortized"] for r in existing.values())
                        print(f"[q2_r94_{tag}] {len(existing)}/{len(views)} gpu_s={tot_s:.1f}s bs={bs}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    oom_fb += 1
                    torch.cuda.empty_cache()
                    bs = 2 if bs > 2 else 1
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    all_rows = [existing[v["view_id"]] for v in views]
    tot_gpu_s = round(sum(r["gpu_s_amortized"] for r in all_rows), 3)
    meta = {
        "arm": f"qwen2_r94_{tag}", "load_s": load_s, "total_infer_s": tot_gpu_s,
        "calls": len(all_rows), "effective_batch_size": bs, "oom_fallbacks": oom_fb, "parse_fallbacks": parse_fb,
        "peak_vram_mib": peak_vram, "calls_sha256": sha256_file(out_jsonl),
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    tag_upper = "V4" if tag == "3boards_v4_rot4" else "V6"
    print(f"INFER_Q2_S2_{tag_upper}_3BOARDS_R94_OK calls={len(all_rows)} infer_s={tot_gpu_s}s peak={peak_vram} MiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("s1_sub448", "s2_v4", "s2_v6"), required=True)
    parser.add_argument("--side", default="all", choices=("all", "s2_front", "s3_front", "s4_front"))
    args = parser.parse_args()
    if args.phase == "s1_sub448":
        do_s1_sub448(args.side)
    elif args.phase == "s2_v4":
        do_s2("3boards_v4_rot4", R81_S2_ADAPTER, R81_S2_META, "r94_q2_3boards_s2_v4_rot4_calls.jsonl", "r94_q2_3boards_s2_v4_meta.json")
    else:
        do_s2("3boards_v6_rot4", R91_S2_ADAPTER, R91_S2_META, "r94_q2_3boards_s2_v6_rot4_calls.jsonl", "r94_q2_3boards_s2_v6_meta.json")


if __name__ == "__main__":
    main()
