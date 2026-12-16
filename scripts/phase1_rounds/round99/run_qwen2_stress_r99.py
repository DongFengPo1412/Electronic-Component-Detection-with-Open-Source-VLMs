"""Round 99 Step 2-3: Run Qwen2-VL-2B Multi-Scale Union (R76 T768 + R93 Sub-448 -> R96 Crop7-v7 Rot4)
on FPIC12 (12 windows) and Rob90 (90 degraded tiles), strictly 1 GPU subprocess per phase:
  --phase {fpic12_s1_t768, fpic12_s1_sub448, rob90_s1_t768, rob90_s1_sub448, prep_s2_crops, s2_v7_fpic12, s2_v7_rob90}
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

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dslr_lib_r70 import parse_qwen2_native_output, same_class_nms  # noqa: E402
from prepare_r84_corpora import CROP7_V4_PROMPT, render_redbox_crop_v5  # noqa: E402

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
R76_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen2_s1_600")
R76_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\raw\r76_qwen2_s1_600_train_meta.json")
R93_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\adapters\qwen2_r93_s1_sub448")
R93_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\raw\r93_q2_s1_sub448_train_meta.json")
R96_S2_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round96-20261213\adapters\qwen2_r96_crop7v7")
R96_S2_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round96-20261213\raw\r96_q2_crop7v7_train_meta.json")

R99_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round99-20261213")
INPUTS_DIR = R99_CACHE / "inputs"
RAW_DIR = R99_CACHE / "raw"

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


def _guard_item(item: Dict[str, Any], is_fpic: bool) -> None:
    if is_fpic:
        assert item["family"] not in FORBIDDEN_SEALED_BOARDS
    else:
        assert_not_sealed_board(item["board_id"])


def do_s1(suite: str, scale: str) -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46")
    is_fpic = (suite == "fpic12")
    in_p = INPUTS_DIR / ("r99_fpic12_q2_inputs_only.json" if is_fpic else "r99_rob90_q2_inputs_only.json")
    doc = json.loads(in_p.read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False

    if scale == "t768":
        adapter_dir, meta_in_p = R76_S1_ADAPTER, R76_S1_META
        min_px, max_px = 65536, 451584
        items = doc["t768_cases"]
        key_f = "case_id"
        expected_size = (768, 768)
    else:
        adapter_dir, meta_in_p = R93_S1_ADAPTER, R93_S1_META
        min_px, max_px = 65536, 200704
        items = doc["subtiles"]
        key_f = "sub_id"
        expected_size = (448, 448)

    tr_m = json.loads(meta_in_p.read_text(encoding="utf-8"))
    assert sha256_file(adapter_dir / "adapter_model.safetensors") == tr_m["lora_sha256"]
    assert sha256_file(adapter_dir / "visual_merger_bf16.safetensors") == tr_m["merger_sha256"]

    out_jsonl = RAW_DIR / f"r99_q2_{suite}_s1_{scale}_calls.jsonl"
    meta_out = RAW_DIR / f"r99_q2_{suite}_s1_{scale}_meta.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r[key_f]] = r

    rem = [it for it in items if it[key_f] not in existing]
    load_s, peak_vram = 0.0, 0.0
    if rem:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=min_px, max_pixels=max_px)
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True, device_map={"": "cuda:0"}
        )
        model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
        model.base_model.model.visual.merger.load_state_dict(load_file(str(adapter_dir / "visual_merger_bf16.safetensors")), strict=True)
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
            for it in rem:
                _guard_item(it, is_fpic)
                ip = Path(it["image_path"])
                assert_not_sealed_path(ip)
                assert sha256_file(ip) == it["image_sha256"]
                with Image.open(ip) as im:
                    rgb = im.convert("RGB")
                assert rgb.size == expected_size, f"Expected {expected_size}, got {rgb.size}"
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
                    "call_id": f"q2_r99_{suite}_{scale}__{it[key_f]}",
                    "arm": f"qwen2_r99_{suite}_s1_{scale}",
                    key_f: it[key_f], "case_id": it["case_id"],
                    "gen_tokens": len(toks), "eos_hit": eos_hit, "truncated": trunc,
                    "gpu_s": gpu_s, "raw_special_text": raw_special, "parsed": parsed,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                existing[it[key_f]] = row
                if len(existing) % 45 == 0 or len(existing) == len(items):
                    avg_s = round(sum(r["gpu_s"] for r in existing.values()) / len(existing), 2)
                    print(f"[q2_r99_{suite}_{scale}] {len(existing)}/{len(items)} avg_s={avg_s}s last={len(parsed['items'])}/{gpu_s}s", flush=True)
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    all_rows = [existing[it[key_f]] for it in items]
    meta = {
        "arm": f"qwen2_r99_{suite}_s1_{scale}", "load_s": load_s,
        "total_infer_s": round(sum(r["gpu_s"] for r in all_rows), 3),
        "calls": len(all_rows), "truncations": sum(1 for r in all_rows if r["truncated"]),
        "peak_vram_mib": peak_vram, "calls_sha256": sha256_file(out_jsonl),
    }
    meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"INFER_R99_Q2_{suite.upper()}_S1_{scale.upper()}_OK calls={len(all_rows)} infer_s={meta['total_infer_s']}s trunc={meta['truncations']} peak={peak_vram} MiB", flush=True)


def _read_jsonl_map(p: Path, key_f: str) -> Dict[str, Dict[str, Any]]:
    out = {}
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r[key_f]] = r
    return out


def do_prep_s2_crops() -> None:
    from PIL import Image

    crops_dir = INPUTS_DIR / "s2_rot4_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    counts = {}

    for suite, is_fpic in (("fpic12", True), ("rob90", False)):
        in_p = INPUTS_DIR / ("r99_fpic12_q2_inputs_only.json" if is_fpic else "r99_rob90_q2_inputs_only.json")
        doc = json.loads(in_p.read_text(encoding="utf-8"))
        t768_map = _read_jsonl_map(RAW_DIR / f"r99_q2_{suite}_s1_t768_calls.jsonl", "case_id")
        sub_map = _read_jsonl_map(RAW_DIR / f"r99_q2_{suite}_s1_sub448_calls.jsonl", "sub_id")

        sub_by_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for st in doc["subtiles"]:
            sub_by_case[st["case_id"]].append(st)

        proposals: List[Dict[str, Any]] = []
        rot4_views: List[Dict[str, Any]] = []
        t768_props_by_case: Dict[str, List[Dict[str, Any]]] = {}
        sub_props_by_case: Dict[str, List[Dict[str, Any]]] = {}

        for c in doc["t768_cases"]:
            cid_case = c["case_id"]
            _guard_item(c, is_fpic)
            t_raw = []
            for it in t768_map[cid_case]["parsed"]["items"]:
                nb = it["norm_box"]
                bx = [max(0.0, min(768.0, nb[0] * 0.768)), max(0.0, min(768.0, nb[1] * 0.768)), max(0.0, min(768.0, nb[2] * 0.768)), max(0.0, min(768.0, nb[3] * 0.768))]
                if bx[2] - bx[0] >= 3.0 and bx[3] - bx[1] >= 3.0:
                    t_raw.append({"label": it["label"], "bbox": [round(v, 2) for v in bx], "score": 1.0})
            t_nms = same_class_nms(t_raw, iou_thresh=0.50)
            t768_props_by_case[cid_case] = t_nms

            s_raw = []
            for st in sub_by_case[cid_case]:
                dx, dy = float(st["dx"]), float(st["dy"])
                ox1, oy1, ox2, oy2 = st["own_box"]
                for it in sub_map[st["sub_id"]]["parsed"]["items"]:
                    nb = it["norm_box"]
                    bx = [
                        max(0.0, min(768.0, dx + nb[0] * 0.448)),
                        max(0.0, min(768.0, dy + nb[1] * 0.448)),
                        max(0.0, min(768.0, dx + nb[2] * 0.448)),
                        max(0.0, min(768.0, dy + nb[3] * 0.448)),
                    ]
                    if bx[2] - bx[0] < 3.0 or bx[3] - bx[1] < 3.0:
                        continue
                    cx, cy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
                    in_x = (ox1 <= cx <= ox2) if ox2 >= 768.0 else (ox1 <= cx < ox2)
                    in_y = (oy1 <= cy <= oy2) if oy2 >= 768.0 else (oy1 <= cy < oy2)
                    if in_x and in_y:
                        s_raw.append({"label": it["label"], "bbox": [round(v, 2) for v in bx], "score": 1.0})
            s_nms = same_class_nms(s_raw, iou_thresh=0.50)
            sub_props_by_case[cid_case] = s_nms

            ip = Path(c["image_path"])
            assert_not_sealed_path(ip)
            with Image.open(ip) as im:
                rgb_768 = im.convert("RGB")
                for scale_tag, plist in (("t768", t_nms), ("sub448", s_nms)):
                    for pidx, p in enumerate(plist):
                        crop_id = f"{suite}_{cid_case}_{scale_tag}_p{pidx:04d}"
                        base_meta = {
                            "crop_id": crop_id, "case_id": cid_case, "scale": scale_tag,
                            "orig_label": p["label"], "bbox": p["bbox"],
                            **({k: c[k] for k in ("family", "window_id", "subset", "condition", "board_id") if k in c}),
                        }
                        proposals.append({**base_meta, "score": 1.0})
                        for rot_tag in ("orig", "rot90", "rot180", "rot270"):
                            cp = crops_dir / f"{crop_id}__{rot_tag}.png"
                            if not cp.is_file():
                                render_redbox_crop_v5(
                                    rgb_768, p["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug=rot_tag, box_expand=0.0, box_width=3
                                ).save(cp, format="PNG")
                            rot4_views.append({
                                **base_meta, "view_id": f"{crop_id}__{rot_tag}", "view": rot_tag,
                                "image_path": str(cp), "image_sha256": sha256_file(cp),
                            })

        (RAW_DIR / f"r99_q2_{suite}_s1_reconstructed.json").write_text(
            json.dumps({"t768": t768_props_by_case, "sub448": sub_props_by_case}, indent=2), encoding="utf-8"
        )
        (INPUTS_DIR / f"r99_{suite}_s2_rot4_inputs_only.json").write_text(
            json.dumps({"schema_version": f"r99_{suite}_s2_rot4_v1", "gt_included": False, "proposals": proposals, "views": rot4_views}, indent=2),
            encoding="utf-8",
        )
        counts[suite] = (len(proposals), len(rot4_views))

    print(f"PREP_R99_S2_CROPS_OK fpic12_props={counts['fpic12'][0]} fpic12_views={counts['fpic12'][1]} rob90_props={counts['rob90'][0]} rob90_views={counts['rob90'][1]}", flush=True)


def do_s2(suite: str) -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46")
    is_fpic = (suite == "fpic12")
    tr_m = json.loads(R96_S2_META.read_text(encoding="utf-8"))
    assert sha256_file(R96_S2_ADAPTER / "adapter_model.safetensors") == tr_m["lora_sha256"]
    assert sha256_file(R96_S2_ADAPTER / "visual_merger_bf16.safetensors") == tr_m["merger_sha256"]

    doc = json.loads((INPUTS_DIR / f"r99_{suite}_s2_rot4_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    views = doc["views"]
    out_jsonl = RAW_DIR / f"r99_q2_{suite}_s2_v7_calls.jsonl"
    meta_p = RAW_DIR / f"r99_q2_{suite}_s2_v7_meta.json"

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
        model = PeftModel.from_pretrained(base_model, str(R96_S2_ADAPTER), is_trainable=False)
        model.base_model.model.visual.merger.load_state_dict(load_file(str(R96_S2_ADAPTER / "visual_merger_bf16.safetensors")), strict=True)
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
                        _guard_item(v, is_fpic)
                        ip = Path(v["image_path"])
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
                            "call_id": f"q2_r99_{suite}_s2_v7__{v['view_id']}", "arm": f"qwen2_r99_{suite}_s2_v7",
                            "view_id": v["view_id"], "crop_id": v["crop_id"], "view": v["view"],
                            "case_id": v["case_id"], "scale": v["scale"],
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
                        print(f"[q2_r99_{suite}_s2_v7] {len(existing)}/{len(views)} gpu_s={tot_s:.1f}s bs={bs}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    oom_fb += 1
                    torch.cuda.empty_cache()
                    bs = 2 if bs > 2 else 1
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    all_rows = [existing[v["view_id"]] for v in views]
    tot_gpu_s = round(sum(r["gpu_s_amortized"] for r in all_rows), 3)
    meta = {
        "arm": f"qwen2_r99_{suite}_s2_v7", "load_s": load_s, "total_infer_s": tot_gpu_s,
        "calls": len(all_rows), "effective_batch_size": bs, "oom_fallbacks": oom_fb, "parse_fallbacks": parse_fb,
        "peak_vram_mib": peak_vram, "calls_sha256": sha256_file(out_jsonl),
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"INFER_R99_Q2_{suite.upper()}_S2_V7_OK calls={len(all_rows)} infer_s={tot_gpu_s}s peak={peak_vram} MiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=("fpic12_s1_t768", "fpic12_s1_sub448", "rob90_s1_t768", "rob90_s1_sub448", "prep_s2_crops", "s2_v7_fpic12", "s2_v7_rob90"),
        required=True,
    )
    args = parser.parse_args()
    if args.phase == "fpic12_s1_t768":
        do_s1("fpic12", "t768")
    elif args.phase == "fpic12_s1_sub448":
        do_s1("fpic12", "sub448")
    elif args.phase == "rob90_s1_t768":
        do_s1("rob90", "t768")
    elif args.phase == "rob90_s1_sub448":
        do_s1("rob90", "sub448")
    elif args.phase == "prep_s2_crops":
        do_prep_s2_crops()
    elif args.phase == "s2_v7_fpic12":
        do_s2("fpic12")
    else:
        do_s2("rob90")


if __name__ == "__main__":
    main()
