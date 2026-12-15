"""Qwen3-VL-2B-Instruct Round 83 Track A:
Full 5-Fresh-Board (s1, s2, s3, s4, s30; 471 tiles) Validation of Quantization-Matched
NF4-LLM + Unquantized BF16-Vision Stage-1 (batch_size=4, 768px) + Stage-2 Crop7-v4 (batch_size=8, confidence).
Per-board resumable checkpoints + isolated subprocess per phase.
"""
from __future__ import annotations

import argparse
import gc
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

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dslr_lib_r70 import TileSpec, parse_qwen3_json_output, reconstruct_board_from_tile_preds  # noqa: E402
from prepare_r76_corpora import render_redbox_crop_aug  # noqa: E402

QWEN3_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\models\Qwen--Qwen3-VL-2B-Instruct\89644892e4d85e24eaac8bacfd4f463576704203"
R75_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\qwen3_s1_600")
R75_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\raw\r75_qwen3_s1_600_train_meta.json")
R80_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\adapters\qwen3_crop7_v4_s101")
R80_TR_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\raw\r80_crop7v4_s101_train_meta.json")
R77_5B_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round77-20261213\inputs\r77_5board_t768_inputs_only.json")

R83_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round83-20261213")
INPUTS_DIR = R83_CACHE / "inputs"
RAW_DIR = R83_CACHE / "raw"
CROPS_DIR = R83_CACHE / "stage2_crops" / "nf4_b4"

VALID_7 = ("capacitor", "resistor", "inductor", "diode", "transistor", "ic", "background")
COMPACT_T768_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    "Output a single-line compact JSON array with NO markdown fences and NO whitespace indentation: "
    '[{"bbox_2d":[x1,y1,x2,y2],"label":"class_name"}] with integer coordinates in [0,1000], or [] if none.'
)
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


def _trim_at_first_eos(toks: List[int], eos_set: set, max_new: int) -> tuple[List[int], bool, bool]:
    for idx, tid in enumerate(toks):
        if tid in eos_set:
            return toks[: idx + 1], True, False
    return toks, False, len(toks) >= max_new


def do_s1_5board() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    meta_p = RAW_DIR / "r83_5board_nf4b4_s1_meta.json"
    combined_s2_p = INPUTS_DIR / "r83_5board_nf4b4_s2_inputs_only.json"
    if meta_p.is_file() and combined_s2_p.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if m.get("total_tiles") == 471:
            print("[r83_s1_5board] Already completed, skipping.", flush=True)
            return

    tr_meta = json.loads(R75_META.read_text(encoding="utf-8"))
    assert sha256_file(R75_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    doc = json.loads(R77_5B_IN.read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False and doc["total_tiles"] == 471

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
    processor.tokenizer.padding_side = "left"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["visual", "lm_head"],
    )
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        quantization_config=bnb_cfg,
        device_map={"": "cuda:0"},
    )
    assert not any("4bit" in type(m).__name__.lower() for n, m in base_model.named_modules() if "visual" in n), "Visual tower must stay unquantized BF16"
    model = PeftModel.from_pretrained(base_model, str(R75_ADAPTER), is_trainable=False).eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    eos_raw = base_gen.eos_token_id
    eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
    gen_cfg = GenerationConfig(
        max_new_tokens=768,
        do_sample=False,
        repetition_penalty=1.0,
        eos_token_id=eos_raw,
        pad_token_id=base_gen.pad_token_id,
        bos_token_id=base_gen.bos_token_id,
    )

    torch.cuda.reset_peak_memory_stats(0)
    all_s2_proposals: List[Dict[str, Any]] = []
    per_board_meta: Dict[str, Any] = {}
    tot_oom = 0
    tot_infer_s = 0.0

    def _run_chunk(sid: str, bid: str, sub_tiles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        texts, rgbs = [], []
        for t in sub_tiles:
            ip = Path(t["image_path"])
            assert_not_sealed_board(bid)
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == t["image_sha256"]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": COMPACT_T768_PROMPT}]}]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            rgbs.append(rgb)
        inputs = processor(text=texts, images=rgbs, padding=True, return_tensors="pt").to("cuda:0")
        prompt_len = int(inputs["input_ids"].shape[1])
        torch.cuda.synchronize()
        ts = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(**inputs, generation_config=gen_cfg, use_model_defaults=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - ts
        per_s = round(elapsed / max(1, len(sub_tiles)), 3)
        out_rows = []
        for bi, t in enumerate(sub_tiles):
            raw_toks = out_ids[bi, prompt_len:].tolist()
            toks, eos_hit, trunc = _trim_at_first_eos(raw_toks, eos_set, 768)
            raw_clean = processor.decode(toks, skip_special_tokens=True)
            parsed = parse_qwen3_json_output(raw_clean, stopped_cleanly=eos_hit)
            tidx = int(t["tile_index"])
            out_rows.append(
                {
                    "call_id": f"r83_nf4b4_s1__{sid}_T{tidx:03d}",
                    "arm": "qwen3_r83_nf4llm_bf16vis_b4_b8",
                    "side_id": sid,
                    "board_id": bid,
                    "tile_index": tidx,
                    "batch_size": len(sub_tiles),
                    "gen_tokens": len(toks),
                    "eos_hit": eos_hit,
                    "truncated": trunc,
                    "gpu_s_amortized": per_s,
                    "batch_wall_s": round(elapsed, 3) if bi == 0 else 0.0,
                    "raw_clean_text": raw_clean,
                    "parsed": parsed,
                }
            )
        return out_rows

    for b in doc["boards"]:
        sid = b["side_id"]
        bid = b["board_id"]
        tiles = b["tiles"]
        assert_not_sealed_board(bid)
        b_calls_p = RAW_DIR / f"r83_nf4b4_s1_{sid}_calls.jsonl"
        b_props_p = RAW_DIR / f"r83_nf4b4_s1_{sid}_proposals.json"
        b_s2_p = RAW_DIR / f"r83_nf4b4_s2_inputs_{sid}.json"
        b_meta_p = RAW_DIR / f"r83_nf4b4_s1_{sid}_meta.json"

        if b_calls_p.is_file() and b_s2_p.is_file() and b_meta_p.is_file():
            existing_lines = [ln for ln in b_calls_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(existing_lines) == len(tiles):
                bm = json.loads(b_meta_p.read_text(encoding="utf-8"))
                b_s2_items = json.loads(b_s2_p.read_text(encoding="utf-8"))
                all_s2_proposals.extend(b_s2_items)
                per_board_meta[sid] = bm
                tot_infer_s += bm["infer_s"]
                tot_oom += bm.get("oom_fallbacks", 0)
                print(f"[r83_s1] {sid}: resumed ({len(tiles)} tiles, {len(b_s2_items)} props, {bm['infer_s']}s)", flush=True)
                continue

        b_rows: List[Dict[str, Any]] = []
        b_wall_s = 0.0
        b_oom = 0
        for start in range(0, len(tiles), 4):
            chunk = tiles[start : start + 4]
            try:
                sub_rows = _run_chunk(sid, bid, chunk)
                b_rows.extend(sub_rows)
                b_wall_s += sum(r["batch_wall_s"] for r in sub_rows)
            except torch.cuda.OutOfMemoryError:
                b_oom += 1
                tot_oom += 1
                torch.cuda.empty_cache()
                for j in range(0, len(chunk), 2):
                    sub2 = chunk[j : j + 2]
                    try:
                        sub_rows = _run_chunk(sid, bid, sub2)
                        b_rows.extend(sub_rows)
                        b_wall_s += sum(r["batch_wall_s"] for r in sub_rows)
                    except torch.cuda.OutOfMemoryError:
                        b_oom += 1
                        tot_oom += 1
                        torch.cuda.empty_cache()
                        for one in sub2:
                            sub_rows = _run_chunk(sid, bid, [one])
                            b_rows.extend(sub_rows)
                            b_wall_s += sum(r["batch_wall_s"] for r in sub_rows)
            done = min(start + len(chunk), len(tiles))
            if done % 24 < 4 or done == len(tiles):
                print(f"[r83_s1] {sid} {done}/{len(tiles)} wall={b_wall_s:.1f}s", flush=True)

        with b_calls_p.open("w", encoding="utf-8") as f:
            for r in b_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        tile_specs = [TileSpec(**t["tile_spec"]) for t in tiles]
        tile_parsed = {r["tile_index"]: r["parsed"]["items"] for r in b_rows}
        recon = reconstruct_board_from_tile_preds(tile_specs, tile_parsed, iou_thresh=0.50)
        b_props_p.write_text(json.dumps(recon, indent=2), encoding="utf-8")

        out_dir = CROPS_DIR / sid
        out_dir.mkdir(parents=True, exist_ok=True)
        b_s2_items: List[Dict[str, Any]] = []
        tif_p = Path(b["tif_path"])
        assert_not_sealed_path(tif_p)
        with Image.open(tif_p) as im:
            board_rgb = im.convert("RGB")
            for idx, box in enumerate(recon["post_nms_boxes"]):
                cid = f"{sid}_nf4b4_p{idx:04d}"
                cp = out_dir / f"{cid}.png"
                render_redbox_crop_aug(board_rgb, box["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug="orig").save(cp, format="PNG")
                b_s2_items.append(
                    {
                        "crop_id": cid,
                        "side_id": sid,
                        "board_id": bid,
                        "orig_label": box["label"],
                        "bbox": box["bbox"],
                        "score": box["score"],
                        "image_path": str(cp),
                        "image_sha256": sha256_file(cp),
                    }
                )
        b_s2_p.write_text(json.dumps(b_s2_items, indent=2, ensure_ascii=False), encoding="utf-8")
        bm = {
            "side_id": sid,
            "tiles": len(tiles),
            "infer_s": round(b_wall_s, 3),
            "truncated_calls": sum(1 for r in b_rows if r["truncated"]),
            "oom_fallbacks": b_oom,
            "reconstructed_counts": recon["counts"],
            "post_nms": len(b_s2_items),
            "calls_sha256": sha256_file(b_calls_p),
        }
        b_meta_p.write_text(json.dumps(bm, indent=2), encoding="utf-8")
        per_board_meta[sid] = bm
        all_s2_proposals.extend(b_s2_items)
        tot_infer_s += bm["infer_s"]
        print(f"[r83_s1] {sid} DONE tiles={len(tiles)} props={len(b_s2_items)} wall={bm['infer_s']}s", flush=True)

    combined_s2_p.write_text(
        json.dumps({"schema_version": "r83_5b_s2_inputs_v1", "gt_included": False, "total": len(all_s2_proposals), "proposals": all_s2_proposals}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    meta = {
        "arm": "qwen3_r83_nf4llm_bf16vis_b4_b8_s1",
        "load_s": load_s,
        "total_tiles": 471,
        "total_infer_s": round(tot_infer_s, 3),
        "oom_fallbacks": tot_oom,
        "total_stage2_proposals": len(all_s2_proposals),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "per_board": per_board_meta,
        "gt_read_during_inference": False,
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"R83_5B_S1_OK tiles=471 props={len(all_s2_proposals)} infer_s={meta['total_infer_s']}s peak={meta['peak_vram_mib']} MiB", flush=True)


def do_s2_5board() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    out_jsonl = RAW_DIR / "r83_5board_nf4b4_s2_calls.jsonl"
    meta_p = RAW_DIR / "r83_5board_nf4b4_s2_meta.json"
    if meta_p.is_file() and out_jsonl.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if sha256_file(out_jsonl) == m.get("calls_sha256"):
            print("[r83_s2_5board] Already completed, skipping.", flush=True)
            return

    tr_meta = json.loads(R80_TR_META.read_text(encoding="utf-8"))
    assert sha256_file(R80_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    doc = json.loads((INPUTS_DIR / "r83_5board_nf4b4_s2_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    props = doc["proposals"]

    gc.collect()
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 200704, "longest_edge": 200704})
    processor.tokenizer.padding_side = "left"
    first_tok_ids = {lbl: processor.tokenizer.encode(lbl, add_special_tokens=False)[0] for lbl in VALID_7}
    assert len(set(first_tok_ids.values())) == 7

    base_model = None
    for attempt in range(2):
        try:
            base_model = AutoModelForImageTextToText.from_pretrained(
                QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True, device_map={"": "cuda:0"}
            )
            break
        except OSError:
            gc.collect()
            if attempt == 1:
                raise
            time.sleep(2.0)

    model = PeftModel.from_pretrained(base_model, str(R80_ADAPTER), is_trainable=False).eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    gen_cfg = GenerationConfig(
        max_new_tokens=8, do_sample=False, repetition_penalty=1.0,
        eos_token_id=base_gen.eos_token_id, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
    )

    torch.cuda.reset_peak_memory_stats(0)
    batch_size = 8
    tot_gpu_s = 0.0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for start in range(0, len(props), batch_size):
            chunk = props[start : start + batch_size]
            texts, rgbs = [], []
            for p in chunk:
                ip = Path(p["image_path"])
                assert_not_sealed_board(p["board_id"])
                assert_not_sealed_path(ip)
                assert sha256_file(ip) == p["image_sha256"]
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
                gen_out = model.generate(**inputs, generation_config=gen_cfg, output_scores=True, return_dict_in_generate=True, use_model_defaults=False)
            torch.cuda.synchronize()
            bs_s = time.perf_counter() - ts
            tot_gpu_s += bs_s
            per_s = round(bs_s / max(1, len(chunk)), 4)
            step0_all = gen_out.scores[0]
            for bi, p in enumerate(chunk):
                toks = gen_out.sequences[bi, prompt_len:].tolist()
                raw_clean = processor.decode(toks, skip_special_tokens=True)
                parsed = parse_crop7_label(raw_clean)
                conf = extract_7class_confidence(step0_all[bi], first_tok_ids, parsed["pred_label"])
                f.write(
                    json.dumps(
                        {
                            "call_id": f"r83_nf4b4_s2__{p['crop_id']}",
                            "arm": "qwen3_r83_nf4llm_bf16vis_b4_b8",
                            "side_id": p["side_id"],
                            "board_id": p["board_id"],
                            "crop_id": p["crop_id"],
                            "batch_size": len(chunk),
                            "gpu_s_amortized": per_s,
                            "raw_clean_text": raw_clean,
                            **parsed,
                            **conf,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f.flush()
            done = min(start + len(chunk), len(props))
            if done % 160 < batch_size or done == len(props):
                print(f"[r83_s2] {done}/{len(props)} tot_gpu_s={tot_gpu_s:.2f}s", flush=True)

    meta = {
        "arm": "qwen3_r83_nf4llm_bf16vis_b4_b8",
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(props),
        "batch_size": batch_size,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
        "gt_read_during_inference": False,
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"R83_5B_S2_OK calls={len(props)} infer_s={meta['total_infer_s']}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("s1_5board", "s2_5board", "all"), default="all")
    args = parser.parse_args()
    if args.phase == "all":
        for ph in ("s1_5board", "s2_5board"):
            print(f"=== Subprocess R83 Qwen3 [{ph}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
        print("QWEN3_5BOARD_NF4B4_R83_OK", flush=True)
    elif args.phase == "s1_5board":
        do_s1_5board()
    else:
        do_s2_5board()


if __name__ == "__main__":
    main()
