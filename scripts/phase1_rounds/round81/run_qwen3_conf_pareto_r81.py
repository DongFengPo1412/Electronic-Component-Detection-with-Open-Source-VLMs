"""Qwen3-VL-2B-Instruct Round 81:
Track A: Batched Stage-2 (batch_size=8, left-padded) + 7-class restricted softmax confidence on 608 6-board proposals.
Track B: Stage-1 resolution Pareto (512px & 384px vs 768px) + batched Stage-2 on s4_front (66 tiles) + s20_front (35 tiles).
Each phase runs in its own clean subprocess to isolate GPU VRAM.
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
from collections import defaultdict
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
R80_CALLS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\raw\r80_crop7v4_s101_calls.jsonl")
R80_PROPS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\corpus\r80_6board_608_inputs_only.json")

R81_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round81-20261213")
INPUTS_DIR = R81_CACHE / "inputs"
RAW_DIR = R81_CACHE / "raw"
CROPS_DIR = R81_CACHE / "stage2_crops"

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
RES_PIXELS = {
    "512": 262144,
    "384": 147456,
}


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
    margin_top2 = float(sorted_p[0] - sorted_p[1])
    p_bg = p7["background"]
    p_fg = 1.0 - p_bg
    p_pred = p7.get(pred_label, 0.0)
    p_pred_full = float(probs_full[first_tok_ids[pred_label]]) if pred_label in first_tok_ids else 0.0
    return {
        "p_pred_7": round(p_pred, 6),
        "p_fg_7": round(p_fg, 6),
        "p_bg_7": round(p_bg, 6),
        "p_pred_full": round(p_pred_full, 6),
        "margin_top2": round(margin_top2, 6),
        "probs_7": {k: round(v, 6) for k, v in p7.items()},
    }


def _run_batched_crop7_conf(
    props: List[Dict[str, Any]],
    out_jsonl: Path,
    arm_id: str,
    batch_size: int = 8,
) -> Dict[str, Any]:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    tr_meta = json.loads(R80_TR_META.read_text(encoding="utf-8"))
    assert sha256_file(R80_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 200704, "longest_edge": 200704})
    processor.tokenizer.padding_side = "left"
    first_tok_ids = {lbl: processor.tokenizer.encode(lbl, add_special_tokens=False)[0] for lbl in VALID_7}
    assert len(set(first_tok_ids.values())) == 7, f"Token collision: {first_tok_ids}"

    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    model = PeftModel.from_pretrained(base_model, str(R80_ADAPTER), is_trainable=False).eval()
    load_s = round(time.perf_counter() - t0, 3)

    base_gen = model.generation_config
    gen_cfg = GenerationConfig(
        max_new_tokens=8,
        do_sample=False,
        repetition_penalty=1.0,
        eos_token_id=base_gen.eos_token_id,
        pad_token_id=base_gen.pad_token_id,
        bos_token_id=base_gen.bos_token_id,
    )

    torch.cuda.reset_peak_memory_stats(0)
    tot_gpu_s = 0.0
    rows_out: List[Dict[str, Any]] = []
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
                gen_out = model.generate(
                    **inputs,
                    generation_config=gen_cfg,
                    output_scores=True,
                    return_dict_in_generate=True,
                    use_model_defaults=False,
                )
            torch.cuda.synchronize()
            batch_gpu_s = time.perf_counter() - ts
            tot_gpu_s += batch_gpu_s
            per_item_s = round(batch_gpu_s / max(1, len(chunk)), 4)

            step0_all = gen_out.scores[0]
            for bi, p in enumerate(chunk):
                toks = gen_out.sequences[bi, prompt_len:].tolist()
                raw_clean = processor.decode(toks, skip_special_tokens=True)
                parsed = parse_crop7_label(raw_clean)
                conf = extract_7class_confidence(step0_all[bi], first_tok_ids, parsed["pred_label"])
                row = {
                    "call_id": f"{arm_id}__{p['crop_id']}",
                    "arm": arm_id,
                    "side_id": p["side_id"],
                    "board_id": p["board_id"],
                    "crop_id": p["crop_id"],
                    "batch_size": len(chunk),
                    "gpu_s_amortized": per_item_s,
                    "raw_clean_text": raw_clean,
                    **parsed,
                    **conf,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows_out.append(row)
            f.flush()
            done = min(start + len(chunk), len(props))
            if done % 160 < batch_size or done == len(props):
                print(f"[{arm_id}] {done}/{len(props)} tot_gpu_s={tot_gpu_s:.2f}s last={rows_out[-1]['pred_label']}({rows_out[-1]['p_pred_7']:.3f})", flush=True)

    return {
        "arm": arm_id,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "calls": len(props),
        "ms_per_crop": round((tot_gpu_s * 1000.0) / max(1, len(props)), 2),
        "batch_size": batch_size,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(out_jsonl),
        "rows": rows_out,
    }


def do_batch_conf_608() -> None:
    out_jsonl = RAW_DIR / "r81_q3_608_batch8_conf_calls.jsonl"
    meta_p = RAW_DIR / "r81_q3_608_batch8_conf_meta.json"
    if meta_p.is_file() and out_jsonl.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if m.get("calls") == 608 and sha256_file(out_jsonl) == m.get("calls_sha256"):
            print("[batch_conf_608] Already completed & SHA-verified, skipping.", flush=True)
            return

    ev_doc = json.loads(R80_PROPS.read_text(encoding="utf-8"))
    assert ev_doc.get("gt_included") is False
    props = ev_doc["proposals"]
    assert len(props) == 608

    res = _run_batched_crop7_conf(props, out_jsonl, "qwen3_r81_crop7v4_b8", batch_size=8)
    rows_out = res.pop("rows")

    # Compare vs R80 batch=1 calls
    r80_b1 = {c["crop_id"]: c for c in (json.loads(ln) for ln in R80_CALLS.read_text(encoding="utf-8").splitlines() if ln.strip())}
    matches = 0
    mismatches = []
    for r in rows_out:
        b1_lbl = r80_b1[r["crop_id"]]["pred_label"]
        if r["pred_label"] == b1_lbl:
            matches += 1
        else:
            mismatches.append({"crop_id": r["crop_id"], "b1": b1_lbl, "b8": r["pred_label"], "p_b8": r["p_pred_7"]})

    r80_b1_s = 599.566
    res["exact_match_vs_b1"] = matches
    res["exact_match_rate_vs_b1"] = round(matches / 608.0, 4)
    res["mismatches_vs_b1"] = mismatches[:30]
    res["mismatch_count_vs_b1"] = len(mismatches)
    res["r80_batch1_infer_s"] = r80_b1_s
    res["speedup_vs_r80_b1"] = round(r80_b1_s / max(0.001, res["total_infer_s"]), 2)
    res["gt_read_during_inference"] = False

    meta_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"BATCH_CONF_608_OK infer_s={res['total_infer_s']}s speedup={res['speedup_vs_r80_b1']}x match_vs_b1={matches}/608 ({res['exact_match_rate_vs_b1']:.4f})", flush=True)


def do_pareto_s1(res_tag: str) -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    s1_meta_p = RAW_DIR / f"r81_pareto_{res_tag}_s1_meta.json"
    s2_in_p = INPUTS_DIR / f"r81_pareto_{res_tag}_s2_inputs_only.json"
    s1_jsonl = RAW_DIR / f"r81_pareto_{res_tag}_s1_calls.jsonl"
    if s1_meta_p.is_file() and s2_in_p.is_file() and s1_jsonl.is_file():
        m = json.loads(s1_meta_p.read_text(encoding="utf-8"))
        if m.get("calls") == 101 and sha256_file(s1_jsonl) == m.get("calls_sha256"):
            print(f"[pareto_{res_tag}_s1] Already completed & SHA-verified, skipping.", flush=True)
            return

    tr_meta = json.loads(R75_META.read_text(encoding="utf-8"))
    assert sha256_file(R75_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    doc = json.loads((INPUTS_DIR / "r81_pareto_s4_s20_101_inputs_only.json").read_text(encoding="utf-8"))
    assert doc.get("gt_included") is False
    tiles = doc["tiles"]
    assert len(tiles) == 101

    longest_edge = RES_PIXELS[res_tag]
    existing: Dict[str, Dict[str, Any]] = {}
    if s1_jsonl.is_file():
        for ln in s1_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                existing[row["call_id"]] = row

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": longest_edge})
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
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
    mode = "a" if existing else "w"
    with s1_jsonl.open(mode, encoding="utf-8") as f:
        for i, t in enumerate(tiles):
            cid = f"pareto_{res_tag}_s1__{t['side_id']}_T{t['tile_index']:03d}"
            if cid in existing:
                continue
            ip = Path(t["image_path"])
            assert_not_sealed_board(t["board_id"])
            assert_not_sealed_path(ip)
            assert sha256_file(ip) == t["image_sha256"]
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
            toks = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
            eos_hit = bool(toks and toks[-1] in eos_set)
            trunc = bool((not eos_hit) and len(toks) >= 768)
            raw_clean = processor.decode(toks, skip_special_tokens=True)
            parsed = parse_qwen3_json_output(raw_clean, stopped_cleanly=eos_hit)
            row = {
                "call_id": cid,
                "arm": f"qwen3_r81_pareto{res_tag}",
                "res_tag": res_tag,
                "side_id": t["side_id"],
                "board_id": t["board_id"],
                "tile_index": int(t["tile_index"]),
                "gen_tokens": len(toks),
                "eos_hit": eos_hit,
                "truncated": trunc,
                "gpu_s": gpu_s,
                "raw_clean_text": raw_clean,
                "parsed": parsed,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            existing[cid] = row
            if (i + 1) % 25 == 0 or i + 1 == len(tiles):
                print(f"[pareto_{res_tag}_s1] {i + 1}/101 {t['side_id']} T{t['tile_index']:03d} n={len(parsed['items'])} {gpu_s}s", flush=True)

    # Reconstruct board proposals per side & render 448px ctx18 crops
    all_rows = [existing[f"pareto_{res_tag}_s1__{t['side_id']}_T{t['tile_index']:03d}"] for t in tiles]
    tot_gpu_s = sum(r["gpu_s"] for r in all_rows)
    trunc_count = sum(1 for r in all_rows if r["truncated"])
    s2_props: List[Dict[str, Any]] = []
    recon_counts: Dict[str, Any] = {}
    side_gpu_s: Dict[str, float] = {}

    for sid in ("s4_front", "s20_front"):
        side_tiles = [t for t in tiles if t["side_id"] == sid]
        side_rows = {r["tile_index"]: r["parsed"]["items"] for r in all_rows if r["side_id"] == sid}
        side_gpu_s[sid] = round(sum(r["gpu_s"] for r in all_rows if r["side_id"] == sid), 3)
        specs = [TileSpec(**t["tile_spec"]) for t in side_tiles]
        recon = reconstruct_board_from_tile_preds(specs, side_rows, iou_thresh=0.50)
        recon_counts[sid] = recon["counts"]

        out_dir = CROPS_DIR / f"pareto_{res_tag}" / sid
        out_dir.mkdir(parents=True, exist_ok=True)
        tif_p = Path(side_tiles[0]["tif_path"])
        assert_not_sealed_path(tif_p)
        with Image.open(tif_p) as im:
            board_rgb = im.convert("RGB")
            for idx, box in enumerate(recon["post_nms_boxes"]):
                cid = f"pareto{res_tag}_{sid}_p{idx:04d}"
                cp = out_dir / f"{cid}.png"
                crop = render_redbox_crop_aug(board_rgb, box["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug="orig")
                crop.save(cp, format="PNG")
                s2_props.append(
                    {
                        "crop_id": cid,
                        "side_id": sid,
                        "board_id": sid.split("_")[0],
                        "orig_label": box["label"],
                        "bbox": box["bbox"],
                        "score": box["score"],
                        "image_path": str(cp),
                        "image_sha256": sha256_file(cp),
                    }
                )

    s2_in_p.write_text(
        json.dumps({"schema_version": f"r81_pareto_{res_tag}_s2_v1", "gt_included": False, "total": len(s2_props), "proposals": s2_props}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    meta = {
        "arm": f"qwen3_r81_pareto{res_tag}_s1",
        "res_tag": res_tag,
        "longest_edge": longest_edge,
        "load_s": load_s,
        "total_infer_s": round(tot_gpu_s, 3),
        "side_gpu_s": side_gpu_s,
        "calls": len(all_rows),
        "truncated_calls": trunc_count,
        "reconstructed_counts": recon_counts,
        "total_stage2_proposals": len(s2_props),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
        "calls_sha256": sha256_file(s1_jsonl),
        "gt_read_during_inference": False,
    }
    s1_meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PARETO_{res_tag}_S1_OK tiles=101 props={len(s2_props)} infer_s={meta['total_infer_s']}s peak={meta['peak_vram_mib']} MiB", flush=True)


def do_pareto_s2(res_tag: str) -> None:
    s2_jsonl = RAW_DIR / f"r81_pareto_{res_tag}_s2_calls.jsonl"
    meta_p = RAW_DIR / f"r81_pareto_{res_tag}_s2_meta.json"
    if meta_p.is_file() and s2_jsonl.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if sha256_file(s2_jsonl) == m.get("calls_sha256"):
            print(f"[pareto_{res_tag}_s2] Already completed & SHA-verified, skipping.", flush=True)
            return

    s2_doc = json.loads((INPUTS_DIR / f"r81_pareto_{res_tag}_s2_inputs_only.json").read_text(encoding="utf-8"))
    assert s2_doc.get("gt_included") is False
    props = s2_doc["proposals"]
    if not props:
        s2_jsonl.write_text("", encoding="utf-8")
        meta = {"arm": f"qwen3_r81_pareto{res_tag}", "total_infer_s": 0.0, "calls": 0, "peak_vram_mib": 0.0, "calls_sha256": sha256_file(s2_jsonl)}
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return

    res = _run_batched_crop7_conf(props, s2_jsonl, f"qwen3_r81_pareto{res_tag}", batch_size=8)
    rows_out = res.pop("rows")
    by_side_s: Dict[str, float] = defaultdict(float)
    for r in rows_out:
        by_side_s[r["side_id"]] += r["gpu_s_amortized"]
    res["side_gpu_s"] = {k: round(v, 3) for k, v in by_side_s.items()}
    res["gt_read_during_inference"] = False
    meta_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PARETO_{res_tag}_S2_OK calls={len(props)} infer_s={res['total_infer_s']}s peak={res['peak_vram_mib']} MiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=("batch_conf_608", "pareto_512_s1", "pareto_512_s2", "pareto_384_s1", "pareto_384_s2", "all"),
        default="all",
    )
    args = parser.parse_args()
    if args.phase == "all":
        for ph in ("batch_conf_608", "pareto_512_s1", "pareto_512_s2", "pareto_384_s1", "pareto_384_s2"):
            print(f"=== Subprocess R81 Qwen3 [{ph}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
        print("QWEN3_CONF_PARETO_R81_OK", flush=True)
    elif args.phase == "batch_conf_608":
        do_batch_conf_608()
    elif args.phase == "pareto_512_s1":
        do_pareto_s1("512")
    elif args.phase == "pareto_512_s2":
        do_pareto_s2("512")
    elif args.phase == "pareto_384_s1":
        do_pareto_s1("384")
    elif args.phase == "pareto_384_s2":
        do_pareto_s2("384")


if __name__ == "__main__":
    main()
