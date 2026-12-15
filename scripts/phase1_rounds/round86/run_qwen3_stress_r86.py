"""Qwen3-VL-2B-Instruct Round 86 Stress Verification:
Unified final candidate (NF4-LLM+BF16-Vis S1-b4 + Crop7-v4 Rot4-TTA) across:
1. R79 Mobile Degradation Robustness (90 images, 5 conditions)
2. Cross-Domain FPIC12 (12 windows, 189 GT)
3. Direct 2-Stage NL Re-Inference (60 queries) Stage-2 verification
Each GPU phase runs in its own clean isolated subprocess. Resumable checkpoints.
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
R84_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round84-20261213\scripts")
for p in (OVERLAY, R68_SCRIPTS, R70_SCRIPTS, R84_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dslr_lib_r70 import parse_qwen3_json_output, same_class_nms  # noqa: E402
from prepare_r84_corpora import render_redbox_crop_v5  # noqa: E402

QWEN3_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\models\Qwen--Qwen3-VL-2B-Instruct\89644892e4d85e24eaac8bacfd4f463576704203"
R75_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\qwen3_s1_600")
R75_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\raw\r75_qwen3_s1_600_train_meta.json")
R80_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\adapters\qwen3_crop7_v4_s101")
R80_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round80-20261213\raw\r80_crop7v4_s101_train_meta.json")

R79_ROB_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round79-20261213\inputs\r79_robust_90_inputs_only.json")
R82_FPIC_IN = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round82-20261213\inputs\r82_fpic12_inputs_only.json")

R86_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round86-20261213")
INPUTS_DIR = R86_CACHE / "inputs"
RAW_DIR = R86_CACHE / "raw"
CROPS_DIR = R86_CACHE / "stage2_crops"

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


def do_s1_rob90_fpic12() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    rob_s1_p = RAW_DIR / "r86_rob90_s1_calls.jsonl"
    fpic_s1_p = RAW_DIR / "r86_fpic12_s1_calls.jsonl"
    rob_s2_in = INPUTS_DIR / "r86_rob90_rot4_inputs_only.json"
    fpic_s2_in = INPUTS_DIR / "r86_fpic12_rot4_inputs_only.json"
    s1_meta_p = RAW_DIR / "r86_s1_rob90_fpic12_meta.json"
    if s1_meta_p.is_file() and rob_s2_in.is_file() and fpic_s2_in.is_file():
        m = json.loads(s1_meta_p.read_text(encoding="utf-8"))
        if sha256_file(rob_s1_p) == m.get("rob_s1_sha256") and sha256_file(fpic_s1_p) == m.get("fpic_s1_sha256"):
            print("[s1_rob90_fpic12] Already completed & SHA-verified, skipping.", flush=True)
            return

    tr_meta = json.loads(R75_META.read_text(encoding="utf-8"))
    assert sha256_file(R75_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]

    rob_cases = json.loads(R79_ROB_IN.read_text(encoding="utf-8"))["cases"]
    fpic_wins = json.loads(R82_FPIC_IN.read_text(encoding="utf-8"))["windows"]

    def _load_existing(p: Path) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    out[r["case_id"]] = r
        return out

    rob_existing = _load_existing(rob_s1_p)
    fpic_existing = _load_existing(fpic_s1_p)

    need_gpu = (len(rob_existing) < len(rob_cases)) or (len(fpic_existing) < len(fpic_wins))
    load_s, peak_vram, oom_fb = 0.0, 0.0, 0
    if need_gpu:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN3_DIR, local_files_only=True, size={"shortest_edge": 65536, "longest_edge": 589824})
        processor.tokenizer.padding_side = "left"
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"],
        )
        base_model = AutoModelForImageTextToText.from_pretrained(
            QWEN3_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            quantization_config=bnb_cfg, device_map={"": "cuda:0"},
        )
        assert not any("4bit" in type(m).__name__.lower() for n, m in base_model.named_modules() if "visual" in n)
        model = PeftModel.from_pretrained(base_model, str(R75_ADAPTER), is_trainable=False).eval()
        load_s = round(time.perf_counter() - t0, 3)

        base_gen = model.generation_config
        eos_raw = base_gen.eos_token_id
        eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
        gen_cfg = GenerationConfig(
            max_new_tokens=768, do_sample=False, repetition_penalty=1.0,
            eos_token_id=eos_raw, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )
        torch.cuda.reset_peak_memory_stats(0)

        def _run_suite(items: List[Dict[str, Any]], out_p: Path, existing: Dict[str, Dict[str, Any]], arm_tag: str, is_fpic: bool) -> None:
            nonlocal oom_fb
            rem = [x for x in items if x["case_id"] not in existing]
            bs = 4
            idx = 0
            mode = "a" if existing else "w"
            with out_p.open(mode, encoding="utf-8") as f:
                while idx < len(rem):
                    chunk = rem[idx : idx + bs]
                    try:
                        texts, rgbs = [], []
                        for it in chunk:
                            if is_fpic:
                                assert it["family"] not in FORBIDDEN_SEALED_BOARDS
                            else:
                                assert_not_sealed_board(it["board_id"])
                            ip = Path(it["image_path"])
                            assert_not_sealed_path(ip)
                            assert sha256_file(ip) == it["image_sha256"]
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
                        per_s = round(elapsed / max(1, len(chunk)), 3)
                        for bi, it in enumerate(chunk):
                            toks, eos_hit, trunc = _trim_at_first_eos(out_ids[bi, prompt_len:].tolist(), eos_set, 768)
                            raw_clean = processor.decode(toks, skip_special_tokens=True)
                            parsed = parse_qwen3_json_output(raw_clean, stopped_cleanly=eos_hit)
                            row = {
                                "call_id": f"{arm_tag}_s1__{it['case_id']}",
                                "arm": arm_tag,
                                "case_id": it["case_id"],
                                "batch_size": len(chunk),
                                "gen_tokens": len(toks),
                                "eos_hit": eos_hit,
                                "truncated": trunc,
                                "gpu_s_amortized": per_s,
                                "raw_clean_text": raw_clean,
                                "parsed": parsed,
                            }
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            existing[it["case_id"]] = row
                        f.flush()
                        idx += len(chunk)
                        if len(existing) % 24 < bs or len(existing) == len(items):
                            tot_s = sum(r["gpu_s_amortized"] for r in existing.values())
                            print(f"[{arm_tag}_s1] {len(existing)}/{len(items)} gpu_s={tot_s:.1f}s bs={bs}", flush=True)
                    except torch.cuda.OutOfMemoryError:
                        oom_fb += 1
                        torch.cuda.empty_cache()
                        if bs > 2:
                            bs = 2
                        elif bs > 1:
                            bs = 1
                        else:
                            raise

        _run_suite(rob_cases, rob_s1_p, rob_existing, "qwen3_r86_rob_nf4", False)
        _run_suite(fpic_wins, fpic_s1_p, fpic_existing, "qwen3_r86_fpic12_nf4", True)
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    # Render 4-view 448px ctx=1.8 crops for both rob90 and fpic12
    def _build_rot4_crops(items: List[Dict[str, Any]], calls_map: Dict[str, Dict[str, Any]], crop_sub: str, id_prefix: str, out_json: Path, is_fpic: bool) -> int:
        out_dir = CROPS_DIR / crop_sub
        out_dir.mkdir(parents=True, exist_ok=True)
        props, views = [], []
        for it in items:
            cid_case = it["case_id"]
            vw = 768.0 if is_fpic else float(it.get("valid_w", 768))
            vh = 768.0 if is_fpic else float(it.get("valid_h", 768))
            mapped = []
            for box in calls_map[cid_case]["parsed"]["items"]:
                nx1, ny1, nx2, ny2 = [max(0.0, min(1000.0, float(v))) for v in box["norm_box"]]
                px1, py1, px2, py2 = round(nx1 * vw / 1000.0, 2), round(ny1 * vh / 1000.0, 2), round(nx2 * vw / 1000.0, 2), round(ny2 * vh / 1000.0, 2)
                if px2 > px1 + 1.0 and py2 > py1 + 1.0:
                    mapped.append({"label": box["label"], "bbox": [px1, py1, px2, py2], "score": 1.0})
            post_nms = same_class_nms(mapped, iou_thresh=0.50)
            if not post_nms:
                continue
            with Image.open(it["image_path"]) as im:
                rgb = im.convert("RGB")
                for bi, b in enumerate(post_nms):
                    cid = f"{id_prefix}_{cid_case}_p{bi:03d}"
                    bid = it["family"] if is_fpic else it["board_id"]
                    props.append({"crop_id": cid, "case_id": cid_case, "board_id": bid, "orig_label": b["label"], "bbox": b["bbox"], "score": b["score"]})
                    for vtag in ("orig", "rot90", "rot180", "rot270"):
                        cp = out_dir / f"{cid}__{vtag}.png"
                        if not cp.is_file():
                            render_redbox_crop_v5(rgb, b["bbox"], out_size=448, context_scale=1.8, min_side=96.0, aug=vtag, box_expand=0.0, box_width=3).save(cp, format="PNG")
                        views.append({"view_id": f"{cid}__{vtag}", "crop_id": cid, "view": vtag, "case_id": cid_case, "board_id": bid, "orig_label": b["label"], "bbox": b["bbox"], "image_path": str(cp), "image_sha256": sha256_file(cp)})
        out_json.write_text(json.dumps({"gt_included": False, "proposals_count": len(props), "views_count": len(views), "proposals": props, "views": views}, indent=2), encoding="utf-8")
        return len(props)

    n_rob_p = _build_rot4_crops(rob_cases, rob_existing, "rob90_rot4", "rob86", rob_s2_in, False)
    n_fpic_p = _build_rot4_crops(fpic_wins, fpic_existing, "fpic12_rot4", "fpic86", fpic_s2_in, True)

    rob_gpu_s = round(sum(rob_existing[x["case_id"]]["gpu_s_amortized"] for x in rob_cases), 3)
    fpic_gpu_s = round(sum(fpic_existing[x["case_id"]]["gpu_s_amortized"] for x in fpic_wins), 3)
    meta = {
        "load_s": load_s, "rob_infer_s": rob_gpu_s, "fpic_infer_s": fpic_gpu_s,
        "rob_props": n_rob_p, "fpic_props": n_fpic_p, "oom_fallbacks": oom_fb, "peak_vram_mib": peak_vram,
        "rob_s1_sha256": sha256_file(rob_s1_p), "fpic_s1_sha256": sha256_file(fpic_s1_p), "gt_read_during_inference": False,
    }
    s1_meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"R86_S1_OK rob_s={rob_gpu_s}s(props={n_rob_p}) fpic_s={fpic_gpu_s}s(props={n_fpic_p}) peak={peak_vram} MiB", flush=True)


def do_s2_all_rot4() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    meta_p = RAW_DIR / "r86_s2_all_rot4_meta.json"
    jobs = (
        ("rob90", INPUTS_DIR / "r86_rob90_rot4_inputs_only.json", RAW_DIR / "r86_rob90_s2_rot4_calls.jsonl"),
        ("fpic12", INPUTS_DIR / "r86_fpic12_rot4_inputs_only.json", RAW_DIR / "r86_fpic12_s2_rot4_calls.jsonl"),
        ("nl60", INPUTS_DIR / "r86_nl60_rot4_inputs_only.json", RAW_DIR / "r86_nl60_s2_rot4_calls.jsonl"),
    )
    if meta_p.is_file() and all(out_p.is_file() for _, _, out_p in jobs):
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if all(sha256_file(out_p) == m.get(f"{tag}_sha256") for tag, _, out_p in jobs):
            print("[s2_all_rot4] Already completed & SHA-verified, skipping.", flush=True)
            return

    tr_meta = json.loads(R80_META.read_text(encoding="utf-8"))
    assert sha256_file(R80_ADAPTER / "adapter_model.safetensors") == tr_meta["lora_sha256"]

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
    summary_meta: Dict[str, Any] = {"load_s": load_s, "gt_read_during_inference": False}

    for tag, in_p, out_p in jobs:
        doc = json.loads(in_p.read_text(encoding="utf-8"))
        assert doc.get("gt_included") is False
        views = doc["views"]
        existing: Dict[str, Dict[str, Any]] = {}
        if out_p.is_file():
            for ln in out_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    existing[r["view_id"]] = r
        rem = [v for v in views if v["view_id"] not in existing]
        mode = "a" if existing else "w"
        with out_p.open(mode, encoding="utf-8") as f:
            for start in range(0, len(rem), 8):
                chunk = rem[start : start + 8]
                texts, rgbs = [], []
                for v in chunk:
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
                    gen_out = model.generate(**inputs, generation_config=gen_cfg, output_scores=True, return_dict_in_generate=True, use_model_defaults=False)
                torch.cuda.synchronize()
                per_s = round((time.perf_counter() - ts) / max(1, len(chunk)), 4)
                step0_all = gen_out.scores[0]
                for bi, v in enumerate(chunk):
                    raw_clean = processor.decode(gen_out.sequences[bi, prompt_len:].tolist(), skip_special_tokens=True)
                    parsed = parse_crop7_label(raw_clean)
                    conf = extract_7class_confidence(step0_all[bi], first_tok_ids, parsed["pred_label"])
                    row = {
                        "call_id": f"r86_{tag}_s2__{v['view_id']}",
                        "arm": f"qwen3_r86_{tag}_rot4",
                        "view_id": v["view_id"],
                        "crop_id": v["crop_id"],
                        "view": v["view"],
                        "gpu_s_amortized": per_s,
                        "raw_clean_text": raw_clean,
                        **parsed,
                        **conf,
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    existing[v["view_id"]] = row
                f.flush()
        tot_s = round(sum(existing[v["view_id"]]["gpu_s_amortized"] for v in views), 3)
        summary_meta[f"{tag}_calls"] = len(views)
        summary_meta[f"{tag}_infer_s"] = tot_s
        summary_meta[f"{tag}_sha256"] = sha256_file(out_p)
        print(f"[r86_s2_{tag}] views={len(views)} infer_s={tot_s}s", flush=True)

    summary_meta["peak_vram_mib"] = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    meta_p.write_text(json.dumps(summary_meta, indent=2), encoding="utf-8")
    print(f"R86_S2_ALL_OK peak={summary_meta['peak_vram_mib']} MiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("s1_rob90_fpic12", "s2_all_rot4", "all"), default="all")
    args = parser.parse_args()
    if args.phase == "all":
        for ph in ("s1_rob90_fpic12", "s2_all_rot4"):
            print(f"=== Subprocess R86 [{ph}] ===", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", ph], check=True)
        print("QWEN3_STRESS_R86_OK", flush=True)
    elif args.phase == "s1_rob90_fpic12":
        do_s1_rob90_fpic12()
    else:
        do_s2_all_rot4()


if __name__ == "__main__":
    main()
