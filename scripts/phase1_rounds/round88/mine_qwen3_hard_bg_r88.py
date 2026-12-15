"""Round 88 Track B Part 1: Mine real Stage-1 hard negatives (pure BG, low-IoU BG) and
real Stage-1 confusions on 140 pure-train tiles from R75 q3_s1_train_600.json.
Strictly pure-train only (board_id not in FORBIDDEN_IN_TRAIN, assert_not_sealed_board).
Requires Qwen3 dependency overlay (transformers 4.57).
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

OVERLAY = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay"
R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R78_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\scripts")
for p in (OVERLAY, R68_SCRIPTS, R70_SCRIPTS, R78_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256  # noqa: E402
from dslr_lib_r70 import parse_qwen3_json_output  # noqa: E402
from prepare_r78_nl_corpora import FORBIDDEN_IN_TRAIN  # noqa: E402

QWEN3_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\models\Qwen--Qwen3-VL-2B-Instruct\89644892e4d85e24eaac8bacfd4f463576704203"
R75_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\adapters\qwen3_s1_600")
R75_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\raw\r75_qwen3_s1_600_train_meta.json")
R75_TRAIN_600 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\corpus\q3_s1_train_600.json")

R88_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round88-20261213")
RAW_DIR = R88_CACHE / "raw"
CORPUS_DIR = R88_CACHE / "corpus"

COMPACT_T768_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    "Output a single-line compact JSON array with NO markdown fences and NO whitespace indentation: "
    '[{"bbox_2d":[x1,y1,x2,y2],"label":"class_name"}] with integer coordinates in [0,1000], or [] if none.'
)


def _trim_at_first_eos(toks: List[int], eos_set: set, max_new: int) -> tuple[List[int], bool, bool]:
    for idx, tid in enumerate(toks):
        if tid in eos_set:
            return toks[: idx + 1], True, False
    return toks, False, len(toks) >= max_new


def select_140_mine_tiles(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rare_tiles: List[Dict[str, Any]] = []
    other_nonempty: List[Dict[str, Any]] = []
    for r in rows:
        assert r["board_id"] not in FORBIDDEN_IN_TRAIN
        assert_not_sealed_board(r["board_id"])
        assert_not_sealed_path(Path(r["image_path"]))
        if not r["boxes"]:
            continue
        lbls = {b["label"] for b in r["boxes"]}
        if lbls & {"transistor", "diode", "inductor"}:
            rare_tiles.append(r)
        else:
            other_nonempty.append(r)
    rare_tiles.sort(key=lambda r: (-len(r["boxes"]), r["id"]))
    other_nonempty.sort(key=lambda r: (-len(r["boxes"]), r["id"]))
    chosen = (rare_tiles + other_nonempty)[:140]
    assert len(chosen) == 140
    return chosen


def main() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, GenerationConfig

    assert transformers.__version__.startswith("4.57")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    r75_meta = json.loads(R75_META.read_text(encoding="utf-8"))
    assert file_sha256(R75_ADAPTER / "adapter_model.safetensors") == r75_meta["lora_sha256"]

    all_rows = json.loads(R75_TRAIN_600.read_text(encoding="utf-8"))["rows"]
    mine_tiles = select_140_mine_tiles(all_rows)
    calls_p = RAW_DIR / "r88_train_s1_mine_calls.jsonl"

    existing: Dict[str, Dict[str, Any]] = {}
    if calls_p.is_file():
        for ln in calls_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["tile_id"]] = r

    rem = [r for r in mine_tiles if r["id"] not in existing]
    load_s, peak_vram, bs, oom_fb = 0.0, 0.0, 4, 0
    if rem:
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
            quantization_config=bnb_cfg, low_cpu_mem_usage=True, device_map={"": "cuda:0"},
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
        idx = 0
        mode = "a" if existing else "w"
        with calls_p.open(mode, encoding="utf-8") as f:
            while idx < len(rem):
                chunk = rem[idx : idx + bs]
                try:
                    texts, rgbs = [], []
                    for it in chunk:
                        with Image.open(it["image_path"]) as im:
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
                    per_s = round((time.perf_counter() - ts) / max(1, len(chunk)), 3)
                    for bi, it in enumerate(chunk):
                        toks, eos_hit, trunc = _trim_at_first_eos(out_ids[bi, prompt_len:].tolist(), eos_set, 768)
                        raw_clean = processor.decode(toks, skip_special_tokens=True)
                        parsed = parse_qwen3_json_output(raw_clean, stopped_cleanly=eos_hit)
                        row = {
                            "tile_id": it["id"], "board_id": it["board_id"], "side_id": it["side_id"],
                            "family_id": it["family_id"], "batch_size": len(chunk), "gen_tokens": len(toks),
                            "eos_hit": eos_hit, "truncated": trunc, "gpu_s_amortized": per_s, "parsed": parsed,
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        existing[it["id"]] = row
                    f.flush()
                    idx += len(chunk)
                    if len(existing) % 28 < bs or len(existing) == 140:
                        print(f"[hard_mine] {len(existing)}/140 bs={bs}", flush=True)
                except torch.cuda.OutOfMemoryError:
                    oom_fb += 1
                    torch.cuda.empty_cache()
                    bs = 2 if bs > 2 else 1
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    # Harvest real Stage-1 FPs and confusions against train GT
    pure_bg: List[Dict[str, Any]] = []
    low_iou_bg: List[Dict[str, Any]] = []
    wrong_cls_pos: List[Dict[str, Any]] = []
    seen_stats: Counter = Counter()

    for t in mine_tiles:
        tid = t["id"]
        tsize = float(t.get("tile_size", 768))
        gts = t["boxes"]
        preds = existing[tid]["parsed"]["items"]
        sha = file_sha256(Path(t["image_path"]))
        for pi, p in enumerate(preds):
            nb = p["norm_box"]
            px = [round(nb[0] / 1000.0 * tsize, 2), round(nb[1] / 1000.0 * tsize, 2), round(nb[2] / 1000.0 * tsize, 2), round(nb[3] / 1000.0 * tsize, 2)]
            if px[2] - px[0] < 4.0 or px[3] - px[1] < 4.0:
                continue
            best_iou = 0.0
            best_gt = None
            for g in gts:
                ov = cleanroom_box_iou(nb, g["bbox_2d"])
                if ov > best_iou:
                    best_iou = ov
                    best_gt = g
            rec = {
                "mine_id": f"{tid}_m{pi:03d}",
                "tile_id": tid,
                "board_id": t["board_id"],
                "side_id": t["side_id"],
                "family_id": t["family_id"],
                "image_path": t["image_path"],
                "image_sha256": sha,
                "tile_size": int(tsize),
                "s1_pred_label": p["label"],
                "bbox_px": px,
                "max_train_gt_iou": round(best_iou, 4),
            }
            if best_iou < 0.10:
                rec["mine_kind"] = "pure_bg"
                rec["label"] = "background"
                pure_bg.append(rec)
                seen_stats["pure_bg"] += 1
            elif best_iou < 0.45:
                rec["mine_kind"] = "low_iou_bg"
                rec["label"] = "background"
                low_iou_bg.append(rec)
                seen_stats["low_iou_bg"] += 1
            elif best_iou >= 0.50 and best_gt is not None and best_gt["label"] != p["label"] and best_gt["label"] in CANONICAL_SIX:
                gb = best_gt["bbox_2d"]
                gpx = [round(gb[0] / 1000.0 * tsize, 2), round(gb[1] / 1000.0 * tsize, 2), round(gb[2] / 1000.0 * tsize, 2), round(gb[3] / 1000.0 * tsize, 2)]
                rec["mine_kind"] = "wrong_cls_pos"
                rec["label"] = best_gt["label"]
                rec["gt_bbox_px"] = gpx
                wrong_cls_pos.append(rec)
                seen_stats["wrong_cls_pos"] += 1

    out_p = CORPUS_DIR / "r88_mined_stage1_hard_examples.json"
    out_doc = {
        "schema_version": "r88_mined_stage1_hard_v1",
        "tiles_mined": len(mine_tiles),
        "counts": dict(seen_stats),
        "pure_bg": pure_bg,
        "low_iou_bg": low_iou_bg,
        "wrong_cls_pos": wrong_cls_pos,
    }
    out_p.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    meta = {
        "arm": "qwen3_r88_train_hard_miner",
        "tiles": 140,
        "load_s": load_s,
        "total_infer_s": round(sum(r["gpu_s_amortized"] for r in existing.values()), 3),
        "peak_vram_mib": peak_vram,
        "counts": dict(seen_stats),
        "calls_sha256": file_sha256(calls_p),
    }
    (RAW_DIR / "r88_train_s1_mine_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"TRAIN_HARD_MINE_R88_OK tiles=140 pure_bg={len(pure_bg)} low_iou_bg={len(low_iou_bg)} wrong_cls_pos={len(wrong_cls_pos)} wall={meta['total_infer_s']}s")


if __name__ == "__main__":
    main()
