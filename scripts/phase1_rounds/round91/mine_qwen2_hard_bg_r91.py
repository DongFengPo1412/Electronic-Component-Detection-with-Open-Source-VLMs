"""Round 91 Step 1: Mine real Qwen2-VL-2B Stage-1 hard negatives (pure_bg, low_iou_bg) and
real Stage-1 confusions (wrong_cls_pos) on the exact same 140 pure-train tiles from R75 q3_s1_train_600.json.
Strictly pure-train only (board_id not in FORBIDDEN_IN_TRAIN, assert_not_sealed_board).
CRITICAL ENV ISOLATION: NEVER add dependency-overlay; must run on base transformers 4.46.x.
"""
from __future__ import annotations

import gc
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

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
R78_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213\scripts")
R253_HELPERS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-frozen-vision-probe-r253-20261127")
for p in (R68_SCRIPTS, R70_SCRIPTS, R78_SCRIPTS, R253_HELPERS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256  # noqa: E402
from dslr_lib_r70 import parse_qwen2_native_output  # noqa: E402
from prepare_r78_nl_corpora import FORBIDDEN_IN_TRAIN  # noqa: E402
from vision_float_dtype import guard_float_input_dtype  # noqa: E402

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
R76_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\adapters\qwen2_s1_600")
R76_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round76-20261213\raw\r76_qwen2_s1_600_train_meta.json")
R75_TRAIN_600 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\corpus\q3_s1_train_600.json")

R91_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round91-20261213")
RAW_DIR = R91_CACHE / "raw"
CORPUS_DIR = R91_CACHE / "corpus"

QWEN2_NATIVE_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    "Output using Qwen2 grounding tags for every component as "
    "<|object_ref_start|>label<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|> "
    "with integer coordinates in [0, 1000], or output [] if none are visible."
)


def select_28_family_stratified_tiles(rows: List[Dict[str, Any]], already_ids: set) -> List[Dict[str, Any]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        assert r["board_id"] not in FORBIDDEN_IN_TRAIN
        assert_not_sealed_board(r["board_id"])
        assert_not_sealed_path(Path(r["image_path"]))
        if not r["boxes"]:
            continue
        by_id[r["id"]] = r
        by_fam.setdefault(r["family_id"], []).append(r)

    chosen: List[Dict[str, Any]] = []
    chosen_ids = set()
    for tid in sorted(already_ids):
        if tid in by_id:
            chosen.append(by_id[tid])
            chosen_ids.add(tid)

    for fam in by_fam:
        by_fam[fam].sort(
            key=lambda r: (
                0 if ({b["label"] for b in r["boxes"]} & {"transistor", "diode", "inductor"}) else 1,
                -len(r["boxes"]),
                r["id"],
            )
        )

    fams = sorted(by_fam.keys())
    fam_idx = {fam: 0 for fam in fams}
    while len(chosen) < 28:
        progressed = False
        for fam in fams:
            if len(chosen) >= 28:
                break
            pool = by_fam[fam]
            while fam_idx[fam] < len(pool) and pool[fam_idx[fam]]["id"] in chosen_ids:
                fam_idx[fam] += 1
            if fam_idx[fam] < len(pool):
                item = pool[fam_idx[fam]]
                fam_idx[fam] += 1
                chosen.append(item)
                chosen_ids.add(item["id"])
                progressed = True
        if not progressed:
            break
    assert len(chosen) == 28, f"Expected 28 tiles, got {len(chosen)}"
    return chosen


def main() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, BitsAndBytesConfig, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46"), f"Qwen2 must use transformers 4.46.x, got {transformers.__version__}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    r76_meta = json.loads(R76_S1_META.read_text(encoding="utf-8"))
    assert file_sha256(R76_S1_ADAPTER / "adapter_model.safetensors") == r76_meta["lora_sha256"]
    assert file_sha256(R76_S1_ADAPTER / "visual_merger_bf16.safetensors") == r76_meta["merger_sha256"]

    all_rows = json.loads(R75_TRAIN_600.read_text(encoding="utf-8"))["rows"]
    calls_p = RAW_DIR / "r91_q2_train_s1_mine_calls.jsonl"

    existing: Dict[str, Dict[str, Any]] = {}
    if calls_p.is_file():
        for ln in calls_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["tile_id"]] = r

    mine_tiles = select_28_family_stratified_tiles(all_rows, set(existing.keys()))

    rem = [r for r in mine_tiles if r["id"] not in existing]
    load_s, peak_vram = 0.0, 0.0
    if rem:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=65536, max_pixels=451584)
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"],
        )
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            QWEN2_DIR, local_files_only=True, attn_implementation="sdpa",
            quantization_config=bnb_cfg, device_map={"": "cuda:0"},
        )
        assert not any("4bit" in type(m).__name__.lower() for n, m in base_model.named_modules() if "visual" in n)
        model = PeftModel.from_pretrained(base_model, str(R76_S1_ADAPTER), is_trainable=False)
        model.base_model.model.visual.merger.load_state_dict(load_file(str(R76_S1_ADAPTER / "visual_merger_bf16.safetensors")), strict=True)
        model.eval()
        load_s = round(time.perf_counter() - t0, 3)

        base_gen = model.generation_config
        eos_raw = base_gen.eos_token_id
        eos_set = set(eos_raw if isinstance(eos_raw, list) else [eos_raw])
        gen_cfg = GenerationConfig(
            max_new_tokens=256, do_sample=False, repetition_penalty=1.0,
            eos_token_id=eos_raw, pad_token_id=base_gen.pad_token_id, bos_token_id=base_gen.bos_token_id,
        )
        torch.cuda.reset_peak_memory_stats(0)
        mode = "a" if existing else "w"
        with guard_float_input_dtype(model.base_model.model.visual), calls_p.open(mode, encoding="utf-8") as f:
            for it in rem:
                assert_not_sealed_board(it["board_id"])
                assert it["board_id"] not in FORBIDDEN_IN_TRAIN
                ip = Path(it["image_path"])
                assert_not_sealed_path(ip)
                with Image.open(ip) as im:
                    rgb = im.convert("RGB")
                msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": QWEN2_NATIVE_PROMPT}]}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
                prompt_len = int(inputs["input_ids"].shape[1])
                torch.cuda.synchronize()
                ts = time.perf_counter()
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_ids = model.generate(**inputs, generation_config=gen_cfg)
                torch.cuda.synchronize()
                gpu_s = round(time.perf_counter() - ts, 3)
                toks = out_ids[0, prompt_len:].tolist()
                eos_hit = bool(toks and toks[-1] in eos_set)
                trunc = bool((not eos_hit) and len(toks) >= 256)
                raw_special = processor.decode(toks, skip_special_tokens=False)
                parsed = parse_qwen2_native_output(raw_special, stopped_cleanly=eos_hit)
                row = {
                    "tile_id": it["id"], "board_id": it["board_id"], "side_id": it["side_id"],
                    "family_id": it["family_id"], "batch_size": 1, "gen_tokens": len(toks),
                    "eos_hit": eos_hit, "truncated": trunc, "gpu_s": gpu_s, "parsed": parsed,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                existing[it["id"]] = row
                n_done = sum(1 for t in mine_tiles if t["id"] in existing)
                if n_done % 7 == 0 or n_done == 28:
                    pk = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
                    avg_s = round(sum(existing[t["id"]]["gpu_s"] for t in mine_tiles if t["id"] in existing) / n_done, 2)
                    print(f"[q2_hard_mine] {n_done}/28 avg_s={avg_s}s last={len(parsed['items'])}/{gpu_s:.2f}s peak={pk} MiB", flush=True)
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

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
            elif best_iou < 0.50:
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

    out_p = CORPUS_DIR / "r91_q2_mined_stage1_hard_examples.json"
    out_doc = {
        "schema_version": "r91_q2_mined_stage1_hard_v1",
        "tiles_mined": len(mine_tiles),
        "counts": dict(seen_stats),
        "pure_bg": pure_bg,
        "low_iou_bg": low_iou_bg,
        "wrong_cls_pos": wrong_cls_pos,
    }
    out_p.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    assert len(pure_bg) + len(low_iou_bg) >= 70, f"Expected >=70 mined BG FPs, got {len(pure_bg)}+{len(low_iou_bg)}"
    tot_infer_s = round(sum(existing[t["id"]]["gpu_s"] for t in mine_tiles), 3)
    meta = {
        "arm": "qwen2_r91_train_hard_miner",
        "tiles": 28,
        "load_s": load_s,
        "total_infer_s": tot_infer_s,
        "peak_vram_mib": peak_vram,
        "counts": dict(seen_stats),
        "calls_sha256": file_sha256(calls_p),
    }
    (RAW_DIR / "r91_q2_train_s1_mine_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"TRAIN_Q2_HARD_MINE_R91_OK tiles=28 pure_bg={len(pure_bg)} low_iou_bg={len(low_iou_bg)} wrong_cls_pos={len(wrong_cls_pos)} wall={tot_infer_s}s", flush=True)


if __name__ == "__main__":
    main()
