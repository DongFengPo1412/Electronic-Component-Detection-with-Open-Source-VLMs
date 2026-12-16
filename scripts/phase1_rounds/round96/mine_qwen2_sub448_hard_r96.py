"""Round 96 Step 2a: Mine real Qwen2-VL-2B Sub-448 Stage-1 (qwen2_r93_s1_sub448) errors across
115 disjoint pure-train sub-tiles (100 family-stratified non-empty + 15 family-stratified empty)
from R93 q2_s1_sub448_train_960.json.
CRITICAL ENV ISOLATION: NEVER add dependency-overlay; must run on base transformers 4.46.x.
COORDINATE PITFALL: Sub-tiles are 448x448 (not 768x768); multiply [0,1000] coords by 448.0/1000.0.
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
for p in (R68_SCRIPTS, R70_SCRIPTS, R78_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, cleanroom_box_iou, file_sha256  # noqa: E402
from dslr_lib_r70 import parse_qwen2_native_output  # noqa: E402
from prepare_r78_nl_corpora import FORBIDDEN_IN_TRAIN  # noqa: E402

QWEN2_DIR = r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master"
R93_S1_ADAPTER = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\adapters\qwen2_r93_s1_sub448")
R93_S1_META = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\raw\r93_q2_s1_sub448_train_meta.json")
R93_TRAIN_960 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round93-20261213\corpus\q2_s1_sub448_train_960.json")

R96_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round96-20261213")
RAW_DIR = R96_CACHE / "raw"
CORPUS_DIR = R96_CACHE / "corpus"

QWEN2_NATIVE_PROMPT = (
    "Detect all electronic components in this PCB image across these six classes only: "
    "capacitor, resistor, inductor, diode, transistor, ic. "
    "Output using Qwen2 grounding tags for every component as "
    "<|object_ref_start|>label<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|> "
    "with integer coordinates in [0, 1000], or output [] if none are visible."
)


def _round_robin_pick(by_fam: Dict[str, List[Dict[str, Any]]], target_n: int, already_chosen: set) -> List[Dict[str, Any]]:
    fams = sorted(by_fam.keys())
    fam_idx = {fam: 0 for fam in fams}
    picked: List[Dict[str, Any]] = []
    while len(picked) < target_n:
        progressed = False
        for fam in fams:
            if len(picked) >= target_n:
                break
            pool = by_fam[fam]
            while fam_idx[fam] < len(pool) and pool[fam_idx[fam]]["id"] in already_chosen:
                fam_idx[fam] += 1
            if fam_idx[fam] < len(pool):
                it = pool[fam_idx[fam]]
                fam_idx[fam] += 1
                picked.append(it)
                already_chosen.add(it["id"])
                progressed = True
        if not progressed:
            break
    return picked


def select_115_subtiles(rows: List[Dict[str, Any]], already_ids: set) -> List[Dict[str, Any]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    nonempty_fam: Dict[str, List[Dict[str, Any]]] = {}
    empty_fam: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        assert r["board_id"] not in FORBIDDEN_IN_TRAIN
        assert_not_sealed_board(r["board_id"])
        assert_not_sealed_path(Path(r["image_path"]))
        by_id[r["id"]] = r
        if r.get("boxes"):
            nonempty_fam.setdefault(r["family_id"], []).append(r)
        else:
            empty_fam.setdefault(r["family_id"], []).append(r)

    chosen: List[Dict[str, Any]] = []
    chosen_ids = set()
    for tid in sorted(already_ids):
        if tid in by_id:
            chosen.append(by_id[tid])
            chosen_ids.add(tid)

    for fam in nonempty_fam:
        nonempty_fam[fam].sort(
            key=lambda r: (
                0 if ({b["label"] for b in r["boxes"]} & {"inductor", "diode", "transistor"}) else 1,
                -len(r["boxes"]),
                r["id"],
            )
        )
    for fam in empty_fam:
        empty_fam[fam].sort(key=lambda r: r["id"])

    n_ne_already = sum(1 for c in chosen if c.get("boxes"))
    n_em_already = sum(1 for c in chosen if not c.get("boxes"))
    chosen.extend(_round_robin_pick(nonempty_fam, max(0, 100 - n_ne_already), chosen_ids))
    chosen.extend(_round_robin_pick(empty_fam, max(0, 15 - n_em_already), chosen_ids))
    assert len(chosen) == 115, f"Expected 115 sub-tiles, got {len(chosen)}"
    return chosen


def main() -> None:
    import torch
    import transformers
    from PIL import Image
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoProcessor, GenerationConfig, Qwen2VLForConditionalGeneration

    assert transformers.__version__.startswith("4.46"), f"Qwen2 must use transformers 4.46.x, got {transformers.__version__}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    r93_meta = json.loads(R93_S1_META.read_text(encoding="utf-8"))
    assert file_sha256(R93_S1_ADAPTER / "adapter_model.safetensors") == r93_meta["lora_sha256"]
    assert file_sha256(R93_S1_ADAPTER / "visual_merger_bf16.safetensors") == r93_meta["merger_sha256"]

    all_rows = json.loads(R93_TRAIN_960.read_text(encoding="utf-8"))["rows"]
    calls_p = RAW_DIR / "r96_q2_sub448_mine_calls.jsonl"

    existing: Dict[str, Dict[str, Any]] = {}
    if calls_p.is_file():
        for ln in calls_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["tile_id"]] = r

    mine_tiles = select_115_subtiles(all_rows, set(existing.keys()))
    rem = [r for r in mine_tiles if r["id"] not in existing]
    load_s, peak_vram = 0.0, 0.0
    if rem:
        gc.collect()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(QWEN2_DIR, local_files_only=True, min_pixels=65536, max_pixels=200704)
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            QWEN2_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            low_cpu_mem_usage=True, device_map={"": "cuda:0"},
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
        with calls_p.open(mode, encoding="utf-8") as f:
            for it in rem:
                assert_not_sealed_board(it["board_id"])
                assert it["board_id"] not in FORBIDDEN_IN_TRAIN
                ip = Path(it["image_path"])
                assert_not_sealed_path(ip)
                assert file_sha256(ip) == it["image_sha256"]
                with Image.open(ip) as im:
                    rgb = im.convert("RGB")
                assert rgb.size == (448, 448), f"Expected 448x448 sub-tile, got {rgb.size}"
                msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": QWEN2_NATIVE_PROMPT}]}]
                txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[txt], images=[rgb], padding=True, return_tensors="pt").to("cuda:0")
                prompt_len = int(inputs["input_ids"].shape[1])
                torch.cuda.synchronize()
                ts = time.perf_counter()
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, generation_config=gen_cfg)
                torch.cuda.synchronize()
                gpu_s = round(time.perf_counter() - ts, 3)
                toks = out_ids[0, prompt_len:].tolist()
                eos_hit = bool(toks and toks[-1] in eos_set)
                trunc = bool((not eos_hit) and len(toks) >= 512)
                raw_special = processor.decode(toks, skip_special_tokens=False)
                parsed = parse_qwen2_native_output(raw_special, stopped_cleanly=eos_hit)
                row = {
                    "tile_id": it["id"], "board_id": it["board_id"], "side_id": it["side_id"],
                    "family_id": it["family_id"], "is_empty": bool(not it.get("boxes")),
                    "batch_size": 1, "gen_tokens": len(toks), "eos_hit": eos_hit, "truncated": trunc,
                    "gpu_s": gpu_s, "parsed": parsed,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                existing[it["id"]] = row
                n_done = sum(1 for t in mine_tiles if t["id"] in existing)
                if n_done % 25 == 0 or n_done == 115:
                    pk = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
                    avg_s = round(sum(existing[t["id"]]["gpu_s"] for t in mine_tiles if t["id"] in existing) / n_done, 2)
                    print(f"[q2_r96_mine] {n_done}/115 avg_s={avg_s}s last={len(parsed['items'])}/{gpu_s:.2f}s peak={pk} MiB", flush=True)
        peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)

    pure_bg: List[Dict[str, Any]] = []
    low_iou_bg: List[Dict[str, Any]] = []
    wrong_cls_pos: List[Dict[str, Any]] = []
    seen_stats: Counter = Counter()

    tsize = 448.0
    for t in mine_tiles:
        tid = t["id"]
        with Image.open(t["image_path"]) as im:
            assert im.size == (448, 448)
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
                "tile_size": 448,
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

    out_p = CORPUS_DIR / "r96_q2_mined_sub448_hard_examples.json"
    out_doc = {
        "schema_version": "r96_q2_mined_sub448_hard_v1",
        "tiles_mined": len(mine_tiles),
        "counts": dict(seen_stats),
        "pure_bg": pure_bg,
        "low_iou_bg": low_iou_bg,
        "wrong_cls_pos": wrong_cls_pos,
    }
    out_p.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    assert len(pure_bg) + len(low_iou_bg) >= 30, f"Expected >=30 mined BG FPs, got {len(pure_bg)}+{len(low_iou_bg)}"

    tot_infer_s = round(sum(existing[t["id"]]["gpu_s"] for t in mine_tiles), 3)
    meta = {
        "arm": "qwen2_r96_sub448_hard_miner",
        "tiles": 115,
        "load_s": load_s,
        "total_infer_s": tot_infer_s,
        "peak_vram_mib": peak_vram,
        "counts": dict(seen_stats),
        "calls_sha256": file_sha256(calls_p),
    }
    (RAW_DIR / "r96_q2_sub448_mine_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"MINE_Q2_SUB448_R96_OK tiles=115 pure_bg={len(pure_bg)} low_iou_bg={len(low_iou_bg)} wrong_cls={len(wrong_cls_pos)} peak={peak_vram} MiB", flush=True)


if __name__ == "__main__":
    main()
