"""Prepare Round 78 Natural-Language Instruction Corpora:
1. corpus/q3_nl_train_720.json: 720 pure-train NL tile-query pairs (EN+ZH, 5 task families) from frozen R75 q3_s1_train_600
2. corpus/r78_nl_eval_60_inputs_only.json (gt_included=False): 12 rich unseen tiles across all 6 DSLR_DEV_6FAM boards x 5 queries = 60
3. corpus/sealed_r78_nl_eval_60_gt.json: in-scope GT + out-of-scope GT + all tile GT per query
4. artifacts/protocol.json
Zero .tif decoding needed!
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

R68_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\scripts")
R70_SCRIPTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\scripts")
for p in (R68_SCRIPTS, R70_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_board, assert_not_sealed_path  # noqa: E402
from dual_scorers_r68 import CANONICAL_SIX, file_sha256  # noqa: E402
from dslr_lib_r70 import TileSpec  # noqa: E402

R70_INPUTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\r70_inputs_only.json")
R70_SEALED_GT = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round70-20261213\sealed_gt\r70_gt_sealed.json")
R75_TRAIN_600 = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round75-20261213\corpus\q3_s1_train_600.json")
R77_INPUTS = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round77-20261213\inputs\r77_5board_t768_inputs_only.json")

R78_CACHE = Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round78-20261213")
R78_ARTIFACTS = Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round78-20261213")

SEED = 78
FORBIDDEN_IN_TRAIN = FORBIDDEN_SEALED_BOARDS | frozenset(
    {"s1", "s2", "s3", "s4", "s9", "s20", "s23", "s28", "s29", "s30", "s31"}
)

ZH_NAME = {
    "capacitor": "电容",
    "resistor": "电阻",
    "inductor": "电感",
    "diode": "二极管",
    "transistor": "晶体管",
    "ic": "集成电路芯片(ic)",
}
ZH_HALF = {"left": "左半部分", "right": "右半部分", "top": "上半部分", "bottom": "下半部分"}

JSON_SCHEMA_EN = (
    "Output a single-line compact JSON array with NO markdown fences and NO whitespace indentation: "
    '[{"bbox_2d":[x1,y1,x2,y2],"label":"class_name"}] using canonical lowercase English labels from '
    "(capacitor, resistor, inductor, diode, transistor, ic) and integer coordinates in [0,1000], or [] if none."
)
QWEN2_SCHEMA_EN = (
    "Output using Qwen2 grounding tags for every matching component as "
    "<|object_ref_start|>label<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|> "
    "using canonical lowercase English labels from (capacitor, resistor, inductor, diode, transistor, ic) "
    "and integer coordinates in [0, 1000], or output [] if none."
)


def make_prompt(instruction: str, *, is_qwen2: bool = False) -> str:
    return f"{instruction.strip()} {QWEN2_SCHEMA_EN if is_qwen2 else JSON_SCHEMA_EN}"


def filter_boxes(
    boxes: Sequence[Dict[str, Any]],
    allowed_classes: Sequence[str],
    region_half: Optional[str] = None,
) -> List[Dict[str, Any]]:
    allowed = set(allowed_classes)
    out: List[Dict[str, Any]] = []
    for b in boxes:
        if b["label"] not in allowed:
            continue
        x1, y1, x2, y2 = b["bbox_2d"]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        if region_half == "left" and not (cx < 500.0):
            continue
        if region_half == "right" and not (cx >= 500.0):
            continue
        if region_half == "top" and not (cy < 500.0):
            continue
        if region_half == "bottom" and not (cy >= 500.0):
            continue
        out.append(b)
    return out


def prompt_for_spec(
    qtype: str,
    allowed_classes: Sequence[str],
    *,
    excluded_cls: Optional[str] = None,
    region_half: Optional[str] = None,
    lang: str = "en",
    is_qwen2: bool = False,
) -> str:
    if qtype == "all_6class":
        inst = (
            "请检测这张PCB图像中的所有六类电子元器件（capacitor电容、resistor电阻、inductor电感、diode二极管、transistor晶体管、ic芯片）。"
            if lang == "zh"
            else "Detect all electronic components in this PCB image across these six classes only: capacitor, resistor, inductor, diode, transistor, ic."
        )
    elif qtype in ("single_present", "absent_null"):
        cls = allowed_classes[0]
        inst = (
            f"请仅检测这张PCB图像中的所有{ZH_NAME[cls]}（label固定为\"{cls}\"），忽略其他所有类别。"
            if lang == "zh"
            else f"Detect ONLY {cls} components in this PCB image and ignore all other classes."
        )
    elif qtype == "exclusion":
        assert excluded_cls is not None
        inst = (
            f"请检测这张PCB图像中除{ZH_NAME[excluded_cls]}（{excluded_cls}）以外的所有电子元器件。"
            if lang == "zh"
            else f"Detect all electronic components in this PCB image EXCEPT {excluded_cls}."
        )
    elif qtype in ("multi_subset", "bilingual_zh_multi"):
        c1, c2 = allowed_classes[0], allowed_classes[1]
        inst = (
            f"请仅检测这张PCB图像中的{ZH_NAME[c1]}（{c1}）和{ZH_NAME[c2]}（{c2}），忽略其他所有元器件。"
            if lang == "zh"
            else f"Detect ONLY {c1} and {c2} components in this PCB image, ignoring all other classes."
        )
    elif qtype == "region_half":
        assert region_half is not None
        inst = (
            f"请仅检测中心点位于这张PCB图像{ZH_HALF[region_half]}区域内的所有电子元器件。"
            if lang == "zh"
            else f"Detect only electronic components whose centers lie inside the {region_half} half of this PCB image."
        )
    else:
        raise ValueError(f"Unknown qtype={qtype}")
    return make_prompt(inst, is_qwen2=is_qwen2)


def build_nl_train_720(rng: random.Random) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    src_rows = json.loads(R75_TRAIN_600.read_text(encoding="utf-8"))["rows"]
    assert len(src_rows) == 600
    for r in src_rows:
        assert r["board_id"] not in FORBIDDEN_IN_TRAIN
        assert_not_sealed_board(r["board_id"])

    sha_cache: Dict[str, str] = {}
    for r in src_rows:
        ip = r["image_path"]
        assert_not_sealed_path(Path(ip))
        sha_cache[ip] = file_sha256(Path(ip))

    nonempty = [r for r in src_rows if len(r["boxes"]) > 0]
    empty = [r for r in src_rows if len(r["boxes"]) == 0]
    rare_tiles = [r for r in nonempty if any(b["label"] in ("inductor", "diode", "transistor", "ic") for b in r["boxes"])]

    nl_rows: List[Dict[str, Any]] = []

    def add_ex(row: Dict[str, Any], qtype: str, allowed: Sequence[str], reg: Optional[str], lang: str, excl: Optional[str] = None) -> None:
        filtered = filter_boxes(row["boxes"], allowed, reg)
        clean_boxes = [{"bbox_2d": b["bbox_2d"], "label": b["label"]} for b in filtered]
        nl_rows.append(
            {
                "id": f"nl78_{len(nl_rows):04d}",
                "src_tile_id": row["id"],
                "board_id": row["board_id"],
                "side_id": row["side_id"],
                "family_id": row["family_id"],
                "image_path": row["image_path"],
                "image_sha256": sha_cache[row["image_path"]],
                "query_type": qtype,
                "lang": lang,
                "allowed_classes": list(allowed),
                "region_half": reg,
                "prompt": prompt_for_spec(qtype, allowed, excluded_cls=excl, region_half=reg, lang=lang, is_qwen2=False),
                "target": json.dumps(clean_boxes, separators=(",", ":")),
                "box_count": len(clean_boxes),
            }
        )

    # 1. 180 all_6class (all 60 empty + 120 nonempty stratified, EN+ZH)
    rng.shuffle(nonempty)
    all6_pool = list(empty) + nonempty[:120]
    for idx, r in enumerate(all6_pool):
        add_ex(r, "all_6class", CANONICAL_SIX, None, "zh" if idx % 4 == 0 else "en")

    # 2. 135 single_present (prioritize rare-class-bearing tiles first)
    single_cands: List[Tuple[int, Dict[str, Any], str]] = []
    for r in nonempty:
        present = sorted({b["label"] for b in r["boxes"]})
        for c in present:
            prio = 3 if c in ("inductor", "diode", "transistor") else (2 if c == "ic" else 1)
            single_cands.append((prio, r, c))
    rng.shuffle(single_cands)
    single_cands.sort(key=lambda x: x[0], reverse=True)
    for idx, (_, r, c) in enumerate(single_cands[:135]):
        add_ex(r, "single_present", [c], None, "zh" if idx % 3 == 0 else "en")

    # 3. 120 absent_null
    abs_cands: List[Tuple[Dict[str, Any], str]] = []
    for r in nonempty:
        present = {b["label"] for b in r["boxes"]}
        absent = [c for c in CANONICAL_SIX if c not in present]
        if absent:
            abs_cands.append((r, rng.choice(absent)))
    rng.shuffle(abs_cands)
    for idx, (r, c) in enumerate(abs_cands[:120]):
        add_ex(r, "absent_null", [c], None, "zh" if idx % 3 == 0 else "en")

    # 4. 75 exclusion + 70 multi_subset
    multi_cls_tiles = [r for r in nonempty if len({b["label"] for b in r["boxes"]}) >= 2]
    rng.shuffle(multi_cls_tiles)
    for idx in range(75):
        r = multi_cls_tiles[idx % len(multi_cls_tiles)]
        present = sorted({b["label"] for b in r["boxes"]})
        excl = rng.choice(present)
        allowed = [c for c in CANONICAL_SIX if c != excl]
        add_ex(r, "exclusion", allowed, None, "zh" if idx % 3 == 0 else "en", excl=excl)

    rng.shuffle(multi_cls_tiles)
    for idx in range(70):
        r = multi_cls_tiles[idx % len(multi_cls_tiles)]
        present = sorted({b["label"] for b in r["boxes"]})
        c1, c2 = rng.sample(present, 2)
        add_ex(r, "multi_subset", [c1, c2], None, "zh" if idx % 2 == 0 else "en")

    # 5. 140 region_half
    halves = ("left", "right", "top", "bottom")
    rng.shuffle(rare_tiles)
    reg_pool = rare_tiles + [r for r in nonempty if r not in rare_tiles]
    for idx in range(140):
        r = reg_pool[idx % len(reg_pool)]
        reg = halves[idx % 4]
        add_ex(r, "region_half", CANONICAL_SIX, reg, "zh" if idx % 3 == 0 else "en")

    assert len(nl_rows) == 720, f"Expected 720 NL rows, got {len(nl_rows)}"
    rng.shuffle(nl_rows)
    for i, r in enumerate(nl_rows):
        r["id"] = f"nl78_{i:04d}"

    stats = {
        "total": len(nl_rows),
        "query_type_counts": dict(sorted(Counter(r["query_type"] for r in nl_rows).items())),
        "lang_counts": dict(sorted(Counter(r["lang"] for r in nl_rows).items())),
        "empty_targets": sum(1 for r in nl_rows if r["box_count"] == 0),
        "total_target_boxes": sum(r["box_count"] for r in nl_rows),
    }
    return nl_rows, stats


def build_nl_eval_60(rng: random.Random) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    # Load tiles across all 6 DSLR_DEV_6FAM boards
    r77_boards = json.loads(R77_INPUTS.read_text(encoding="utf-8"))["boards"]
    r70_s20 = json.loads(R70_INPUTS.read_text(encoding="utf-8"))["s20_front_t768"]
    spec_fields = set(TileSpec.__dataclass_fields__.keys())

    tiles_by_sid: Dict[str, List[Dict[str, Any]]] = {}
    for b in r77_boards:
        tiles_by_sid[b["side_id"]] = b["tiles"]
    tiles_by_sid["s20_front"] = [
        {
            "side_id": "s20_front",
            "board_id": "s20",
            "family_id": "FICS_UNIQ_S20",
            "tile_index": int(t["tile_index"]),
            "tile_spec": {k: v for k, v in t.items() if k in spec_fields},
            "image_path": t["image_path"],
            "image_sha256": t["image_sha256"],
        }
        for t in r70_s20["tiles"]
    ]

    w6_raw = json.loads(R70_SEALED_GT.read_text(encoding="utf-8"))["w_roi_6board"]
    gt_by_sid = w6_raw if isinstance(w6_raw, dict) else {b["side_id"]: b for b in w6_raw}

    eval_queries: List[Dict[str, Any]] = []
    sealed_gt: Dict[str, Any] = {}
    rare_rotation_idx = 0
    region_rotation = ("left", "right", "top", "bottom")
    tile_counter = 0

    for sid in ("s1_front", "s2_front", "s3_front", "s4_front", "s20_front", "s30_front"):
        assert_not_sealed_board(gt_by_sid[sid]["board_id"])
        anns = gt_by_sid[sid]["annotations"]
        candidates = []
        for t_rec in tiles_by_sid[sid]:
            t = TileSpec(**t_rec["tile_spec"])
            local_boxes: List[Dict[str, Any]] = []
            for a in anns:
                x1, y1, x2, y2 = [float(v) for v in a["bbox"]]
                ix1, iy1 = max(x1, float(t.roi_x1)), max(y1, float(t.roi_y1))
                ix2, iy2 = min(x2, float(t.roi_x2)), min(y2, float(t.roi_y2))
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                frac = ((ix2 - ix1) * (iy2 - iy1)) / max(1e-6, (x2 - x1) * (y2 - y1))
                if frac < 0.70:
                    continue
                lx1, ly1, lx2, ly2 = ix1 - t.roi_x1, iy1 - t.roi_y1, ix2 - t.roi_x1, iy2 - t.roi_y1
                nx1 = max(0, min(997, int(round((lx1 / 768.0) * 1000.0))))
                ny1 = max(0, min(997, int(round((ly1 / 768.0) * 1000.0))))
                nx2 = max(nx1 + 3, min(1000, int(round((lx2 / 768.0) * 1000.0))))
                ny2 = max(ny1 + 3, min(1000, int(round((ly2 / 768.0) * 1000.0))))
                local_boxes.append(
                    {
                        "ann_id": a["ann_id"],
                        "label": a["label"],
                        "bbox_xyxy_768": [round(lx1, 3), round(ly1, 3), round(lx2, 3), round(ly2, 3)],
                        "bbox_2d": [nx1, ny1, nx2, ny2],
                    }
                )
            if len(local_boxes) < 4:
                continue
            present = {b["label"] for b in local_boxes}
            absent = [c for c in CANONICAL_SIX if c not in present]
            if not absent or len(present) < 2:
                continue
            rare_cnt = sum(1 for b in local_boxes if b["label"] in ("inductor", "diode", "transistor", "ic"))
            score = (len(present) * 10) + (rare_cnt * 6) + min(15, len(local_boxes))
            candidates.append((score, t_rec, local_boxes))

        candidates.sort(key=lambda x: (-x[0], x[1]["tile_index"]))
        assert len(candidates) >= 2, f"Not enough rich tiles on {sid}"
        picked = [candidates[0], candidates[min(len(candidates) - 1, max(1, len(candidates) // 3))]]

        for _, t_rec, local_boxes in picked:
            present_counts = Counter(b["label"] for b in local_boxes)
            present_sorted = sorted(present_counts.keys(), key=lambda c: (-present_counts[c], c))
            absent_list = [c for c in CANONICAL_SIX if c not in present_counts]
            # Pick single present rotating rare priority
            pref_order = ["diode", "inductor", "transistor", "ic", "capacitor", "resistor"]
            rot = pref_order[rare_rotation_idx % len(pref_order)]
            q2_cls = rot if rot in present_counts else present_sorted[-1]
            rare_rotation_idx += 1

            # Pick absent class
            q3_cls = absent_list[tile_counter % len(absent_list)]

            # Pick valid region half with >=1 inside AND >=1 outside
            reg_cand = None
            for off in range(4):
                cand_reg = region_rotation[(tile_counter + off) % 4]
                inside = filter_boxes(local_boxes, CANONICAL_SIX, cand_reg)
                if 1 <= len(inside) < len(local_boxes):
                    reg_cand = cand_reg
                    break
            if reg_cand is None:
                reg_cand = "left"

            specs: List[Tuple[str, List[str], Optional[str], Optional[str], str]] = [
                ("all_6class", list(CANONICAL_SIX), None, None, "en"),
                ("single_present", [q2_cls], None, None, "en"),
                ("absent_null", [q3_cls], None, None, "en"),
            ]
            if tile_counter % 2 == 0:
                excl = present_sorted[0]
                specs.append(("exclusion", [c for c in CANONICAL_SIX if c != excl], excl, None, "en"))
            else:
                c1, c2 = present_sorted[0], present_sorted[1]
                specs.append(("bilingual_zh_multi", [c1, c2], None, None, "zh"))
            specs.append(("region_half", list(CANONICAL_SIX), None, reg_cand, "en"))

            for qi, (qtype, allowed, excl, reg, lang) in enumerate(specs, start=1):
                qid = f"nlq_{sid}_t{int(t_rec['tile_index']):03d}_q{qi}_{qtype}"
                in_gt = filter_boxes(local_boxes, allowed, reg)
                in_ids = {b["ann_id"] for b in in_gt}
                out_gt = [b for b in local_boxes if b["ann_id"] not in in_ids]
                eval_queries.append(
                    {
                        "query_id": qid,
                        "tile_key": f"{sid}_t{int(t_rec['tile_index']):03d}",
                        "side_id": sid,
                        "board_id": t_rec["board_id"],
                        "family_id": t_rec["family_id"],
                        "tile_index": int(t_rec["tile_index"]),
                        "tile_spec": t_rec["tile_spec"],
                        "image_path": t_rec["image_path"],
                        "image_sha256": t_rec["image_sha256"],
                        "query_type": qtype,
                        "lang": lang,
                        "allowed_classes": allowed,
                        "excluded_class": excl,
                        "region_half": reg,
                        "prompt": prompt_for_spec(qtype, allowed, excluded_cls=excl, region_half=reg, lang=lang, is_qwen2=False),
                        "qwen2_prompt": prompt_for_spec(qtype, allowed, excluded_cls=excl, region_half=reg, lang=lang, is_qwen2=True),
                    }
                )
                sealed_gt[qid] = {
                    "query_type": qtype,
                    "allowed_classes": allowed,
                    "region_half": reg,
                    "in_scope_gt": [{"id": b["ann_id"], "label": b["label"], "bbox_xyxy": b["bbox_xyxy_768"]} for b in in_gt],
                    "out_of_scope_gt": [{"id": b["ann_id"], "label": b["label"], "bbox_xyxy": b["bbox_xyxy_768"]} for b in out_gt],
                    "all_tile_gt": [{"id": b["ann_id"], "label": b["label"], "bbox_xyxy": b["bbox_xyxy_768"]} for b in local_boxes],
                }
            tile_counter += 1

    assert len(eval_queries) == 60, f"Expected 60 eval queries, got {len(eval_queries)}"
    eval_stats = {
        "total_queries": len(eval_queries),
        "unique_tiles": tile_counter,
        "query_type_counts": dict(sorted(Counter(q["query_type"] for q in eval_queries).items())),
        "in_scope_gt_total": sum(len(sealed_gt[q["query_id"]]["in_scope_gt"]) for q in eval_queries),
        "out_of_scope_gt_total": sum(len(sealed_gt[q["query_id"]]["out_of_scope_gt"]) for q in eval_queries),
    }
    return eval_queries, sealed_gt, eval_stats


def main() -> None:
    rng = random.Random(SEED)
    R78_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    corpus_dir = R78_CACHE / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    train_rows, train_stats = build_nl_train_720(rng)
    tr_p = corpus_dir / "q3_nl_train_720.json"
    tr_p.write_text(json.dumps({"schema_version": "r78_nl_train_720_v1", "seed": SEED, "stats": train_stats, "rows": train_rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    eval_queries, sealed_gt, eval_stats = build_nl_eval_60(rng)
    ev_in_p = corpus_dir / "r78_nl_eval_60_inputs_only.json"
    ev_in_p.write_text(json.dumps({"schema_version": "r78_nl_eval_60_inputs_only_v1", "gt_included": False, "stats": {k: v for k, v in eval_stats.items() if "gt" not in k}, "queries": eval_queries}, indent=2, ensure_ascii=False), encoding="utf-8")

    sealed_p = corpus_dir / "sealed_r78_nl_eval_60_gt.json"
    sealed_p.write_text(json.dumps({"schema_version": "r78_sealed_nl_eval_60_gt_v1", "stats": eval_stats, "gt_by_query": sealed_gt}, indent=2), encoding="utf-8")

    protocol = {
        "round": "phase1_round78",
        "seed": SEED,
        "objective": "3-Model Natural-Language Instruction Detection Benchmark & Instruction-Tuned Qwen3 (720 NL pairs) vs Fixed-Prompt SFT & CPU Filter (60 queries across 6 families)",
        "forbidden_sealed_boards": sorted(FORBIDDEN_SEALED_BOARDS),
        "nl_train_720": {"path": str(tr_p), "sha256": file_sha256(tr_p), "stats": train_stats},
        "nl_eval_60_inputs": {"path": str(ev_in_p), "sha256": file_sha256(ev_in_p), "gt_included": False, "total_queries": 60},
        "arms": [
            "qwen3_base_zeroshot_nl",
            "qwen3_r75_s1_600_nl",
            "qwen3_r78_nl_inst",
            "qwen2_r76_s1_600_nl",
            "deepseek_r75_sub384_nl",
            "qwen3_r76_2stage_cpu_filter",
            "qwen2_r76_2stage_cpu_filter",
        ],
    }
    (R78_ARTIFACTS / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print("nl_train_720 stats:", json.dumps(train_stats))
    print("nl_eval_60 stats:", json.dumps(eval_stats))
    print("STEP1_R78_OK")


if __name__ == "__main__":
    main()
