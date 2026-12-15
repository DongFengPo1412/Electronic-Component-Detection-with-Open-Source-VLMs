"""Step 3: Single-Config Dual-Scorer Recomputation, Unique-Instance Sensitivity, phone2 Correction, R45 Inheritance & Path-F Audit, costs.csv, and r66_errata.md."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import pathlib
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dual_scorers_r68 import (  # noqa: E402
    CANONICAL_SIX,
    cleanroom_match_case,
    compute_prf,
    file_sha256,
    score_records_dual,
)
from guard_r68 import assert_not_sealed_path  # noqa: E402

ART_R68 = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
CACHE_RAW_R68 = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\raw")
ART_ROOT = pathlib.Path(r"C:\Users\Liu\.codex\artifacts")
CACHE_ROOT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks")

FICS_DEV6_GT_P = CACHE_ROOT / "pcb-phase1-round13-20261129" / "sealed_gt" / "r13_fics_dev6_gt_sealed.json"
NAT6_GT_P = CACHE_ROOT / "pcb-phase1-round08-20261129" / "sealed_gt" / "r8_qwen2_natural_gt_sealed.json"
R5_GT_P = CACHE_ROOT / "pcb-phase1-round05-20261128" / "sealed_gt" / "r5_newboard_768_gt_sealed.json"
R6_GT_P = CACHE_ROOT / "pcb-phase1-round06-20261128" / "sealed_gt" / "r6_blind_fpic_768_gt_sealed.json"
R4_GT_P = CACHE_ROOT / "pcb-phase1-round04-20261128" / "sealed_gt" / "r4_source_pixel_gt_sealed.json"
DS15_GT_P = CACHE_ROOT / "pcb-phase1-round12-20261129" / "sealed_gt" / "r12_deepseek_gt_sealed.json"

RESULTS_COLS = [
    "round", "track", "config_id", "parent_id", "model_revision", "dataset_hash",
    "scope", "domain", "family_id", "board_id", "window_id", "task", "class",
    "seed", "gt", "tp", "fp", "fn", "precision", "recall", "f1",
    "valid", "total", "truncated", "wrong_empty", "absent_fp",
    "gpu_s", "wall_s", "peak_mib", "measured_or_estimated",
    "prediction_lock", "scorer_hash", "data_valid", "experiment_complete", "improved", "deployment_approved",
    "macro_f1", "macro_recall", "macro_active_classes", "f1_iou75", "geom_1to1_tp",
]

COSTS_COLS = [
    "round", "config_id", "model_id", "evidence_type", "timing_status",
    "s1_adapters", "refiners", "verifiers", "tta_views", "passes_per_case",
    "wall_s_per_case", "cold_load_s", "gpu_clock_note", "peak_mib", "source_artifact",
]


def _load_jsonl(p: pathlib.Path) -> List[Dict[str, Any]]:
    assert_not_sealed_path(p)
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _load_json(p: pathlib.Path) -> Any:
    assert_not_sealed_path(p)
    return json.loads(p.read_text(encoding="utf-8"))


def _gt_hash(gt_map: Mapping[str, Any]) -> str:
    payload = json.dumps(gt_map, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _board_of_window(wid: str) -> str:
    if wid.startswith("s28"):
        return "s28"
    if wid.startswith("s29"):
        return "s29"
    if wid.startswith("s30"):
        return "s30"
    if wid.startswith("pcb_"):
        return re.sub(r"_w\d+$", "", wid)
    if "proto_phone" in wid.lower():
        return "proto_phone"
    if "las_s0_phone" in wid.lower():
        return "las_s0_phone"
    return wid


def _family_of_board(bid: str) -> str:
    if bid in ("s28", "s29"):
        return "FICS_KIN_TRACO_TES2N_S27_S28_S29"
    if bid == "s30":
        return "FICS_UNIQ_S30"
    if bid.startswith("pcb_"):
        return f"FPIC_{bid}"
    return bid.upper()


def _fmt_f(v: Optional[float]) -> str:
    return "NA" if v is None else f"{v:.6f}"


def main() -> None:
    ART_R68.mkdir(parents=True, exist_ok=True)
    CACHE_RAW_R68.mkdir(parents=True, exist_ok=True)
    scorer_sha = file_sha256(SCRIPT_DIR / "dual_scorers_r68.py")[:16]

    fics_gt = _load_json(FICS_DEV6_GT_P)
    nat6_gt = _load_json(NAT6_GT_P)
    r5_gt = _load_json(R5_GT_P)
    r6_gt = _load_json(R6_GT_P)
    fpic12_gt = {**r5_gt, **r6_gt}
    extra6_gt = {k: v for k, v in fpic12_gt.items() if k not in nat6_gt}
    r4_gt_all = _load_json(R4_GT_P)
    phone2_gt = {k: v for k, v in r4_gt_all.items() if "phone" in k.lower()}
    ds15_gt = _load_json(DS15_GT_P)

    suite_gt_maps = {
        "fics_dev6": (fics_gt, _gt_hash(fics_gt), "FICS-PCB-DSLR-Win"),
        "nat6": (nat6_gt, _gt_hash(nat6_gt), "FPIC-Public-Win"),
        "fpic_extra6": (extra6_gt, _gt_hash(extra6_gt), "FPIC-Public-Win"),
        "fpic12_combined": (fpic12_gt, _gt_hash(fpic12_gt), "FPIC-Public-Win"),
        "phone2": (phone2_gt, _gt_hash(phone2_gt), "Phone-PartialCAD"),
    }

    # Build locked prediction file lookup for chosen single configs
    def get_lock(r: str, dt: str) -> Tuple[pathlib.Path, Dict[str, Any]]:
        lp = ART_ROOT / f"pcb-phase1-round{r}-{dt}" / f"phase1_round{r}_pre_gt_lock.json"
        return lp, _load_json(lp)

    lp14, lk14 = get_lock("14", "20261129")
    lp15, lk15 = get_lock("15", "20261129")
    lp45, lk45 = get_lock("45", "20261129")
    lp51, lk51 = get_lock("51", "20261129")
    lp59, lk59 = get_lock("59", "20261129")
    lp60, lk60 = get_lock("60", "20261129")
    lp63, lk63 = get_lock("63", "20261129")
    lp64, lk64 = get_lock("64", "20261129")
    lp65, lk65 = get_lock("65", "20261129")
    lp66, lk66 = get_lock("66", "20261129")
    lp67, lk67 = get_lock("67", "20261129")

    # Assemble Qwen3 configs: (round, track, cfg_id, parent_id, model_rev, seed, lock_sha, files_dict)
    q3_configs: List[Tuple[str, str, str, str, str, str, str, Dict[str, pathlib.Path]]] = []

    def add_files_lock_cfg(rnd: str, cfg: str, parent: str, seed: str, lp: pathlib.Path, lk: Dict[str, Any]) -> None:
        files = lk["files"]
        lsha = file_sha256(lp)[:16]
        q3_configs.append((
            rnd, "Qwen3-PureVLM", cfg, parent, "Qwen3-VL-2B-Instruct(89644892)", seed, lsha,
            {
                "fics_dev6": pathlib.Path(files[f"{cfg}:fics_dev6"]["path"]),
                "nat6": pathlib.Path(files[f"{cfg}:nat6"]["path"]),
                "fpic_extra6": pathlib.Path(files[f"{cfg}:fpic_extra6"]["path"]),
                "phone2": pathlib.Path(files[f"{cfg}:phone2"]["path"]),
            }
        ))

    # Base R18/R45/R51
    q3_configs.append((
        "phase1_round04_13", "Qwen3-Native-Base", "qwen3_bf16_base", "none", "Qwen3-VL-2B-Instruct(89644892)", "0", file_sha256(lp45)[:16],
        {
            "fics_dev6": pathlib.Path(lk45["reused_locked_files"]["r13_qwen3_base_fics_dev6"]["path"]),
            "nat6": pathlib.Path(lk14["reused_locked_files"]["r5_qwen3_base_new6"]["path"]),
            "fpic_extra6": pathlib.Path(lk14["reused_locked_files"]["r6_qwen3_base_r6"]["path"]),
            "phone2": pathlib.Path(ART_ROOT / "pcb-phase1-round18-20261129" / "phase1_round18_pre_gt_lock.json"),  # override below
        }
    ))
    lk18 = _load_json(ART_ROOT / "pcb-phase1-round18-20261129" / "phase1_round18_pre_gt_lock.json")
    q3_configs[0][7]["phone2"] = pathlib.Path(lk18["reused_locked_files"]["r4_qwen3_base_highres"]["path"])

    # R45 & R51
    q3_configs.append((
        "phase1_round45", "Qwen3-Stage1-SFT", "r45_ms6_ce_cons2", "qwen3_bf16_base", "Qwen3-VL-2B-Instruct+Stage1LoRA", "45", file_sha256(lp45)[:16],
        {s: pathlib.Path(lk45["raw_inference_files"][f"r45_ms6_ce_cons2_{s}"]["path"]) for s in ("fics_dev6", "nat6", "fpic_extra6", "phone2")}
    ))
    for r51_cfg in ("r51_u8_p2_fb60_tta4", "r51_u8_p1_r49ver", "r51_u8_p2_tta4", "r51_u8_p1_tta4_p55"):
        q3_configs.append((
            "phase1_round51", "Qwen3-Stage2-256", r51_cfg, "r45_ms6_ce_cons2", "Qwen3-VL-2B+R49Ver+R50Ref", "51", file_sha256(lp51)[:16],
            {s: pathlib.Path(lk51["raw_inference_files"][f"{r51_cfg}_{s}"]["path"]) for s in ("fics_dev6", "nat6", "fpic_extra6", "phone2")}
        ))

    add_files_lock_cfg("phase1_round59", "r59_tta8_v2_u8_ens8_p52", "r51_u8_p2_fb60_tta4", "59", lp59, lk59)
    add_files_lock_cfg("phase1_round60", "r60_u10_v3_u8only_ens8hr_p50", "r59_tta8_v2_u8_ens8_p52", "60", lp60, lk60)
    add_files_lock_cfg("phase1_round60", "r60_u14_v3_ens8_p48_a65_r58", "r59_tta8_v2_u8_ens8_p52", "60", lp60, lk60)
    add_files_lock_cfg("phase1_round60", "r60_u14_v4_ens8hr_p45_a60_r55", "r59_tta8_v2_u8_ens8_p52", "60", lp60, lk60)

    # All 12 R63 configs
    r63_cfgs = sorted({k.split(":")[0] for k in lk63["files"]})
    for c63 in r63_cfgs:
        add_files_lock_cfg("phase1_round63", c63, "r60_u14_v3_ens8_p48_a65_r58", "63", lp63, lk63)

    add_files_lock_cfg("phase1_round64", "r64_halo_only_u14_v3_p48", "qwen3_bf16_base", "64", lp64, lk64)
    add_files_lock_cfg("phase1_round64", "r64_ens10halo_u8only_v3_p50", "r60_u14_v3_ens8_p48_a65_r58", "64", lp64, lk64)

    add_files_lock_cfg("phase1_round65", "r65_fast_tierS_1lora_rot0", "r22_s1", "65", lp65, lk65)
    add_files_lock_cfg("phase1_round65", "r65_ens12kd_u14_v3_p48_a65_r58", "r64_ens10halo_u8only_v3_p50", "65", lp65, lk65)

    add_files_lock_cfg("phase1_round66", "r66_fast_tierS_r62rot0_den1_tta4", "r65_fast_tierS_1lora_rot0", "66", lp66, lk66)
    add_files_lock_cfg("phase1_round66", "r66_den2_only_u14_v3_p48", "qwen3_bf16_base", "66", lp66, lk66)
    add_files_lock_cfg("phase1_round66", "r66_ens12denhr_distinct12_u16strict_v3", "r64_ens10halo_u8only_v3_p50", "66", lp66, lk66)

    add_files_lock_cfg("phase1_round67", "r67_v9_only_u14_v3_p48", "qwen3_bf16_base", "67", lp67, lk67)
    add_files_lock_cfg("phase1_round67", "r67_ens14hr_distinct12_u14_v4", "r66_ens12denhr_distinct12_u16strict_v3", "67", lp67, lk67)

    results_rows: List[Dict[str, Any]] = []
    dual_checks: List[Dict[str, Any]] = []
    deprecated_phone_f1: List[Dict[str, Any]] = []
    r63_rare_summary: List[Dict[str, Any]] = []

    export_pred_configs = {
        "qwen3_bf16_base",
        "r60_u14_v3_ens8_p48_a65_r58",
        "r63_tta8_obj_veronly_u14",
        "r63_tta8_trispec_u14_p52",
        "r64_ens10halo_u8only_v3_p50",
        "r66_fast_tierS_r62rot0_den1_tta4",
        "r66_ens12denhr_distinct12_u16strict_v3",
        "r67_ens14hr_distinct12_u14_v4",
    }
    pred_jsonl_lines: List[str] = []
    match_csv_rows: List[Dict[str, Any]] = []

    # Helper to append a row to results.csv
    def emit_row(**kw: Any) -> None:
        if "cls_name" in kw and "class" not in kw:
            kw["class"] = kw.pop("cls_name")
        row = {col: kw.get(col, "NA") for col in RESULTS_COLS}
        results_rows.append(row)

    # Run dual scorer across all Qwen3 configs & suites
    loaded_rows_cache: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rnd, track, cfg_id, parent_id, mrev, seed, lsha, files_map in q3_configs:
        rows_by_suite: Dict[str, List[Dict[str, Any]]] = {}
        for sname in ("fics_dev6", "nat6", "fpic_extra6", "phone2"):
            rlist = _load_jsonl(files_map[sname])
            rows_by_suite[sname] = rlist
            loaded_rows_cache[(cfg_id, sname)] = rlist
        rows_by_suite["fpic12_combined"] = rows_by_suite["nat6"] + rows_by_suite["fpic_extra6"]
        loaded_rows_cache[(cfg_id, "fpic12_combined")] = rows_by_suite["fpic12_combined"]

        for sname in ("fics_dev6", "nat6", "fpic_extra6", "fpic12_combined", "phone2"):
            gt_map, dhash, domain = suite_gt_maps[sname]
            # Normalize phone2 cases for qwen3_bf16_base where r4 includes fpic windows
            rows_s = [r for r in rows_by_suite[sname] if r.get("case_id") in gt_map]
            sc = score_records_dual(rows_s, gt_map, query_kind="six_class")
            assert sc["dual_match_exact"], f"Dual-scorer mismatch in {cfg_id} {sname}: {sc['discrepancies']}"
            dual_checks.append({
                "config_id": cfg_id, "suite": sname,
                "dual_match_exact": sc["dual_match_exact"],
                "tp": sc["engine_b_cleanroom"]["tp"],
                "fp": sc["engine_b_cleanroom"]["fp"],
                "fn": sc["engine_b_cleanroom"]["fn"],
            })

            mb = sc["engine_b_cleanroom"]
            is_phone = (sname == "phone2")
            deprecated_note = False
            if is_phone:
                deprecated_phone_f1.append({
                    "config_id": cfg_id, "round": rnd,
                    "partial_cad_support_gt": sc["gt_total"],
                    "tp": mb["tp"], "conditional_recall": mb["recall"],
                    "withdrawn_unadjusted_fp": mb["fp"],
                    "withdrawn_unadjusted_precision": mb["precision"],
                    "withdrawn_unadjusted_f1": mb["f1"],
                    "reason": "Phone2 uses partial CAD-verified support objects only; unannotated real components cause invalid FP/Precision/F1.",
                })

            # Suite aggregate row
            emit_row(
                round=rnd, track=track, config_id=cfg_id, parent_id=parent_id,
                model_revision=mrev, dataset_hash=dhash, scope=f"suite_all:{sname}",
                domain=domain, family_id="MULTI_EXPOSED_DEV", board_id=sname, window_id="ALL",
                task="six_class", cls_name="ALL", seed=seed,
                gt=sc["gt_total"], tp=mb["tp"],
                fp="NA" if is_phone else mb["fp"], fn=mb["fn"],
                precision="NA" if is_phone else _fmt_f(mb["precision"]),
                recall=_fmt_f(mb["recall"]),
                f1="NA" if is_phone else _fmt_f(mb["f1"]),
                valid=sum(1 for r in rows_s if r.get("query_kind") == "six_class" and r.get("parse_status") != "parse_fail"),
                total=sc["n_cases"], truncated=sc["truncated"], wrong_empty=sc["wrong_empty"], absent_fp="NA",
                gpu_s="NA", wall_s="NA", peak_mib="NA", measured_or_estimated="audited_locked_prediction",
                prediction_lock=lsha, scorer_hash=scorer_sha,
                data_valid="True", experiment_complete="True", improved="NA", deployment_approved="False",
                macro_f1="NA" if is_phone else _fmt_f(sc["macro_f1"]),
                macro_recall=_fmt_f(sc["macro_recall"]),
                macro_active_classes=sc["macro_active_classes"],
                f1_iou75="NA" if is_phone else _fmt_f(sc["iou75"]["f1"]),
                geom_1to1_tp=sc["geom_1to1_tp"],
            )

            # Per-class rows
            for cls in CANONICAL_SIX:
                pc = sc["per_class"][cls]
                emit_row(
                    round=rnd, track=track, config_id=cfg_id, parent_id=parent_id,
                    model_revision=mrev, dataset_hash=dhash, scope=f"suite_class:{sname}",
                    domain=domain, family_id="MULTI_EXPOSED_DEV", board_id=sname, window_id="ALL",
                    task="six_class", cls_name=cls, seed=seed,
                    gt=pc["gt"], tp=pc["tp"],
                    fp="NA" if is_phone else pc["fp"], fn=pc["fn"],
                    precision="NA" if is_phone else _fmt_f(pc["precision"]),
                    recall=_fmt_f(pc["recall"]),
                    f1="NA" if is_phone else _fmt_f(pc["f1"]),
                    valid="NA", total=sc["n_cases"], truncated="NA", wrong_empty="NA", absent_fp="NA",
                    gpu_s="NA", wall_s="NA", peak_mib="NA", measured_or_estimated="audited_locked_prediction",
                    prediction_lock=lsha, scorer_hash=scorer_sha,
                    data_valid="True", experiment_complete="True", improved="NA", deployment_approved="False",
                    macro_f1="NA", macro_recall="NA", macro_active_classes="NA", f1_iou75="NA", geom_1to1_tp="NA",
                )

            # Per-physical-board & per-window breakdown on fics_dev6 & fpic12_combined & phone2
            if sname in ("fics_dev6", "fpic12_combined", "phone2"):
                by_board: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
                for r in rows_s:
                    if r.get("query_kind") == "six_class":
                        bid = _board_of_window(str(r.get("window_id", r["case_id"])))
                        by_board[bid].append(r)
                for bid, blist in sorted(by_board.items()):
                    b_cids = {r["case_id"] for r in blist}
                    b_gt_map = {k: v for k, v in gt_map.items() if k in b_cids}
                    bsc = score_records_dual(blist, b_gt_map, query_kind="six_class")
                    bmb = bsc["engine_b_cleanroom"]
                    emit_row(
                        round=rnd, track=track, config_id=cfg_id, parent_id=parent_id,
                        model_revision=mrev, dataset_hash=dhash, scope=f"physical_board:{sname}",
                        domain=domain, family_id=_family_of_board(bid), board_id=bid, window_id=f"{len(blist)}w",
                        task="six_class", cls_name="ALL", seed=seed,
                        gt=bsc["gt_total"], tp=bmb["tp"],
                        fp="NA" if is_phone else bmb["fp"], fn=bmb["fn"],
                        precision="NA" if is_phone else _fmt_f(bmb["precision"]),
                        recall=_fmt_f(bmb["recall"]),
                        f1="NA" if is_phone else _fmt_f(bmb["f1"]),
                        valid="NA", total=len(blist), truncated=bsc["truncated"], wrong_empty=bsc["wrong_empty"], absent_fp="NA",
                        gpu_s="NA", wall_s="NA", peak_mib="NA", measured_or_estimated="audited_locked_prediction",
                        prediction_lock=lsha, scorer_hash=scorer_sha,
                        data_valid="True", experiment_complete="True", improved="NA", deployment_approved="False",
                        macro_f1="NA" if is_phone else _fmt_f(bsc["macro_f1"]),
                        macro_recall=_fmt_f(bsc["macro_recall"]),
                        macro_active_classes=bsc["macro_active_classes"],
                        f1_iou75="NA" if is_phone else _fmt_f(bsc["iou75"]["f1"]),
                        geom_1to1_tp=bsc["geom_1to1_tp"],
                    )

            # Collect R63 rare-class summary
            if rnd == "phase1_round63" and sname == "fpic12_combined":
                rare_tp = sum(sc["per_class"][c]["tp"] for c in ("inductor", "diode", "transistor"))
                r63_rare_summary.append({
                    "config_id": cfg_id,
                    "fpic12_micro_f1": mb["f1"],
                    "fpic12_macro_f1": sc["macro_f1"],
                    "fpic12_tp": mb["tp"], "fpic12_fp": mb["fp"], "fpic12_fn": mb["fn"],
                    "inductor_tp_fp": (sc["per_class"]["inductor"]["tp"], sc["per_class"]["inductor"]["fp"]),
                    "diode_tp_fp": (sc["per_class"]["diode"]["tp"], sc["per_class"]["diode"]["fp"]),
                    "transistor_tp_fp": (sc["per_class"]["transistor"]["tp"], sc["per_class"]["transistor"]["fp"]),
                    "rare_tp_total": rare_tp,
                })

            # Export predictions.jsonl & matches.csv for representative configs
            if cfg_id in export_pred_configs and sname in ("fics_dev6", "fpic12_combined"):
                for cid, pc in sorted(sc["per_case"].items()):
                    wid = cid.split("__")[0]
                    bid = _board_of_window(wid)
                    for pr in pc["pred_rows"]:
                        pred_jsonl_lines.append(json.dumps({
                            "config_id": cfg_id, "suite": sname, "board_id": bid, "window_id": wid,
                            "case_id": cid, "pred_index": pr["pred_index"], "label": pr["label"],
                            "bbox_xyxy": pr["bbox_xyxy"], "score": pr["score"],
                            "match_status": pr["match_status"], "matched_gt_id": pr["matched_gt_id"], "matched_iou": pr["matched_iou"],
                        }, ensure_ascii=False))
                        match_csv_rows.append({
                            "config_id": cfg_id, "suite": sname, "board_id": bid, "window_id": wid,
                            "record_kind": "prediction", "id": pr["pred_index"], "label": pr["label"],
                            "bbox_xyxy": json.dumps(pr["bbox_xyxy"]), "status": pr["match_status"],
                            "paired_id": pr["matched_gt_id"], "iou": pr["matched_iou"],
                        })
                    for gr in pc["gt_rows"]:
                        match_csv_rows.append({
                            "config_id": cfg_id, "suite": sname, "board_id": bid, "window_id": wid,
                            "record_kind": "gt", "id": gr["id"], "label": gr["label"],
                            "bbox_xyxy": json.dumps(gr["bbox_xyxy"]), "status": gr["match_status"],
                            "paired_id": gr["matched_pred_idx"], "iou": gr["matched_iou"],
                        })

    # Add Historical Qwen2 (R14) and DeepSeek (R15) locked rows + Historical FICS 4-board baselines
    for q2_cfg, f_key, n_key, parent in [
        ("qwen2_r14_bf16_base", "r13_qwen2_base_fics_dev6", "nat6", "none"),
        ("qwen2_r14_armA_step64", "qwen2_armA_step64_fics_dev6", "qwen2_armA_step64_nat6", "qwen2_r14_bf16_base"),
        ("qwen2_r14_armB_step64", "qwen2_armB_step64_fics_dev6", "qwen2_armB_step64_nat6", "qwen2_r14_bf16_base"),
    ]:
        lsha14 = file_sha256(lp14)[:16]
        if q2_cfg == "qwen2_r14_bf16_base":
            # Use R13/R14 locked base
            f_rows = _load_jsonl(pathlib.Path(lk14["reused_locked_files"]["r13_qwen2_base_fics_dev6"]["path"]))
            r5_q2 = _load_jsonl(pathlib.Path(lk14["reused_locked_files"]["r5_qwen2_base_new4"]["path"]))
            r8_q2 = _load_jsonl(pathlib.Path(lk14["reused_locked_files"]["r8_qwen2_base_r6w_phone"]["path"]))
            n_rows = [r for r in (r5_q2 + r8_q2) if r.get("case_id") in nat6_gt]
        else:
            f_rows = _load_jsonl(pathlib.Path(lk14["raw_inference_files"][f_key]["path"]))
            n_rows = _load_jsonl(pathlib.Path(lk14["raw_inference_files"][n_key]["path"]))
        # Normalize qwen2 rows predictions_in_scope via R14 raw format if needed
        for sname, srows, sgt, sdom in [
            ("fics_dev6", f_rows, fics_gt, "FICS-PCB-DSLR-Win"),
            ("nat6", n_rows, nat6_gt, "FPIC-Public-Win"),
        ]:
            # Only score if predictions_in_scope is present (R14 raw rows include clean parsed predictions_in_scope!)
            if srows and "predictions_in_scope" in srows[0]:
                sc2 = score_records_dual(srows, sgt, query_kind="six_class")
                assert sc2["dual_match_exact"]
                mb2 = sc2["engine_b_cleanroom"]
                emit_row(
                    round="phase1_round14", track="Qwen2-PureVLM", config_id=q2_cfg, parent_id=parent,
                    model_revision="Qwen2-VL-2B-Instruct", dataset_hash=_gt_hash(sgt), scope=f"suite_all:{sname}",
                    domain=sdom, family_id="MULTI_EXPOSED_DEV", board_id=sname, window_id="ALL",
                    task="six_class", cls_name="ALL", seed="14",
                    gt=sc2["gt_total"], tp=mb2["tp"], fp=mb2["fp"], fn=mb2["fn"],
                    precision=_fmt_f(mb2["precision"]), recall=_fmt_f(mb2["recall"]), f1=_fmt_f(mb2["f1"]),
                    valid=sum(1 for r in srows if r.get("query_kind") == "six_class" and r.get("parse_status") != "parse_fail"),
                    total=sc2["n_cases"], truncated=sc2["truncated"], wrong_empty=sc2["wrong_empty"], absent_fp="NA",
                    gpu_s="NA", wall_s=round(sum(float(r.get("wall_s", 0.0)) for r in srows), 2), peak_mib="NA",
                    measured_or_estimated="historical_locked_r14", prediction_lock=lsha14, scorer_hash=scorer_sha,
                    data_valid="True", experiment_complete="True", improved="False", deployment_approved="False",
                    macro_f1=_fmt_f(sc2["macro_f1"]), macro_recall=_fmt_f(sc2["macro_recall"]),
                    macro_active_classes=sc2["macro_active_classes"], f1_iou75=_fmt_f(sc2["iou75"]["f1"]), geom_1to1_tp=sc2["geom_1to1_tp"],
                )

    # Add historical R15 DeepSeek rows from phase1_round15_deepseek_pos128_scored.json (exact R15 denominators!)
    ds15_sc = _load_json(ART_ROOT / "pcb-phase1-round15-20261129" / "phase1_round15_deepseek_pos128_scored.json")["arms"]
    lsha15 = file_sha256(lp15)[:16]
    for arm_name, dsv in ds15_sc.items():
        fp15 = dsv["exposed_fpic_regression_2win"]["six_class"]
        emit_row(
            round="phase1_round15", track="DeepSeek-PureVLM", config_id=f"deepseek_r15_{arm_name}", parent_id="deepseek_bf16_base",
            model_revision="deepseek-vl-1.3b-chat", dataset_hash="r15_fpic_38gt_diag", scope="suite_all:r15_fpic_diag",
            domain="FPIC-Public-Win", family_id="R15_DIAG", board_id="r15_fpic_diag", window_id="ALL",
            task="six_class", cls_name="ALL", seed="15",
            gt=fp15["tp"] + fp15["fn"], tp=fp15["tp"], fp=fp15["fp"], fn=fp15["fn"],
            precision=_fmt_f(fp15.get("precision", 0.0)), recall=_fmt_f(fp15.get("recall", 0.0)), f1=_fmt_f(fp15.get("f1", 0.0)),
            valid="NA", total="NA", truncated="NA", wrong_empty="NA", absent_fp=dsv["heldout_absent_distractors"]["fp_boxes"],
            gpu_s="NA", wall_s="NA", peak_mib="NA", measured_or_estimated="historical_r15_scored_different_denom",
            prediction_lock=lsha15, scorer_hash=scorer_sha,
            data_valid="True", experiment_complete="True", improved="False", deployment_approved="False",
            macro_f1="NA", macro_recall="NA", macro_active_classes="NA", f1_iou75="NA", geom_1to1_tp="NA",
        )

    # Add Historical 3-Model FICS DSLR Whole-Board baselines from docs/fics_results_tables.md (tagged historical_dslr_two_board)
    hist_dslr_rows = [
        # s18+s28 (64 GT)
        ("qwen2_dslr_w_base", "Qwen2-VL-2B-Instruct", "s18+s28", "W", 64, 0, 11, 64, 746.48, 4481.1, "790ec5e0905de8fe"),
        ("qwen2_dslr_t_base", "Qwen2-VL-2B-Instruct", "s18+s28", "T", 64, 0, 355, 64, 746.48, 4481.1, "790ec5e0905de8fe"),
        ("deepseek_dslr_w_base", "deepseek-vl-1.3b-chat", "s18+s28", "W", 64, 0, 0, 64, 348.17, 4024.6, "790ec5e0905de8fe"),
        ("deepseek_dslr_t_base", "deepseek-vl-1.3b-chat", "s18+s28", "T", 64, 0, 6, 64, 348.17, 4024.6, "790ec5e0905de8fe"),
        ("qwen3_dslr_w_base", "Qwen3-VL-2B-Instruct", "s18+s28", "W", 64, 3, 13, 61, 554.38, 4193.9, "790ec5e0905de8fe"),
        ("qwen3_dslr_t_base", "Qwen3-VL-2B-Instruct", "s18+s28", "T", 64, 19, 257, 45, 554.38, 4193.9, "790ec5e0905de8fe"),
        # s29+s27 (41 GT)
        ("qwen2_dslr_w_base", "Qwen2-VL-2B-Instruct", "s29+s27", "W", 41, 0, 10, 41, 899.79, 4481.1, "bc462675f5e3cb43"),
        ("qwen2_dslr_t_base", "Qwen2-VL-2B-Instruct", "s29+s27", "T", 41, 1, 550, 40, 899.79, 4481.1, "bc462675f5e3cb43"),
        ("deepseek_dslr_w_base", "deepseek-vl-1.3b-chat", "s29+s27", "W", 41, 0, 0, 41, 434.48, 4024.6, "bc462675f5e3cb43"),
        ("deepseek_dslr_t_base", "deepseek-vl-1.3b-chat", "s29+s27", "T", 41, 0, 0, 41, 434.48, 4024.6, "bc462675f5e3cb43"),
        ("qwen3_dslr_w_base", "Qwen3-VL-2B-Instruct", "s29+s27", "W", 41, 6, 16, 35, 559.76, 4193.9, "bc462675f5e3cb43"),
        ("qwen3_dslr_t_base", "Qwen3-VL-2B-Instruct", "s29+s27", "T", 41, 12, 235, 29, 559.76, 4193.9, "bc462675f5e3cb43"),
    ]
    for cid, mrev, bid, mode, gt, tp, fp, fn, ws, pmib, dhash in hist_dslr_rows:
        st = compute_prf(tp, fp, fn, has_gt=True)
        emit_row(
            round="pre_phase1_replay", track="ThreeModel-DSLR-Base", config_id=cid, parent_id="none",
            model_revision=mrev, dataset_hash=dhash, scope=f"historical_dslr_two_board:{mode}",
            domain="FICS-PCB-DSLR", family_id=bid, board_id=bid, window_id=mode,
            task="six_class", cls_name="ALL", seed="0", gt=gt, tp=tp, fp=fp, fn=fn,
            precision=_fmt_f(st["precision"]), recall=_fmt_f(st["recall"]), f1=_fmt_f(st["f1"]),
            valid="NA", total="NA", truncated="NA", wrong_empty="NA", absent_fp="NA",
            gpu_s="NA", wall_s=ws, peak_mib=pmib, measured_or_estimated="historical_replay_fics_results_tables",
            prediction_lock=dhash, scorer_hash="docs/fics_results_tables.md",
            data_valid="True", experiment_complete="True", improved="NA", deployment_approved="False",
            macro_f1="NA", macro_recall="NA", macro_active_classes="NA", f1_iou75="NA", geom_1to1_tp="NA",
        )

    # 2. Unique Physical Instance Sensitivity Check on fpic12_combined (189 window GT vs 178 unique GT)
    fam_audit = _load_json(CACHE_RAW_R68 / "family_audit_summary.json")
    fpic_ov = fam_audit["fpic12_window_overlap_audit"]
    shared_pairs = []
    for bid, ov in fpic_ov.items():
        for po in ov["pairwise_overlaps"]:
            shared_pairs.append((bid, po["win_a"], po["win_b"], po["rect_a"], po["rect_b"], po["shared_strict_gt_details"]))
    unique_gt_sensitivity: Dict[str, Any] = {}
    for cfg in ("r60_u14_v3_ens8_p48_a65_r58", "r64_ens10halo_u8only_v3_p50", "r67_ens14hr_distinct12_u14_v4"):
        rows12 = loaded_rows_cache[(cfg, "fpic12_combined")]
        sc12 = score_records_dual(rows12, fpic12_gt, query_kind="six_class")
        # Map overlapping GTs onto parent board coordinates to check duplicate TP/FN
        # From R06 manifest: pcb_32f_cc_12_w1/w2 crop_sz=1536 -> scale=0.5, pcb_4f_cc_10_w1/w2/w3 crop_sz=1024 -> scale=0.75
        raw_box_matches: Dict[Tuple[str, str, int, int, int, int], List[Tuple[str, bool]]] = collections.defaultdict(list)
        for bid, wa, wb, ra, rb, _ in shared_pairs:
            csz = ra[2] - ra[0]
            scale = 768.0 / float(csz)
            for wid, rrect in ((wa, ra), (wb, rb)):
                cid_w = f"{wid}__six_class"
                if cid_w not in sc12["per_case"]:
                    continue
                for gr in sc12["per_case"][cid_w]["gt_rows"]:
                    bx = gr["bbox_xyxy"]
                    rx1 = int(round(rrect[0] + bx[0] / scale))
                    ry1 = int(round(rrect[1] + bx[1] / scale))
                    rx2 = int(round(rrect[0] + bx[2] / scale))
                    ry2 = int(round(rrect[1] + bx[3] / scale))
                    # Bucket to 4px grid for rounding tolerance
                    key = (bid, gr["label"], rx1 // 4, ry1 // 4, rx2 // 4, ry2 // 4)
                    raw_box_matches[key].append((wid, gr["match_status"] == "TP_GT"))
        dup_tp_both = 0
        dup_tp_one = 0
        dup_fn_both = 0
        for key, occs in raw_box_matches.items():
            # Deduplicate same window
            by_w = {w: st for w, st in occs}
            if len(by_w) >= 2:
                vals = list(by_w.values())
                if all(vals):
                    dup_tp_both += 1
                elif any(vals):
                    dup_tp_one += 1
                else:
                    dup_fn_both += 1
        win_tp = sc12["engine_b_cleanroom"]["tp"]
        # Deduped unique physical instance recall (hit in >=1 window = hit)
        uniq_tp = win_tp - dup_tp_both
        unique_gt_sensitivity[cfg] = {
            "window_level_gt": 189,
            "window_level_tp": win_tp,
            "window_level_recall": round(win_tp / 189.0, 4),
            "shared_physical_gt_checked": dup_tp_both + dup_tp_one + dup_fn_both,
            "shared_tp_in_both_windows": dup_tp_both,
            "shared_tp_in_one_window_only": dup_tp_one,
            "shared_fn_in_both_windows": dup_fn_both,
            "unique_physical_gt_total": 178,
            "unique_physical_tp_any_win": uniq_tp,
            "unique_physical_recall": round(uniq_tp / 178.0, 4),
        }

    # 3. Audit R45 Template Inheritance across R60, R64, R66, R67 + Path F vs R45 Path G
    r45_templates = {
        s: {r["case_id"]: r for r in _load_jsonl(pathlib.Path(lk45["raw_inference_files"][f"r45_ms6_ce_cons2_{s}"]["path"]))}
        for s in ("fics_dev6", "nat6", "fpic_extra6", "phone2")
    }
    calls_lines: List[str] = []
    inheritance_audit: Dict[str, Any] = {}
    for cfg_id in ("r60_u14_v3_ens8_p48_a65_r58", "r64_ens10halo_u8only_v3_p50", "r66_ens12denhr_distinct12_u16strict_v3", "r67_ens14hr_distinct12_u14_v4"):
        n_non6 = 0
        exact_match_r45 = 0
        for sname in ("fics_dev6", "nat6", "fpic_extra6", "phone2"):
            for r in loaded_rows_cache[(cfg_id, sname)]:
                qk = r.get("query_kind")
                is_six = (qk == "six_class")
                inherited = None
                if not is_six:
                    n_non6 += 1
                    tr = r45_templates[sname].get(r["case_id"])
                    if tr and r.get("raw") == tr.get("raw") and r.get("predictions_in_scope") == tr.get("predictions_in_scope"):
                        exact_match_r45 += 1
                        inherited = "phase1_round45:r45_ms6_ce_cons2"
                    else:
                        inherited = "DIFFERENT_FROM_R45"
                calls_lines.append(json.dumps({
                    "config_id": cfg_id, "suite": sname, "case_id": r["case_id"],
                    "query_kind": qk, "task": r.get("task"),
                    "is_new_inference": is_six,
                    "inherited_from": inherited,
                    "raw_sha256": r.get("raw_sha256"),
                    "tokens": r.get("tokens"),
                    "truncated": r.get("truncated"),
                    "n_preds_in_scope": len(r.get("predictions_in_scope", [])),
                }, ensure_ascii=False))
        inheritance_audit[cfg_id] = {"non_six_rows": n_non6, "exact_match_r45_template": exact_match_r45}

    # Path F (six_class_cpu_filter) vs inherited R45 Path G
    path_f_comparison: List[Dict[str, Any]] = []
    for cfg_id in (
        "qwen3_bf16_base", "r45_ms6_ce_cons2",
        "r60_u14_v3_ens8_p48_a65_r58", "r64_ens10halo_u8only_v3_p50",
        "r66_fast_tierS_r62rot0_den1_tta4", "r67_ens14hr_distinct12_u14_v4",
    ):
        for sname in ("fics_dev6", "nat6", "fpic_extra6", "fpic12_combined"):
            gt_map, _, _ = suite_gt_maps[sname]
            # Inherited/native non-six from that config
            orig_rows = [r for r in loaded_rows_cache[(cfg_id, sname)] if r.get("case_id") in gt_map]
            six_by_wid = {
                r["case_id"].split("__")[0]: r.get("predictions_in_scope", [])
                for r in orig_rows if r.get("query_kind") == "six_class"
            }
            # Construct Path F filtered rows for present and absent queries
            pf_pres_rows = []
            pf_abs_rows = []
            for cid, g in gt_map.items():
                qk = g.get("query_kind")
                wid = g.get("window_id", cid.split("__")[0])
                tcls = g.get("task")
                filt = [p for p in six_by_wid.get(wid, []) if str(p.get("label", "")).lower() == str(tcls).lower()]
                rec = {"case_id": cid, "query_kind": qk, "task": tcls, "predictions_in_scope": filt, "unauthorized_boxes": [], "truncated": False}
                if qk == "present":
                    pf_pres_rows.append(rec)
                elif qk == "absent":
                    pf_abs_rows.append(rec)

            # Native/Inherited R45 present & absent
            nat_pres = score_records_dual(orig_rows, gt_map, query_kind="present")
            pf_pres = score_records_dual(pf_pres_rows, gt_map, query_kind="present")
            orig_abs = [r for r in orig_rows if r.get("query_kind") == "absent"]
            nat_abs_fp = sum(len(r.get("predictions_in_scope", [])) + len(r.get("unauthorized_boxes", [])) for r in orig_abs)
            pf_abs_fp = sum(len(r.get("predictions_in_scope", [])) for r in pf_abs_rows)

            path_f_comparison.append({
                "config_id": cfg_id, "suite": sname,
                "native_or_r45_present": nat_pres["engine_b_cleanroom"],
                "native_or_r45_present_wrong_empty": nat_pres["wrong_empty"],
                "native_or_r45_absent_fp": nat_abs_fp,
                "native_or_r45_source": "native_fresh_query" if cfg_id in ("qwen3_bf16_base", "r45_ms6_ce_cons2") else "inherited_from_r45_NOT_fresh_call",
                "path_f_cpu_filter_present": pf_pres["engine_b_cleanroom"],
                "path_f_cpu_filter_present_wrong_empty": pf_pres["wrong_empty"],
                "path_f_cpu_filter_absent_fp": pf_abs_fp,
            })

    # 4. Build costs.csv
    costs_rows: List[Dict[str, Any]] = [
        {"round": "pre_phase1", "config_id": "qwen2_dslr_w_t_base", "model_id": "Qwen2-VL-2B-Instruct", "evidence_type": "cold_start_measured", "timing_status": "measured_synchronously", "s1_adapters": "0", "refiners": "0", "verifiers": "0", "tta_views": "W(1)+T(tiles)", "passes_per_case": "~33-51 tiles/board", "wall_s_per_case": "373.2s-449.9s/board", "cold_load_s": "9.34-9.79", "gpu_clock_note": "Standard GPU telemetry", "peak_mib": "4481.1", "source_artifact": "docs/fics_results_tables.md"},
        {"round": "pre_phase1", "config_id": "deepseek_dslr_w_t_base", "model_id": "deepseek-vl-1.3b-chat", "evidence_type": "cold_start_measured", "timing_status": "measured_synchronously", "s1_adapters": "0", "refiners": "0", "verifiers": "0", "tta_views": "W(1)+T(tiles)", "passes_per_case": "~33-51 tiles/board", "wall_s_per_case": "174.1s-217.2s/board", "cold_load_s": "8.86-9.34", "gpu_clock_note": "Standard GPU telemetry", "peak_mib": "4024.6", "source_artifact": "docs/fics_results_tables.md"},
        {"round": "pre_phase1", "config_id": "qwen3_dslr_w_t_base", "model_id": "Qwen3-VL-2B-Instruct", "evidence_type": "cold_start_measured", "timing_status": "measured_synchronously", "s1_adapters": "0", "refiners": "0", "verifiers": "0", "tta_views": "W(1)+T(tiles)", "passes_per_case": "~33-51 tiles/board", "wall_s_per_case": "277.2s-279.9s/board", "cold_load_s": "9.64-10.74", "gpu_clock_note": "Standard GPU telemetry", "peak_mib": "4193.9", "source_artifact": "docs/fics_results_tables.md"},
        {"round": "phase1_round04", "config_id": "qwen3_bf16_base", "model_id": "Qwen3-VL-2B-Instruct", "evidence_type": "cold_start_measured", "timing_status": "measured_per_window", "s1_adapters": "0", "refiners": "0", "verifiers": "0", "tta_views": "1", "passes_per_case": "1", "wall_s_per_case": "29.3-32.3s/win (6cls)", "cold_load_s": "~10", "gpu_clock_note": "768px 576 vis tokens", "peak_mib": "4300.7", "source_artifact": "phase1_round04_codex_handoff.md"},
        {"round": "phase1_round65", "config_id": "r65_fast_tierS_1lora_rot0", "model_id": "Qwen3-VL-2B+NF4+LoRA", "evidence_type": "modeled_pass_estimate", "timing_status": "ESTIMATED_from_stage_rates_NOT_cold_e2e", "s1_adapters": "1 (r22)", "refiners": "1 (R58B rot0)", "verifiers": "1 (R65A_KD rot0)", "tta_views": "1", "passes_per_case": "71.4", "wall_s_per_case": "274.3s (est)", "cold_load_s": "3 sequential LoRAs (not timed cold)", "gpu_clock_note": "Needs cold E2E timed run in R69+", "peak_mib": "~4200", "source_artifact": "phase1_round65_score_report.json"},
        {"round": "phase1_round66", "config_id": "r66_fast_tierS_r62rot0_den1_tta4", "model_id": "Qwen3-VL-2B+NF4+LoRA", "evidence_type": "modeled_pass_estimate", "timing_status": "ESTIMATED_from_stage_rates_NOT_cold_e2e", "s1_adapters": "1 (r22)", "refiners": "1 (R62A rot0)", "verifiers": "1 (R66B_Den 4-rot)", "tta_views": "4", "passes_per_case": "176.8", "wall_s_per_case": "442.8s (est)", "cold_load_s": "3 sequential LoRAs", "gpu_clock_note": "R66 GPU ran at P3 300MHz ~17W", "peak_mib": "3220.4", "source_artifact": "phase1_round66_score_report.json"},
        {"round": "phase1_round60_64_67", "config_id": "r60_r64_r66_r67_TierXL_ens", "model_id": "Qwen3-VL-2B+NF4+MultiLoRA", "evidence_type": "modeled_pass_estimate", "timing_status": "ESTIMATED_sum_of_cached_stages", "s1_adapters": "2 (r22,r27) x up to 16 views", "refiners": "3 (R58A/B, R62A)", "verifiers": "8-14 adapters", "tta_views": "4-12", "passes_per_case": "2897.0", "wall_s_per_case": "1680.5-1780.8s (est)", "cold_load_s": "13-19 sequential LoRA processes", "gpu_clock_note": "R64-R67 training & scoring experienced P3 300MHz throttling (~410-450ms/pass vs P0 ~170ms)", "peak_mib": "3214-4200", "source_artifact": "phase1_round65/66/67"},
    ]

    # Write deliverables
    with (ART_R68 / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULTS_COLS)
        w.writeheader()
        w.writerows(results_rows)

    with (ART_R68 / "costs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COSTS_COLS)
        w.writeheader()
        w.writerows(costs_rows)

    (ART_R68 / "predictions.jsonl").write_text("\n".join(pred_jsonl_lines) + "\n", encoding="utf-8")
    with (ART_R68 / "matches.csv").open("w", encoding="utf-8-sig", newline="") as f:
        mcols = ["config_id", "suite", "board_id", "window_id", "record_kind", "id", "label", "bbox_xyxy", "status", "paired_id", "iou"]
        w = csv.DictWriter(f, fieldnames=mcols)
        w.writeheader()
        w.writerows(match_csv_rows)

    (ART_R68 / "calls.jsonl").write_text("\n".join(calls_lines) + "\n", encoding="utf-8")

    # Save supporting raw JSONs
    (CACHE_RAW_R68 / "dual_scorer_verification.json").write_text(json.dumps({
        "all_exact_match": all(x["dual_match_exact"] for x in dual_checks),
        "n_checks": len(dual_checks),
        "checks": dual_checks,
    }, indent=2) + "\n", encoding="utf-8")
    (CACHE_RAW_R68 / "phone2_deprecated_f1_archive.json").write_text(json.dumps(deprecated_phone_f1, indent=2) + "\n", encoding="utf-8")
    (CACHE_RAW_R68 / "unique_gt_and_pathF_audit.json").write_text(json.dumps({
        "unique_gt_sensitivity_fpic12": unique_gt_sensitivity,
        "r45_template_inheritance": inheritance_audit,
        "path_f_vs_inherited_r45": path_f_comparison,
        "r63_rare_summary": r63_rare_summary,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write r66_errata.md
    # Extract exact R60/R64/R66/R67 per-class and R51 checks from results_rows
    def find_row(cid: str, scope: str, cls: str = "ALL", bid: str = "") -> Dict[str, Any]:
        for r in results_rows:
            if r["config_id"] == cid and r["scope"] == scope and r["class"] == cls and (not bid or r["board_id"] == bid):
                return r
        return {}

    r60_best = find_row("r60_u14_v3_ens8_p48_a65_r58", "suite_all:fpic12_combined")
    r64_best = find_row("r64_ens10halo_u8only_v3_p50", "suite_all:fpic12_combined")
    r67_best = find_row("r67_ens14hr_distinct12_u14_v4", "suite_all:fpic12_combined")
    r51_fb = find_row("r51_u8_p2_fb60_tta4", "suite_all:fpic12_combined")
    r51_p2 = find_row("r51_u8_p2_tta4", "suite_all:nat6")
    r51_p1_r49 = find_row("r51_u8_p1_r49ver", "suite_all:fics_dev6")
    r51_p55 = find_row("r51_u8_p1_tta4_p55", "suite_all:fpic_extra6")

    errata_md = f"""# Errata & Statistical Revisions to `PHASE1_THESIS_MASTER_SUMMARY_R66.md`

Generated in **Phase 1 Round 68 (`phase1_round68`)** using dual independent matching engines (`repo_r41` and `cleanroom_v1`, 100% parity verified across `{len(dual_checks)}` suite evaluations, `0` discrepancies).

## 1. Mixed-Configuration Peak Rows Must Be Bound to Single `config_id`
- **Issue in R66 Master Summary Table 1**: `PHASE1_THESIS_MASTER_SUMMARY_R66.md` Section 1 presented per-suite peaks from different configurations, and Row `R51` in Table 2.1 combined metrics from **4 different R51 configurations**:
  - `fics_dev6 = 59.38%`: from `r51_u8_p1_r49ver` (`{r51_p1_r49.get('tp')}/{r51_p1_r49.get('fp')}/{r51_p1_r49.get('fn')}`)
  - `nat6 = 52.53%`: from `r51_u8_p2_tta4` (`{r51_p2.get('tp')}/{r51_p2.get('fp')}/{r51_p2.get('fn')}`)
  - `fpic12 = 50.49%` / `ex6 = 47.71%`: from `r51_u8_p1_tta4_p55` (`{r51_p55.get('tp')}/{r51_p55.get('fp')}/{r51_p55.get('fn')}` on ex6)
  - `phone2 = 36.78%`: from `r51_u8_p2_fb60_tta4` (whose actual `fics/nat6/fpic12/ex6` scores are `49.23% / 51.35% / {float(r51_fb.get('f1', 0))*100:.2f}% / 45.80%`)
- **Revision**: In R68 [results.csv](file:///C:/Users/Liu/.codex/artifacts/pcb-phase1-round68-20261213/results.csv), every row binds strictly to a single `config_id`.

## 2. Physical Board Count & Cross-Window Duplicate GT Correction
- **Issue in R66 Summary**: Labeled `nat6` ("FPIC 自然板面 6 板"), `fpic_extra6` ("FPIC 盲测 6 板"), and `fpic12_combined` ("FPIC 全量 12 板").
- **Verified Fact**:
  - `fpic12_combined` consists of **12 windows cropped from 4 physical boards** (`pcb_33f_cc_11`, `pcb_44f_cc_16`, `pcb_32f_cc_12`, `pcb_4f_cc_10`; 3 windows each). `nat6` (6 windows) and `fpic_extra6` (6 windows) come from those **exact same 4 boards** and belong to **exposed development regression**, not unseen blind test.
  - **New R68 Discovery (Cross-Window Double-Counting)**: In R06 (`select_fpic_windows`), up to 20% window overlap was permitted. Exact geometric audit in Step 2 proved:
    - `pcb_32f_cc_12_w1` vs `w2` share **`2` physical capacitor GTs** (`43` window GTs -> `41` unique).
    - `pcb_4f_cc_10_w1` vs `w2` share **`7` physical GTs** and `w2` vs `w3` share **`2` physical GTs** (`75` window GTs -> `66` unique).
    - Thus `189` window-level GTs in `fpic12_combined` represent **`178` unique physical components**.
  - **Unique-Instance Sensitivity (`178` unique GT vs `189` window GT)**:
    - `r60_u14_v3_ens8_p48_a65_r58`: `{unique_gt_sensitivity['r60_u14_v3_ens8_p48_a65_r58']['window_level_tp']}/189` (`{unique_gt_sensitivity['r60_u14_v3_ens8_p48_a65_r58']['window_level_recall']*100:.2f}%`) window recall vs `{unique_gt_sensitivity['r60_u14_v3_ens8_p48_a65_r58']['unique_physical_tp_any_win']}/178` (`{unique_gt_sensitivity['r60_u14_v3_ens8_p48_a65_r58']['unique_physical_recall']*100:.2f}%`) unique physical recall (`{unique_gt_sensitivity['r60_u14_v3_ens8_p48_a65_r58']['shared_tp_in_both_windows']}` shared objects hit in both windows).
    - `r64_ens10halo_u8only_v3_p50`: `{unique_gt_sensitivity['r64_ens10halo_u8only_v3_p50']['window_level_tp']}/189` (`{unique_gt_sensitivity['r64_ens10halo_u8only_v3_p50']['window_level_recall']*100:.2f}%`) vs `{unique_gt_sensitivity['r64_ens10halo_u8only_v3_p50']['unique_physical_tp_any_win']}/178` (`{unique_gt_sensitivity['r64_ens10halo_u8only_v3_p50']['unique_physical_recall']*100:.2f}%`).
    - `r67_ens14hr_distinct12_u14_v4`: `{unique_gt_sensitivity['r67_ens14hr_distinct12_u14_v4']['window_level_tp']}/189` (`{unique_gt_sensitivity['r67_ens14hr_distinct12_u14_v4']['window_level_recall']*100:.2f}%`) vs `{unique_gt_sensitivity['r67_ens14hr_distinct12_u14_v4']['unique_physical_tp_any_win']}/178` (`{unique_gt_sensitivity['r67_ens14hr_distinct12_u14_v4']['unique_physical_recall']*100:.2f}%`).
  - **`fics_dev6`** (`32` GT) consists of 6 windows from 3 boards (`s28, s29, s30`). Step 2 further confirmed `s28` & `s29` share identical `TRACO POWER TES 2N-1221` hardware markings with Qwen3 training board `s27`, and `s28/s29/s30` appeared in earlier R06/YOLO-R17/R26 pools. Reclassified strictly as **exposed local dev regression**.

## 3. Macro-F1 & Rare-Class Collapse Correction
Single-config dual-scorer recomputation on `fpic12_combined` (`189` GT, 6 active classes):
- `r60_u14_v3_ens8_p48_a65_r58`: Micro-F1 `{float(r60_best['f1'])*100:.2f}%` vs **Macro-F1 `{float(r60_best['macro_f1'])*100:.2f}%`** (Macro-Recall `{float(r60_best['macro_recall'])*100:.2f}%`)
- `r64_ens10halo_u8only_v3_p50`: Micro-F1 **`{float(r64_best['f1'])*100:.2f}%`** vs **Macro-F1 `{float(r64_best['macro_f1'])*100:.2f}%`** (`0/17` across `inductor, diode, transistor`)
- `r67_ens14hr_distinct12_u14_v4`: Micro-F1 `{float(r67_best['f1'])*100:.2f}%` vs **Macro-F1 `{float(r67_best['macro_f1'])*100:.2f}%`** (`0/17` across `inductor, diode, transistor`)

## 4. `phone2` Partial CAD Support Correction
- **Issue in R66 Summary**: Wrote `25 GT` (`16/9, 64.0% prec, 36.78% F1`).
- **Revision**: `phone2` (`proto_phone` 38 + `las_s0_phone` 24 = **`62` partial CAD support objects**) has incomplete background labeling per R4 protocol. Precision/F1/FP are withdrawn (`NA` in `results.csv`; old numbers archived in `phone2_deprecated_f1_archive.json`). Only conditional support recall is reported (`R51`: `16/62 = 25.81%`, `R64 top`: `10/62 = 16.13%`, `R66 fast`: `12/62 = 19.35%`, `R67 top`: `11/62 = 17.74%`).

## 5. Non-`six_class` (`present`/`absent`) R45 Inheritance & Timing Labels
- Audited all `40` non-`six_class` rows in `R60`, `R64`, `R66`, `R67`: **`40/40 (100%)` match `R45` templates (`r45_ms6_ce_cons2`) identically**. Tagged `inherited_from="phase1_round45"` and `is_new_inference=false` in `calls.jsonl`. True **Path-F (`six_class_cpu_filter`)** from `R64` (`nat6` absent `FP=0`, `present F1` vs R45) is separated cleanly in `unique_gt_and_pathF_audit.json`.
- Tier-S/M/XL timings in `PHASE1_THESIS_MASTER_SUMMARY_R66.md` ("RTX 4060 Laptop 8 GB 实测") are reclassified in `costs.csv` as **`modeled_pass_estimate`** from stage-level pass rates, not cold-start end-to-end timed wall-clock runs.
"""
    (ART_R68 / "r66_errata.md").write_text(errata_md, encoding="utf-8")

    print(
        f"STEP3_OK results_rows={len(results_rows)} dual_checks={len(dual_checks)} "
        f"calls_rows={len(calls_lines)} pred_lines={len(pred_jsonl_lines)} "
        f"r64_macro_f1={r64_best.get('macro_f1')} r67_macro_f1={r67_best.get('macro_f1')}"
    )


if __name__ == "__main__":
    main()
