"""Phase 1 Round 58 Independent CPU Scorer (2-Suite + Complete 4-Suite + Near-Miss/Cap/Res)."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Dict

R12_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round12-20261129\scripts"
R13_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\scripts"
R18_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\scripts"
R19_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\scripts"
R35_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round35-20261129\scripts"
for p in (R12_SCRIPTS, R13_SCRIPTS, R18_SCRIPTS, R19_SCRIPTS, R35_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_phase1_round12_protocol import write_json  # noqa: E402
from score_phase1_round13 import load_jsonl, score_qwen3_suite, sha256_file  # noqa: E402
from score_phase1_round18 import score_model  # noqa: E402
from score_phase1_round19 import eval_track1  # noqa: E402
from score_phase1_round35 import fp_iou_breakdown, per_class_six  # noqa: E402

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round58-20261129")
R57_LOCK = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round57-20261129\phase1_round57_pre_gt_lock.json")

FICS_DEV6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\sealed_gt\r13_fics_dev6_gt_sealed.json")
NAT6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round08-20261129\sealed_gt\r8_qwen2_natural_gt_sealed.json")
R5_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\sealed_gt\r5_newboard_768_gt_sealed.json")
R6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\sealed_gt\r6_blind_fpic_768_gt_sealed.json")
R4_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round04-20261128\sealed_gt\r4_source_pixel_gt_sealed.json")

TARGETS_58 = (
    "r58_ref384_u8_ens6_p55",
    "r58_ref384_u10_ens6_a70",
    "r58_ref384_u8_ens8_p55",
    "r58_ref384_u10_ens8_a70",
    "r58_grand6x6_u8_p55",
    "r58_grand6x6_u10_a70",
    "r58_grand6x8_u8_p55",
    "r58_grand6x8_u8_p52",
    "r58_grand6x8_u10_a70",
    "r58_grand6x8_u10_p52_a68",
    "r58_grand6x8_u8_wbf_p55",
    "r58_grand6x8_u10_wbf_a70",
)


def main() -> None:
    lock58 = json.loads((ART_DIR / "phase1_round58_pre_gt_lock.json").read_text(encoding="utf-8"))
    for k, info in lock58["files"].items():
        assert sha256_file(pathlib.Path(info["path"])) == info["sha256"], f"Lock SHA mismatch: {k}"

    lock57 = json.loads(R57_LOCK.read_text(encoding="utf-8"))
    for k, info in lock57["reused_locked_files"].items():
        assert sha256_file(pathlib.Path(info["path"])) == info["sha256"], f"R57 reused lock SHA mismatch: {k}"

    fics_gt = json.loads(FICS_DEV6_GT.read_text(encoding="utf-8"))
    nat6_gt = json.loads(NAT6_GT.read_text(encoding="utf-8"))
    fpic12_gt = {**json.loads(R5_GT.read_text(encoding="utf-8")), **json.loads(R6_GT.read_text(encoding="utf-8"))}
    extra6_gt = {k: v for k, v in fpic12_gt.items() if k not in nat6_gt}
    phone2_gt = {k: v for k, v in json.loads(R4_GT.read_text(encoding="utf-8")).items() if "phone" in k.lower()}

    r5_base = load_jsonl(pathlib.Path(lock57["reused_locked_files"]["r5_qwen3_base_new6"]["path"]))
    r6_base = load_jsonl(pathlib.Path(lock57["reused_locked_files"]["r6_qwen3_base_r6"]["path"]))
    r4_base = load_jsonl(pathlib.Path(lock57["reused_locked_files"]["r4_qwen3_base_highres"]["path"]))
    base_fd = load_jsonl(pathlib.Path(lock57["reused_locked_files"]["r13_qwen3_base_fics_dev6"]["path"]))
    base_n6 = [r for r in (r5_base + r6_base) if r["case_id"] in nat6_gt]
    base_ex = [r for r in (r5_base + r6_base) if r["case_id"] in extra6_gt]
    base_ph = [r for r in r4_base if r["case_id"] in phone2_gt]
    base_fd_sc = score_qwen3_suite(base_fd, fics_gt)

    def _eval2(fd_rows, n6_rows):
        res = eval_track1(fd_rows, n6_rows, fics_gt, nat6_gt, base_fd_sc)
        res["per_class_six"] = {"fics_dev6": per_class_six(fd_rows, fics_gt), "nat6": per_class_six(n6_rows, nat6_gt)}
        res["fp_breakdown"] = {"fics_dev6": fp_iou_breakdown(fd_rows, fics_gt), "nat6": fp_iou_breakdown(n6_rows, nat6_gt)}
        return res

    def _s4(fd_rows, n6_rows, ex_rows, ph_rows):
        return score_model(fd_rows, n6_rows, ex_rows, ph_rows, fics_gt, nat6_gt, extra6_gt, fpic12_gt, phone2_gt, base_fd_sc)

    track1: Dict[str, Any] = {"bf16_base": _eval2(base_fd, base_n6)}
    suite4: Dict[str, Any] = {"bf16_base": _s4(base_fd, base_n6, base_ex, base_ph)}

    for sec, pref in (
        ("reused_locked_files", "r51_u8_p2_fb60_tta4"),
        ("reused_locked_files", "r55_ens6_u8_p2_p55"),
        ("reused_locked_files", "r55_ens6_u10_p2_asym70"),
        ("reused_locked_files", "r56_dual50_ens4_u10_p50"),
        ("raw_inference_files", "r57_v384_u8_p55"),
        ("raw_inference_files", "r57_ens8_u8_p52"),
    ):
        fd_r = load_jsonl(pathlib.Path(lock57[sec][f"{pref}_fics_dev6"]["path"]))
        n6_r = load_jsonl(pathlib.Path(lock57[sec][f"{pref}_nat6"]["path"]))
        ex_r = load_jsonl(pathlib.Path(lock57[sec][f"{pref}_fpic_extra6"]["path"]))
        ph_r = load_jsonl(pathlib.Path(lock57[sec][f"{pref}_phone2"]["path"]))
        track1[pref] = _eval2(fd_r, n6_r)
        suite4[pref] = _s4(fd_r, n6_r, ex_r, ph_r)

    for t in TARGETS_58:
        fd_r = load_jsonl(pathlib.Path(lock58["files"][f"{t}:fics_dev6"]["path"]))
        n6_r = load_jsonl(pathlib.Path(lock58["files"][f"{t}:nat6"]["path"]))
        ex_r = load_jsonl(pathlib.Path(lock58["files"][f"{t}:fpic_extra6"]["path"]))
        ph_r = load_jsonl(pathlib.Path(lock58["files"][f"{t}:phone2"]["path"]))
        track1[t] = _eval2(fd_r, n6_r)
        suite4[t] = _s4(fd_r, n6_r, ex_r, ph_r)

    write_json(ART_DIR / "phase1_round58_score_report.json", {"schema_version": "phase1_round58_score_report_v1", "track1_2suite": track1, "suite4_benchmark": suite4})

    print("--- TRACK 1 (2-SUITE) ---")
    for k, v in track1.items():
        fd, n6 = v["fics_dev6"]["six_class"], v["nat6"]["six_class"]
        print(
            f"{k:28s} | fics F1={fd['f1']:.4f} {fd['tp']:2d}/{fd['fp']:2d}/{fd['fn']:2d} <48={fd['small_lt48_strict_tp']}/{fd['small_lt48_total']} abs={v['fics_dev6']['absent']['fp_boxes']:2d}"
            f" | nat6 F1={n6['f1']:.4f} {n6['tp']:2d}/{n6['fp']:2d}/{n6['fn']:2d} abs={v['nat6']['absent']['fp_boxes']:2d} dup={n6['duplicates']:2d} | gate={v['gate_pass']}"
        )
    print("--- 4-SUITE BENCHMARK ---")
    for k, v in suite4.items():
        fp12, ex, ph = v["fpic12_combined"]["six_class"], v["fpic_extra6"]["six_class"], v["phone2"]["six_class"]
        print(
            f"{k:28s} | fpic12 F1={fp12['f1']:.4f} {fp12['tp']:2d}/{fp12['fp']:2d}/{fp12['fn']:2d} abs={v['fpic12_combined']['absent']['fp_boxes']:2d} dup={fp12['duplicates']:2d}"
            f" | ex6 F1={ex['f1']:.4f} ({ex['tp']:2d}/{ex['fp']:2d}) <48={ex['small_lt48_strict_tp']}/{ex['small_lt48_total']}"
            f" | phone2 F1={ph['f1']:.4f} ({ph['tp']:2d}/{ph['fp']:2d}) abs={v['phone2']['absent']['fp_boxes']:2d} | gate={v['gate_pass']}"
        )
    print("--- NAT6 NEAR-MISS & CAP/RES ---")
    for k in ("r55_ens6_u10_p2_asym70", "r57_ens8_u8_p52", "r58_ref384_u10_ens8_a70", "r58_grand6x8_u8_p55", "r58_grand6x8_u10_a70", "r58_grand6x8_u10_p52_a68"):
        pn = track1[k]["per_class_six"]["nat6"]
        nm = track1[k]["fp_breakdown"]["nat6"]["six_fp_iou"]["near_0.3_0.5"]
        print(f"{k:28s} | near_0.3_0.5={nm:2d} | cap={pn['capacitor']['tp']}/{pn['capacitor']['gt']}({pn['capacitor']['pred']}) res={pn['resistor']['tp']}/{pn['resistor']['gt']}({pn['resistor']['pred']})")
    print("R58_SCORING_OK")


if __name__ == "__main__":
    main()
