"""Phase 1 Round 52 Independent CPU Scorer (2-Suite + Complete 4-Suite + Per-Class Breakdown)."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Dict

R13_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\scripts"
R18_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round18-20261129\scripts"
R19_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round19-20261129\scripts"
R35_SCRIPTS = r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round35-20261129\scripts"
for p in (R13_SCRIPTS, R18_SCRIPTS, R19_SCRIPTS, R35_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

from score_phase1_round13 import load_jsonl, score_qwen3_suite, sha256_file  # noqa: E402
from score_phase1_round18 import score_model  # noqa: E402
from score_phase1_round19 import eval_track1  # noqa: E402
from score_phase1_round35 import fp_iou_breakdown, per_class_six  # noqa: E402

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round52-20261129")
FICS_DEV6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\sealed_gt\r13_fics_dev6_gt_sealed.json")
NAT6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round08-20261129\sealed_gt\r8_qwen2_natural_gt_sealed.json")
R5_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\sealed_gt\r5_newboard_768_gt_sealed.json")
R6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\sealed_gt\r6_blind_fpic_768_gt_sealed.json")
R4_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round04-20261128\sealed_gt\r4_source_pixel_gt_sealed.json")

TARGETS_4 = (
    "r52_r49_p2_tta4_p55",
    "r52_v2_p1_rot0",
    "r52_v2_p1_tta4",
    "r52_v2_p2_tta4",
    "r52_v2_p2_fb60_tta4",
    "r52_v2_p2_tta4_p55",
    "r52_ens4_p1_rot0",
    "r52_ens4_p2_tta4",
    "r52_ens4_p2_fb60_tta4",
    "r52_ens4_p2_tta4_p55",
    "r52_ens4_p2_fb60_p55",
    "r52_ens4w_p2_tta4_p55",
)


def main() -> None:
    lock = json.loads((ART_DIR / "phase1_round52_pre_gt_lock.json").read_text(encoding="utf-8"))
    for k, info in lock["raw_inference_files"].items():
        assert sha256_file(pathlib.Path(info["path"])) == info["sha256"], f"Lock SHA mismatch: {k}"
    for k, info in lock["reused_locked_files"].items():
        assert sha256_file(pathlib.Path(info["path"])) == info["sha256"], f"Reused lock SHA mismatch: {k}"

    fics_gt = json.loads(FICS_DEV6_GT.read_text(encoding="utf-8"))
    nat6_gt = json.loads(NAT6_GT.read_text(encoding="utf-8"))
    fpic12_gt = {**json.loads(R5_GT.read_text(encoding="utf-8")), **json.loads(R6_GT.read_text(encoding="utf-8"))}
    extra6_gt = {k: v for k, v in fpic12_gt.items() if k not in nat6_gt}
    phone2_gt = {k: v for k, v in json.loads(R4_GT.read_text(encoding="utf-8")).items() if "phone" in k.lower()}

    r5_base = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r5_qwen3_base_new6"]["path"]))
    r6_base = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r6_qwen3_base_r6"]["path"]))
    r4_base = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r4_qwen3_base_highres"]["path"]))
    base_fd = load_jsonl(pathlib.Path(lock["reused_locked_files"]["r13_qwen3_base_fics_dev6"]["path"]))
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

    def _load4(section, prefix):
        return (
            load_jsonl(pathlib.Path(lock[section][f"{prefix}_fics_dev6"]["path"])),
            load_jsonl(pathlib.Path(lock[section][f"{prefix}_nat6"]["path"])),
            load_jsonl(pathlib.Path(lock[section][f"{prefix}_fpic_extra6"]["path"])),
            load_jsonl(pathlib.Path(lock[section][f"{prefix}_phone2"]["path"])),
        )

    track1: Dict[str, Any] = {"bf16_base": _eval2(base_fd, base_n6)}
    suite4: Dict[str, Any] = {"bf16_base": _s4(base_fd, base_n6, base_ex, base_ph)}

    reused_prefs = (
        "r17_armB_step128",
        "r49_s2_ms6c2_ens2_map",
        "r50_ms6c2_refEns_r49ver",
        "r50_quad_refEns_r49ver",
        "r51_u8_p1_r49ver",
        "r51_u8_p2_tta4",
        "r51_u8_p2_fb60_tta4",
        "r51_u8_p1_tta4_p55",
    )
    for pref in reused_prefs:
        fd_r, n6_r, ex_r, ph_r = _load4("reused_locked_files", pref)
        track1[pref] = _eval2(fd_r, n6_r)
        suite4[pref] = _s4(fd_r, n6_r, ex_r, ph_r)

    for t in TARGETS_4:
        fd_r, n6_r, ex_r, ph_r = _load4("raw_inference_files", t)
        track1[t] = _eval2(fd_r, n6_r)
        suite4[t] = _s4(fd_r, n6_r, ex_r, ph_r)

    (ART_DIR / "phase1_round52_qwen3_scores.json").write_text(
        json.dumps({"schema_version": "phase1_round52_qwen3_scores_v1", "track1_2suite": track1, "suite4_benchmark": suite4}, indent=2) + "\n",
        encoding="utf-8",
    )

    print("--- TRACK 1 (2-SUITE) ---")
    for k, v in track1.items():
        fd, n6 = v["fics_dev6"]["six_class"], v["nat6"]["six_class"]
        print(
            f"{k:25s} | fics F1={fd['f1']:.4f} {fd['tp']:2d}/{fd['fp']:2d}/{fd['fn']:2d} <48={fd['small_lt48_strict_tp']}/{fd['small_lt48_total']} abs={v['fics_dev6']['absent']['fp_boxes']:2d}"
            f" | nat6 F1={n6['f1']:.4f} {n6['tp']:2d}/{n6['fp']:2d}/{n6['fn']:2d} abs={v['nat6']['absent']['fp_boxes']:2d} dup={n6['duplicates']:2d} | gate={v['gate_pass']}"
        )
    print("--- 4-SUITE BENCHMARK ---")
    for k, v in suite4.items():
        fp12, ex, ph = v["fpic12_combined"]["six_class"], v["fpic_extra6"]["six_class"], v["phone2"]["six_class"]
        print(
            f"{k:25s} | fpic12 F1={fp12['f1']:.4f} {fp12['tp']:2d}/{fp12['fp']:2d}/{fp12['fn']:2d} abs={v['fpic12_combined']['absent']['fp_boxes']:2d} dup={fp12['duplicates']:2d}"
            f" | ex6 F1={ex['f1']:.4f} ({ex['tp']:2d}/{ex['fp']:2d}) <48={ex['small_lt48_strict_tp']}/{ex['small_lt48_total']}"
            f" | phone2 F1={ph['f1']:.4f} ({ph['tp']:2d}/{ph['fp']:2d}) abs={v['phone2']['absent']['fp_boxes']:2d} | gate={v['gate_pass']}"
        )
    print("--- FICS & NAT6 PER-CLASS BREAKDOWN ---")
    for k in ("r51_u8_p2_tta4", "r52_r49_p2_tta4_p55", "r52_v2_p2_tta4", "r52_ens4_p2_tta4", "r52_ens4_p2_tta4_p55", "r52_ens4_p1_rot0"):
        pf = track1[k]["per_class_six"]["fics_dev6"]
        pn = track1[k]["per_class_six"]["nat6"]
        print(
            f"{k:23s} | fics res={pf['resistor']['tp']}/{pf['resistor']['gt']}({pf['resistor']['pred']}) cap={pf['capacitor']['tp']}/{pf['capacitor']['gt']}({pf['capacitor']['pred']})"
            f" | nat6 cap={pn['capacitor']['tp']}/{pn['capacitor']['gt']}({pn['capacitor']['pred']}) res={pn['resistor']['tp']}/{pn['resistor']['gt']}({pn['resistor']['pred']})"
        )
    print("R52_SCORING_OK")


if __name__ == "__main__":
    main()
