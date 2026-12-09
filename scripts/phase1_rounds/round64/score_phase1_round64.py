"""Phase 1 Round 64 Independent CPU Scorer (2-Suite + Complete 4-Suite + Per-Class Six Breakdown)."""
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

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round64-20261129")
R57_LOCK = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round57-20261129\phase1_round57_pre_gt_lock.json")
R59_LOCK = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round59-20261129\phase1_round59_pre_gt_lock.json")
R60_LOCK = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round60-20261129\phase1_round60_pre_gt_lock.json")
R63_LOCK = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round63-20261129\phase1_round63_pre_gt_lock.json")

FICS_DEV6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\sealed_gt\r13_fics_dev6_gt_sealed.json")
NAT6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round08-20261129\sealed_gt\r8_qwen2_natural_gt_sealed.json")
R5_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\sealed_gt\r5_newboard_768_gt_sealed.json")
R6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\sealed_gt\r6_blind_fpic_768_gt_sealed.json")
R4_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round04-20261128\sealed_gt\r4_source_pixel_gt_sealed.json")

TARGETS_64 = (
    "r64_u16_v3_ver8_p48_a65_r58",
    "r64_u16_v4_ver8hr_p45_a60_r55",
    "r64_halo_only_u14_v3_p48",
    "r64_ens10halo_u8_v2_p52",
    "r64_ens10halo_u8only_v3_p50",
    "r64_ens10halo_u14_v3_p48_a65_r58",
    "r64_ens10halo_u16_v3_p48_a65_r58",
    "r64_ens10halohr_u16_v3_p46_a62_r56",
    "r64_ens10halohr_u16_v4_p45_a60_r55",
    "r64_ens10halo_selrare_u16_v3_p47",
    "r64_isp_bridge_u16_v3_fb58",
    "r64_tta12_ens10halohr_selrare_u16_v4",
)


def main() -> None:
    lock64 = json.loads((ART_DIR / "phase1_round64_pre_gt_lock.json").read_text(encoding="utf-8"))
    for k, info in lock64["files"].items():
        assert sha256_file(pathlib.Path(info["path"])) == info["sha256"], f"Lock SHA mismatch: {k}"

    lock57 = json.loads(R57_LOCK.read_text(encoding="utf-8"))
    lock59 = json.loads(R59_LOCK.read_text(encoding="utf-8"))
    lock60 = json.loads(R60_LOCK.read_text(encoding="utf-8"))
    lock63 = json.loads(R63_LOCK.read_text(encoding="utf-8"))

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

    for pref in ("r51_u8_p2_fb60_tta4",):
        fd_r = load_jsonl(pathlib.Path(lock57["reused_locked_files"][f"{pref}_fics_dev6"]["path"]))
        n6_r = load_jsonl(pathlib.Path(lock57["reused_locked_files"][f"{pref}_nat6"]["path"]))
        ex_r = load_jsonl(pathlib.Path(lock57["reused_locked_files"][f"{pref}_fpic_extra6"]["path"]))
        ph_r = load_jsonl(pathlib.Path(lock57["reused_locked_files"][f"{pref}_phone2"]["path"]))
        track1[pref] = _eval2(fd_r, n6_r)
        suite4[pref] = _s4(fd_r, n6_r, ex_r, ph_r)

    for lock_obj, prefs in (
        (lock59, ("r59_tta8_v2_u8_ens8_p52",)),
        (lock60, ("r60_u10_v3_u8only_ens8hr_p50", "r60_u14_v3_ens8_p48_a65_r58", "r60_u14_v4_ens8hr_p45_a60_r55")),
        (lock63, ("r63_tta12_trispec_u14_p52",)),
    ):
        for pref in prefs:
            fd_r = load_jsonl(pathlib.Path(lock_obj["files"][f"{pref}:fics_dev6"]["path"]))
            n6_r = load_jsonl(pathlib.Path(lock_obj["files"][f"{pref}:nat6"]["path"]))
            ex_r = load_jsonl(pathlib.Path(lock_obj["files"][f"{pref}:fpic_extra6"]["path"]))
            ph_r = load_jsonl(pathlib.Path(lock_obj["files"][f"{pref}:phone2"]["path"]))
            track1[pref] = _eval2(fd_r, n6_r)
            suite4[pref] = _s4(fd_r, n6_r, ex_r, ph_r)

    for t in TARGETS_64:
        fd_r = load_jsonl(pathlib.Path(lock64["files"][f"{t}:fics_dev6"]["path"]))
        n6_r = load_jsonl(pathlib.Path(lock64["files"][f"{t}:nat6"]["path"]))
        ex_r = load_jsonl(pathlib.Path(lock64["files"][f"{t}:fpic_extra6"]["path"]))
        ph_r = load_jsonl(pathlib.Path(lock64["files"][f"{t}:phone2"]["path"]))
        track1[t] = _eval2(fd_r, n6_r)
        suite4[t] = _s4(fd_r, n6_r, ex_r, ph_r)

    write_json(ART_DIR / "phase1_round64_score_report.json", {"schema_version": "phase1_round64_score_report_v1", "track1_2suite": track1, "suite4_benchmark": suite4})

    print("--- TRACK 1 (2-SUITE) ---")
    for k, v in track1.items():
        fd, n6 = v["fics_dev6"]["six_class"], v["nat6"]["six_class"]
        print(
            f"{k:38s} | fics F1={fd['f1']:.4f} {fd['tp']:2d}/{fd['fp']:2d}/{fd['fn']:2d} <48={fd['small_lt48_strict_tp']}/{fd['small_lt48_total']} abs={v['fics_dev6']['absent']['fp_boxes']:2d}"
            f" | nat6 F1={n6['f1']:.4f} {n6['tp']:2d}/{n6['fp']:2d}/{n6['fn']:2d} abs={v['nat6']['absent']['fp_boxes']:2d} dup={n6['duplicates']:2d} | gate={v['gate_pass']}"
        )
    print("--- 4-SUITE BENCHMARK ---")
    for k, v in suite4.items():
        fp12, ex, ph = v["fpic12_combined"]["six_class"], v["fpic_extra6"]["six_class"], v["phone2"]["six_class"]
        print(
            f"{k:38s} | fpic12 F1={fp12['f1']:.4f} {fp12['tp']:2d}/{fp12['fp']:2d}/{fp12['fn']:2d} abs={v['fpic12_combined']['absent']['fp_boxes']:2d} dup={fp12['duplicates']:2d}"
            f" | ex6 F1={ex['f1']:.4f} ({ex['tp']:2d}/{ex['fp']:2d}) <48={ex['small_lt48_strict_tp']}/{ex['small_lt48_total']}"
            f" | phone2 F1={ph['f1']:.4f} ({ph['tp']:2d}/{ph['fp']:2d}) abs={v['phone2']['absent']['fp_boxes']:2d} | gate={v['gate_pass']}"
        )
    print("--- PER-CLASS SIX & RARE CLASS BREAKDOWN ---")
    for k in (
        "r60_u14_v3_ens8_p48_a65_r58",
        "r64_u16_v3_ver8_p48_a65_r58",
        "r64_halo_only_u14_v3_p48",
        "r64_ens10halo_u16_v3_p48_a65_r58",
        "r64_ens10halo_selrare_u16_v3_p47",
        "r64_isp_bridge_u16_v3_fb58",
        "r64_tta12_ens10halohr_selrare_u16_v4",
    ):
        pf = track1[k]["per_class_six"]["fics_dev6"]
        pn = track1[k]["per_class_six"]["nat6"]
        print(
            f"{k:38s} | FICS cap={pf['capacitor']['tp']}/{pf['capacitor']['gt']}({pf['capacitor']['pred']}) res={pf['resistor']['tp']}/{pf['resistor']['gt']}({pf['resistor']['pred']}) ind={pf['inductor']['tp']}/{pf['inductor']['gt']}({pf['inductor']['pred']})"
            f" | NAT6 cap={pn['capacitor']['tp']}/{pn['capacitor']['gt']}({pn['capacitor']['pred']}) res={pn['resistor']['tp']}/{pn['resistor']['gt']}({pn['resistor']['pred']}) ind={pn['inductor']['tp']}/{pn['inductor']['gt']} dio={pn['diode']['tp']}/{pn['diode']['gt']} tr={pn['transistor']['tp']}/{pn['transistor']['gt']}"
        )
    print("R64_SCORING_OK")


if __name__ == "__main__":
    main()
