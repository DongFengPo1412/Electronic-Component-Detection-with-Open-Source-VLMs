"""Phase 1 Round 66 Independent CPU Scorer (2-Suite + 4-Suite + Pareto Summary)."""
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

ART_DIR = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round66-20261129")
RAW_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round66-20261129\raw")
R57_LOCK = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round57-20261129\phase1_round57_pre_gt_lock.json")
R59_LOCK = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round59-20261129\phase1_round59_pre_gt_lock.json")
R60_LOCK = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round60-20261129\phase1_round60_pre_gt_lock.json")
R64_LOCK = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round64-20261129\phase1_round64_pre_gt_lock.json")
R65_LOCK = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round65-20261129\phase1_round65_pre_gt_lock.json")

FICS_DEV6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\sealed_gt\r13_fics_dev6_gt_sealed.json")
NAT6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round08-20261129\sealed_gt\r8_qwen2_natural_gt_sealed.json")
R5_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round05-20261128\sealed_gt\r5_newboard_768_gt_sealed.json")
R6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round06-20261128\sealed_gt\r6_blind_fpic_768_gt_sealed.json")
R4_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round04-20261128\sealed_gt\r4_source_pixel_gt_sealed.json")

TARGETS_66 = (
    "r66_fast_tierS_r62rot0_den1_rot0",
    "r66_fast_tierS_r62rot0_den1_tta4",
    "r66_fast_tierS2_dualref0_den1_tta2",
    "r66_fast_tierM_med10_den2_tta4",
    "r66_den1_only_u14_v3_rot0",
    "r66_den2_only_u14_v3_p48",
    "r66_ens12den_u8_v2_p52",
    "r66_ens12denhr_u8only_v3_p50",
    "r66_ens12den_u14_v3_p48_a65_r58",
    "r66_ens12denhr_u14_v4_p45_a60_r55",
    "r66_ens12denhr_distinct12_u14_v4",
    "r66_ens12denhr_distinct12_u16strict_v3",
)


def main() -> None:
    lock66 = json.loads((ART_DIR / "phase1_round66_pre_gt_lock.json").read_text(encoding="utf-8"))
    for k, info in lock66["files"].items():
        assert sha256_file(pathlib.Path(info["path"])) == info["sha256"], f"Lock SHA mismatch: {k}"

    lock57 = json.loads(R57_LOCK.read_text(encoding="utf-8"))
    lock59 = json.loads(R59_LOCK.read_text(encoding="utf-8"))
    lock60 = json.loads(R60_LOCK.read_text(encoding="utf-8"))
    lock64 = json.loads(R64_LOCK.read_text(encoding="utf-8"))
    lock65 = json.loads(R65_LOCK.read_text(encoding="utf-8"))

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
        (lock60, ("r60_u14_v3_ens8_p48_a65_r58", "r60_u14_v4_ens8hr_p45_a60_r55")),
        (lock64, ("r64_halo_only_u14_v3_p48", "r64_ens10halo_u8only_v3_p50")),
        (lock65, ("r65_fast_tierS_1lora_tta4", "r65_kd2_only_u14_v3_p48")),
    ):
        for pref in prefs:
            fd_r = load_jsonl(pathlib.Path(lock_obj["files"][f"{pref}:fics_dev6"]["path"]))
            n6_r = load_jsonl(pathlib.Path(lock_obj["files"][f"{pref}:nat6"]["path"]))
            ex_r = load_jsonl(pathlib.Path(lock_obj["files"][f"{pref}:fpic_extra6"]["path"]))
            ph_r = load_jsonl(pathlib.Path(lock_obj["files"][f"{pref}:phone2"]["path"]))
            track1[pref] = _eval2(fd_r, n6_r)
            suite4[pref] = _s4(fd_r, n6_r, ex_r, ph_r)

    for t in TARGETS_66:
        fd_r = load_jsonl(pathlib.Path(lock66["files"][f"{t}:fics_dev6"]["path"]))
        n6_r = load_jsonl(pathlib.Path(lock66["files"][f"{t}:nat6"]["path"]))
        ex_r = load_jsonl(pathlib.Path(lock66["files"][f"{t}:fpic_extra6"]["path"]))
        ph_r = load_jsonl(pathlib.Path(lock66["files"][f"{t}:phone2"]["path"]))
        track1[t] = _eval2(fd_r, n6_r)
        suite4[t] = _s4(fd_r, n6_r, ex_r, ph_r)

    tsum = json.loads((RAW_DIR / "stage1_qwen3_r66_ver8_denoise_scores.json").read_text(encoding="utf-8"))["timing_summary"]
    ver_pass_s = float(tsum["armA_single_pass_ms"]) / 1000.0
    fast5_s1_s = sum(v["s1_total_wall_s"] for v in tsum["fast5_s1_timing"].values()) / 20.0
    fast5_r62_s = sum(tsum["fast5_r62_wall_by_suite"].values()) / 20.0
    fast5_r58_s = sum(tsum["fast5_r58_wall_by_suite"].values()) / 20.0
    med10_s1_s = sum(v["s1_total_wall_s"] for v in tsum["med10_s1_timing"].values()) / 20.0
    med10_ref_s = (fast5_r58_s * 20.0 + sum(tsum["med10_extra_ref_wall_by_suite"].values())) / 20.0
    avg_fast5_cands = 687.0 / 20.0
    avg_med10_cands = 892.0 / 20.0
    avg_heavy_cands = 1015.0 / 20.0
    xl_est_s = 120.0 + (avg_heavy_cands * 8.0 * 1.4) + (avg_heavy_cands * 48.0 * ver_pass_s)

    pareto_specs = [
        ("r66_fast_tierS_r62rot0_den1_rot0", 5.0 + avg_fast5_cands * 2, fast5_s1_s + fast5_r62_s + avg_fast5_cands * 0.72 * ver_pass_s),
        ("r66_fast_tierS_r62rot0_den1_tta4", 5.0 + avg_fast5_cands * 5, fast5_s1_s + fast5_r62_s + avg_fast5_cands * 0.72 * 4 * ver_pass_s),
        ("r66_fast_tierS2_dualref0_den1_tta2", 5.0 + avg_fast5_cands * 4, fast5_s1_s + fast5_r58_s + fast5_r62_s + avg_fast5_cands * 0.75 * 2 * ver_pass_s),
        ("r66_fast_tierM_med10_den2_tta4", 10.0 + avg_med10_cands * 10, med10_s1_s + med10_ref_s + avg_med10_cands * 0.65 * 8 * ver_pass_s),
        ("r66_den2_only_u14_v3_p48", 55.0 + avg_heavy_cands * 16, 60.0 + avg_heavy_cands * 8 * 1.4 + avg_heavy_cands * 8 * ver_pass_s),
        ("r66_ens12den_u14_v3_p48_a65_r58", 55.0 + avg_heavy_cands * 56, xl_est_s),
    ]
    pareto_summary: Dict[str, Any] = {}
    for k, passes_pc, est_s in pareto_specs:
        t1, s4 = track1[k], suite4[k]
        pareto_summary[k] = {
            "passes_per_case": round(passes_pc, 1),
            "estimated_wall_s_per_case": round(est_s, 1),
            "speedup_vs_xl": round(xl_est_s / max(1.0, est_s), 2),
            "fics_f1": round(t1["fics_dev6"]["six_class"]["f1"], 4),
            "nat6_f1": round(t1["nat6"]["six_class"]["f1"], 4),
            "fpic12_f1": round(s4["fpic12_combined"]["six_class"]["f1"], 4),
            "ex6_f1": round(s4["fpic_extra6"]["six_class"]["f1"], 4),
            "phone2_f1": round(s4["phone2"]["six_class"]["f1"], 4),
            "gate_pass": t1["gate_pass"] and s4["gate_pass"],
        }

    write_json(
        ART_DIR / "phase1_round66_score_report.json",
        {"schema_version": "phase1_round66_score_report_v1", "pareto_summary": pareto_summary, "track1_2suite": track1, "suite4_benchmark": suite4},
    )

    print("--- TRACK 1 (2-SUITE) ---")
    for k, v in track1.items():
        fd, n6 = v["fics_dev6"]["six_class"], v["nat6"]["six_class"]
        print(
            f"{k:40s} | fics F1={fd['f1']:.4f} {fd['tp']:2d}/{fd['fp']:2d}/{fd['fn']:2d} <48={fd['small_lt48_strict_tp']}/{fd['small_lt48_total']} abs={v['fics_dev6']['absent']['fp_boxes']:2d}"
            f" | nat6 F1={n6['f1']:.4f} {n6['tp']:2d}/{n6['fp']:2d}/{n6['fn']:2d} abs={v['nat6']['absent']['fp_boxes']:2d} dup={n6['duplicates']:2d} | gate={v['gate_pass']}"
        )
    print("--- 4-SUITE BENCHMARK ---")
    for k, v in suite4.items():
        fp12, ex, ph = v["fpic12_combined"]["six_class"], v["fpic_extra6"]["six_class"], v["phone2"]["six_class"]
        print(
            f"{k:40s} | fpic12 F1={fp12['f1']:.4f} {fp12['tp']:2d}/{fp12['fp']:2d}/{fp12['fn']:2d} abs={v['fpic12_combined']['absent']['fp_boxes']:2d} dup={fp12['duplicates']:2d}"
            f" | ex6 F1={ex['f1']:.4f} ({ex['tp']:2d}/{ex['fp']:2d}) <48={ex['small_lt48_strict_tp']}/{ex['small_lt48_total']}"
            f" | phone2 F1={ph['f1']:.4f} ({ph['tp']:2d}/{ph['fp']:2d}) abs={v['phone2']['absent']['fp_boxes']:2d} | gate={v['gate_pass']}"
        )
    print("--- PARETO ACCURACY-LATENCY FRONTIER (R66) ---")
    for k, pv in pareto_summary.items():
        print(
            f"{k:40s} | passes={pv['passes_per_case']:6.1f} wall={pv['estimated_wall_s_per_case']:6.1f}s ({pv['speedup_vs_xl']:5.2f}x)"
            f" | fics={pv['fics_f1']:.4f} nat6={pv['nat6_f1']:.4f} fpic12={pv['fpic12_f1']:.4f} ex6={pv['ex6_f1']:.4f} phone2={pv['phone2_f1']:.4f}"
        )
    print("R66_SCORING_OK")


if __name__ == "__main__":
    main()
