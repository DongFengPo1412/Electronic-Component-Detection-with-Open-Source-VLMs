"""Step 2: Build Project-Wide Physical Family, Kinship & Exposure Ledger (family_ledger.csv)."""
from __future__ import annotations

import collections
import csv
import json
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from guard_r68 import FORBIDDEN_SEALED_BOARDS, assert_not_sealed_path, is_sealed_identifier  # noqa: E402

ART_R68 = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
CACHE_RAW_R68 = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round68-20261213\raw")

FPIC_META_PCB = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-dataset-alignment-20261114\fpic_official\metadata\metadata\pcb.csv")
FPIC_META_CC = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-dataset-alignment-20261114\fpic_official\metadata\metadata\color_checker.csv")
FPIC_SMD_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-dataset-alignment-20261114\fpic_official\smd_annotation\smd_annotation")

R17_AUDIT = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-detection-iteration17-20261124\data_audit\r17_dataset_audit.json")
R22_SCHED = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round22-20261129\train_schedule_qwen3_r22_clean256_dense.json")
R14_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round14-20261129\phase1_round14_frozen_protocol.json")
R15_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round15-20261129\phase1_round15_frozen_protocol.json")
R05_ELIG = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round05-20261128\phase1_round05_eligibility_ledger.json")
R06_MAN = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round06-20261128\phase1_round06_train_eval_manifest.json")
R13_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round13-20261129\phase1_round13_frozen_protocol.json")
R63_PROTO = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round63-20261129\phase1_round63_frozen_protocol.json")
FICS_PROBE = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-final-dev-expansion-20261116\fics_all_candidates_probe.json")
FICS_DEV6_INP = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\qwen3_r13_fics_dev6_inputs_only.json")
FICS_DEV6_GT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-phase1-round13-20261129\sealed_gt\r13_fics_dev6_gt_sealed.json")


def _parse_fpic_csv(csv_path: pathlib.Path) -> List[Dict[str, Any]]:
    assert_not_sealed_path(csv_path)
    out = []
    with csv_path.open("r", encoding="utf-8-sig") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            des = (row.get("Designator") or "").strip()
            nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", row.get("Vertices") or "")]
            if len(nums) < 6:
                continue
            xs, ys = nums[0::2], nums[1::2]
            bb = [min(xs), min(ys), max(xs), max(ys)]
            if bb[2] <= bb[0] or bb[3] <= bb[1] or not des or des == "<EMPTY>" or "unsure" in des.lower():
                continue
            pm = re.match(r"^([A-Za-z]+)", des)
            pref = pm.group(1).upper() if pm else ""
            cls = {"C": "capacitor", "R": "resistor", "L": "inductor", "FB": "inductor", "Q": "transistor", "D": "diode", "U": "ic", "IC": "ic"}.get(pref)
            if cls:
                out.append({"row_idx": idx, "designator": des, "label": cls, "bbox_xyxy": bb})
    return out


def _box_strictly_inside(bb: List[float], win: List[float], margin: float = 4.0) -> bool:
    return win[0] + margin <= bb[0] and win[1] + margin <= bb[1] and bb[2] <= win[2] - margin and bb[3] <= win[3] - margin


def _rect_iou_area(a: List[float], b: List[float]) -> Tuple[float, float]:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter, (inter / ua if ua > 0.0 else 0.0)


def check_fpic_window_overlap() -> Dict[str, Any]:
    r05 = json.loads(R05_ELIG.read_text(encoding="utf-8"))
    r06 = json.loads(R06_MAN.read_text(encoding="utf-8"))
    windows = r05["selected_windows"] + r06["r6_blind_windows"]
    by_board: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for w in windows:
        by_board[w["board_id"]].append(w)

    report: Dict[str, Any] = {}
    for bid, wlist in sorted(by_board.items()):
        csv_p = FPIC_SMD_DIR / f"{bid}_smd.csv"
        assert_not_sealed_path(csv_p)
        six_boxes = _parse_fpic_csv(csv_p)
        geom_overlaps = []
        comp_by_win: Dict[str, Set[int]] = {}
        for w in wlist:
            rect = [float(v) for v in w["raw_crop_xyxy"]]
            hits = {b["row_idx"] for b in six_boxes if _box_strictly_inside(b["bbox_xyxy"], rect, margin=4.0)}
            comp_by_win[w["window_id"]] = hits
        dup_instances = []
        for i in range(len(wlist)):
            for j in range(i + 1, len(wlist)):
                wi, wj = wlist[i], wlist[j]
                inter_area, wiou = _rect_iou_area(wi["raw_crop_xyxy"], wj["raw_crop_xyxy"])
                shared = sorted(comp_by_win[wi["window_id"]] & comp_by_win[wj["window_id"]])
                if inter_area > 0 or shared:
                    geom_overlaps.append({
                        "win_a": wi["window_id"],
                        "win_b": wj["window_id"],
                        "rect_a": wi["raw_crop_xyxy"],
                        "rect_b": wj["raw_crop_xyxy"],
                        "pixel_inter_area": inter_area,
                        "window_iou": round(wiou, 4),
                        "shared_strict_gt_row_indices": shared,
                        "shared_strict_gt_details": [
                            {"row_idx": b["row_idx"], "designator": b["designator"], "label": b["label"]}
                            for b in six_boxes if b["row_idx"] in set(shared)
                        ],
                    })
                    dup_instances.extend(shared)
        report[bid] = {
            "n_windows": len(wlist),
            "sum_window_gt": sum(w["n_gt"] for w in wlist),
            "unique_physical_gt": len(set().union(*comp_by_win.values())),
            "pairwise_overlaps": geom_overlaps,
            "duplicate_physical_gt_count": sum(w["n_gt"] for w in wlist) - len(set().union(*comp_by_win.values())),
        }
    return report


def main() -> None:
    ART_R68.mkdir(parents=True, exist_ok=True)
    CACHE_RAW_R68.mkdir(parents=True, exist_ok=True)

    r17 = json.loads(R17_AUDIT.read_text(encoding="utf-8"))
    r22 = json.loads(R22_SCHED.read_text(encoding="utf-8"))
    r15 = json.loads(R15_PROTO.read_text(encoding="utf-8"))
    r06 = json.loads(R06_MAN.read_text(encoding="utf-8"))
    r13 = json.loads(R13_PROTO.read_text(encoding="utf-8"))
    r63 = json.loads(R63_PROTO.read_text(encoding="utf-8"))
    probe = json.loads(FICS_PROBE.read_text(encoding="utf-8"))

    # R22 physical boards (Qwen3 S1/Refiner/Verifier training pool R22..R67)
    r22_boards: Set[str] = set()
    for st in r22["steps"]:
        for ms in st["micro_steps"]:
            if ms.get("physical_board"):
                r22_boards.add(ms["physical_board"])

    # R15 training boards
    r15_fics = set(r15["train_fics_boards"])
    r15_fpic = set(r15["train_fpic_boards"])
    # R06 training boards
    r06_fics = set(r06["train_fics_boards"])
    # R13 training boards
    r13_fics = set(r13["train_fics_boards"])
    # R63 boards
    r63_fics = set(r63.get("train_fics_boards", r22_boards & {f"s{i}" for i in range(1, 35)}))

    # FICS YOLO R17 pool & R26 targeted training boards
    r17_by_phys: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for b in r17["boards"]:
        r17_by_phys[b["physical_board"]].append(b)
    r26_train_dir = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-detection-iteration26-20261125\datasets\w2_r26_targeted\images\train")
    r26_boards: Set[str] = set()
    if r26_train_dir.is_dir():
        for p in r26_train_dir.iterdir():
            m = re.search(r"_(s\d+)_", p.name)
            if m:
                r26_boards.add(m.group(1))

    # FICS historical 8-board eval
    hist_8board_eval = {
        "s18": "dev_eval_r33_and_earlier",
        "s28": "dev_eval_r33_and_earlier",
        "s29": "unobserved_eval_r33_and_earlier",
        "s27": "unobserved_eval_r33_and_earlier",
        "s4": "expanded_dev_r14_r33",
        "s20": "expanded_dev_r14_r33",
        "s19": "blind_r33_now_sealed",
        "s16": "blind_r33_now_sealed",
    }

    # Check FPIC window overlap
    fpic_win_overlap = check_fpic_window_overlap()

    # Check FPIC metadata
    cc_meta: Dict[str, Dict[str, str]] = {}
    with FPIC_META_CC.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            cc_meta[str(r["id"]).strip()] = dict(r)
    pcb_meta: Dict[str, Dict[str, str]] = {}
    with FPIC_META_PCB.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            pcb_meta[str(r["id"]).strip()] = dict(r)

    # Known FICS kinship clusters (verified by silkscreen & counts; never reading sealed boards!)
    fics_kinship_map = {
        "s5": "FICS_KIN_PI74FCT_S5_S6_S7",
        "s6": "FICS_KIN_PI74FCT_S5_S6_S7",
        "s7": "FICS_KIN_PI74FCT_S5_S6_S7",
        "s14": "FICS_KIN_LATTICE_ISPLSI_S14_S15",
        "s15": "FICS_KIN_LATTICE_ISPLSI_S14_S15",
        "s21": "FICS_KIN_IBM36_S21_S22_S23",
        "s22": "FICS_KIN_IBM36_S21_S22_S23",
        "s23": "FICS_KIN_IBM36_S21_S22_S23",
        "s27": "FICS_KIN_TRACO_TES2N_S27_S28_S29",
        "s28": "FICS_KIN_TRACO_TES2N_S27_S28_S29",
        "s29": "FICS_KIN_TRACO_TES2N_S27_S28_S29",
        "s9": "FICS_OVERLAP_WACV2019_EXCLUDED",
    }

    ledger_rows: List[Dict[str, str]] = []

    def add_row(**kw: Any) -> None:
        ledger_rows.append({k: str(v) for k, v in kw.items()})

    # 1. Populate all 31 FICS-PCB physical boards (s1..s31)
    probe_by_id = {c["board_id"]: c for c in probe["candidates"]}
    for idx in range(1, 32):
        bid = f"s{idx}"
        sealed = bid in FORBIDDEN_SEALED_BOARDS
        kin_grp = fics_kinship_map.get(bid, f"FICS_UNIQ_{bid.upper()}")
        r17_entries = r17_by_phys.get(bid, [])
        sides = [] if sealed else sorted({e.get("board_side_id", bid) for e in r17_entries})
        in_r22 = bid in r22_boards
        in_r15 = bid in r15_fics
        in_r13 = bid in r13_fics
        in_r06 = bid in r06_fics
        in_r26 = bid in r26_boards
        in_yolo_r17 = any(e.get("split") == "train_pool" for e in r17_entries)

        if sealed:
            role = "sealed_holdout_do_not_open"
            seen_meta = "yes_preexisting_registry"
            seen_img = "no_sealed"
            read_gt = "no_sealed"
            grad = "no"
            hsel = "historical_pre_phase1_only" if bid in ("s16", "s19") else "no"
            ruling = f"SEALED HOLD-OUT ({bid}): Zero-touch maintained in R68. Never open image/GT without new user authorization."
            sides_str = "SEALED_UNINSPECTED"
        elif bid in ("s28", "s29", "s30"):
            role = "exposed_dev_regression"
            seen_meta = "yes"
            seen_img = "yes"
            read_gt = "yes"
            grad = f"qwen3_r6={in_r06};qwen3_r22={in_r22};yolo_r26={in_r26}"
            hsel = "yes_fics_dev6_r13_to_r67"
            kin_warn = " [DOWGRADED_KINSHIP_WITH_TRAIN_S27]" if bid in ("s28", "s29") else ""
            ruling = f"EXPOSED DEV REGRESSION (fics_dev6 2 windows). Also exposed in YOLO R17/R26 & Qwen3 R06.{kin_warn} Do not claim as unseen blind test."
            sides_str = ";".join(sides)
        elif bid in r22_boards or in_r13 or in_r15:
            role = "train_pool"
            seen_meta = "yes"
            seen_img = "yes"
            read_gt = "yes"
            grad = f"qwen3_r13={in_r13};r15={in_r15};qwen3_r22_to_r67={in_r22};yolo_r17={in_yolo_r17}"
            hsel = "yes_train"
            ruling = f"EXPOSED TRAIN POOL. {'Used in historical base eval (' + hist_8board_eval[bid] + '); ' if bid in hist_8board_eval else ''}Must remain in train/internal-CV pool only."
            sides_str = ";".join(sides)
        elif bid == "s13":
            role = "no_dslr_microscope_only"
            seen_meta = "yes_readme"
            seen_img = "no"
            read_gt = "no"
            grad = "no"
            hsel = "no"
            ruling = "README notes s13 has NO DSLR images."
            sides_str = "none"
        elif bid == "s9":
            role = "excluded_wacv_overlap"
            seen_meta = "yes"
            seen_img = "yes_pre_phase1"
            read_gt = "yes_pre_phase1"
            grad = "yolo_pre_phase1"
            hsel = "pre_phase1"
            ruling = "Excluded from FICS clean splits due to WACV 2019 overlap."
            sides_str = ";".join(sides)
        else:
            # s1, s2, s3, s4, s5, s6, s7, s11, s17, s20, s23, s31
            in_probe = bid in probe_by_id
            err_msg = probe_by_id.get(bid, {}).get("error", "")
            in_yolo_val = any(e.get("split") == "val_split" for e in r17_entries)
            if bid in ("s1", "s2", "s3", "s4", "s20", "s31"):
                role = "exposed_pre_phase1_or_forbidden_fics"
                seen_img = "yes_pre_phase1"
                read_gt = "yes_pre_phase1"
                grad = "yolo_r17_val" if in_yolo_val else "check_r260_or_pre_phase1"
                hsel = "pre_phase1_dev"
                ruling = f"Marked FORBIDDEN_FICS in R06/R12/R13 (used in pre-Phase1 R1..R260 / R14 / YOLO val_split {in_yolo_val}). Reclassify as exposed dev/regression if local TIF+CSV intact; s11/s14/s15 ZIP error={err_msg}."
            elif bid == "s23":
                role = "candidate_clean_dev_or_cv_kinship_downgraded"
                seen_img = "yes_r17"
                read_gt = "yes_r17"
                grad = f"yolo_r17={in_yolo_r17};qwen3_r22={in_r22}"
                hsel = "no_phase1"
                ruling = "On disk (r17_train_pool; not in R13/R22 Qwen3 TRAIN_FICS), BUT IBM36 kinship with Qwen3 train s21/s22 -> downgrade to train/dev-kinship cluster."
            else:
                # s5, s6, s7, s11, s17
                role = "candidate_unexposed_in_phase1_check_fetch" if not err_msg else "remote_zip_corrupt_in_probe"
                seen_img = "no_in_phase1"
                read_gt = "no_in_phase1"
                grad = "no_in_phase1"
                hsel = "no"
                ruling = f"Not in R17/R22 local cache; probe err={err_msg or 'none'}. Note s5/s6/s7 share same PCB hardware (counts as 1 family if fetched!). s17 appears intact in Trust-Hub probe (88 GT, all 6 classes!)."
            seen_meta = "yes"
            sides_str = ";".join(sides) if sides else "not_cached_locally"

        add_row(
            domain="FICS-PCB-DSLR",
            family_id=kin_grp,
            board_id=bid,
            side_or_views=sides_str,
            source_dataset="UF SCAN Lab FICS-PCB DSLR",
            license_note="Trust-Hub academic public release",
            annotation_scope="full_board_csv" if bid != "s13" else "none",
            seen_metadata=seen_meta,
            seen_image=seen_img,
            read_gt=read_gt,
            used_in_gradient=grad,
            used_in_hparam_selection=hsel,
            zero_touch_sealed=str(sealed),
            r68_role=role,
            r68_ruling=ruling,
        )

    # 2. Populate FPIC boards (all Phase1-exposed + train + local smd_annotation non-sealed inventory)
    # Track sibling product names from pcb.csv
    product_counts = collections.Counter(v.get("product", "n/a").strip() for v in pcb_meta.values() if v.get("product", "n/a").strip() not in ("", "n/a"))
    r21_prot_p = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round21-20261129\phase1_round21_frozen_protocol.json")
    r21_boards = set()
    if r21_prot_p.is_file():
        r21_obj = json.loads(r21_prot_p.read_text(encoding="utf-8"))
        for k in r21_obj:
            if "board" in k and isinstance(r21_obj[k], list):
                for x in r21_obj[k]:
                    if isinstance(x, str) and x.startswith("pcb_"):
                        r21_boards.add(x)

    fpic_tracked = {
        # Exposed eval regression (fpic12_combined = nat6 + fpic_extra6)
        "pcb_33f_cc_11": ("exposed_dev_regression", "nat6 (R05..R67, 3 windows w1..w3, 24 GT)"),
        "pcb_44f_cc_16": ("exposed_dev_regression", "nat6 (R05..R67, 3 windows w1..w3, 47 GT)"),
        "pcb_32f_cc_12": ("exposed_dev_regression", "fpic_extra6 (R06..R67, 3 windows w1..w3, 43 GT)"),
        "pcb_4f_cc_10": ("exposed_dev_regression", "fpic_extra6 (R06..R67, 3 windows w1..w3, 75 GT)"),
        # Exposed early R3/R4 regression & R33
        "pcb_105f_cc_33": ("exposed_early_regression", "R207(YOLO), R03(448px), R04(768px 3 windows)"),
        "pcb_97f_cc_33": ("exposed_early_regression", "R207(YOLO), R03(448px), R04(768px 3 windows)"),
        "pcb_2f_cc_10": ("exposed_r33_hannstar", "R33 HannStar multi-board evaluation"),
        # Qwen3/R15/R21/R22 Train FPIC boards
        "pcb_8f_cc_10": ("train_pool", "R15/R22 train"),
        "pcb_18f_cc_12": ("train_pool", "R15/R22 train (Note: same Cisco product family as 13f/15f/17f!)"),
        "pcb_19f_cc_12": ("train_pool", "R22 train"),
        "pcb_20f_cc_17": ("train_pool", "R15/R22 train"),
        "pcb_40f_cc_21": ("train_pool", "R22 train"),
        "pcb_43f_cc_14": ("train_pool", "R22 train"),
        "pcb_49f_cc_26": ("train_pool", "R24(YOLO), R15/R22 train (same cc_26 lighting session as sealed 48f_cc_26)"),
        "pcb_50f_cc_26": ("train_pool", "R22 train (same cc_26 lighting session as sealed 48f_cc_26)"),
        "pcb_83f_cc_34": ("train_pool", "R33 Lexmark + R22 train"),
        "pcb_87f_cc_33": ("train_pool", "R22 train"),
        "pcb_90f_cc_34": ("train_pool", "R15 train"),
        "pcb_91f_cc_34": ("exposed_r24_yolo", "R24/R25 YOLO eval"),
        "pcb_92f_cc_33": ("exposed_r24_yolo", "R24/R25 YOLO eval"),
        "pcb_98f_cc_33": ("train_pool", "R22 train"),
        # Sealed holdouts (record metadata ONLY, zero file access)
        "pcb_48f_cc_26": ("sealed_holdout_do_not_open", "Reserved sealed FPIC holdout; unfetched/untouched."),
        "pcb_64f_cc_32": ("sealed_holdout_do_not_open", "Reserved sealed FPIC holdout; unfetched/untouched."),
        "pcb_21f_cc_12": ("sealed_holdout_do_not_open", "Reserved sealed FPIC holdout; unfetched/untouched."),
    }
    for bid in sorted(r21_boards):
        if bid not in fpic_tracked and not is_sealed_identifier(bid):
            fpic_tracked[bid] = ("train_pool", "R21 FPIC train pool")

    for bid, (role, desc) in sorted(fpic_tracked.items()):
        sealed = bid in FORBIDDEN_SEALED_BOARDS
        m = re.match(r"pcb_(\d+)[fb]_cc_(\d+)", bid)
        num_id = m.group(1) if m else ""
        cc_id = m.group(2) if m else ""
        prod = pcb_meta.get(num_id, {}).get("product", "unknown") if not sealed else "SEALED_UNREAD"
        cc_info = cc_meta.get(cc_id, {})
        cam_note = f"cc_{cc_id}: {cc_info.get('camera','?')}, ppmm={cc_info.get('ppmm','?')}, note={cc_info.get('notes','')}"
        ov_info = fpic_win_overlap.get(bid)
        ov_str = ""
        if ov_info:
            ov_str = f" | wins={ov_info['n_windows']}, sum_gt={ov_info['sum_window_gt']}, uniq_gt={ov_info['unique_physical_gt']}, dup_gt={ov_info['duplicate_physical_gt_count']}"
        prod_sib = ""
        if not sealed and prod not in ("", "n/a", "unknown") and product_counts[prod] > 1:
            prod_sib = f" [PRODUCT_SIBLINGS_IN_FPIC={product_counts[prod]}: {prod}]"
        fam_key = f"FPIC_{bid}"
        if not sealed and "cisco wic-1dsu-t1" in prod.lower():
            fam_key = "FPIC_KIN_CISCO_WIC_1DSU_T1"

        add_row(
            domain="FPIC-Public",
            family_id=fam_key,
            board_id=bid,
            side_or_views=cam_note + ov_str,
            source_dataset="UF SCAN Lab FPIC (Trust-Hub)",
            license_note="Trust-Hub academic public release",
            annotation_scope="full_board_smd_csv",
            seen_metadata="yes",
            seen_image="no_sealed" if sealed else "yes",
            read_gt="no_sealed" if sealed else "yes",
            used_in_gradient="yes_r15_or_r22_to_r67" if role == "train_pool" else "no",
            used_in_hparam_selection="yes_nat6_ex6" if role == "exposed_dev_regression" else ("no" if sealed else "historical"),
            zero_touch_sealed=str(sealed),
            r68_role=role,
            r68_ruling=f"{desc}. product='{prod}' ({cam_note}){ov_str}{prod_sib}",
        )

    # 3. Phone & WACV/R202 supplementary assets
    for bid, domain, ann_scope, role, ruling in [
        ("proto_phone", "Phone-Public", "partial_cad_support_only_38gt", "exposed_partial_cad_recall_only",
         "38 partial CAD-verified GT boxes on 640px crop. Precision/F1/count error invalid; report conditional recall only."),
        ("las_s0_phone", "Phone-Public", "partial_cad_support_only_24gt", "exposed_partial_cad_recall_only",
         "24 partial CAD-verified GT boxes on 640px crop. Precision/F1/count error invalid; report conditional recall only."),
        ("pcb_wacv_2019", "WACV-2019", "47_views_29_canonical_boards", "exposed_pre_phase1_sft_and_yolo",
         "Used in early SFT (20261024) & YOLO index; overlaps FICS s9. Separate from Phase 1 DSLR test."),
        ("r202_public_3boards", "R202-Public", "448px_only", "exposed_early_regression",
         "xlvdsprosupply, pcb3, pcb40 at 448px only; exposed in R202/R03."),
    ]:
        add_row(
            domain=domain,
            family_id=bid.upper(),
            board_id=bid,
            side_or_views=ann_scope,
            source_dataset=domain,
            license_note="Public / prior project cache",
            annotation_scope=ann_scope,
            seen_metadata="yes",
            seen_image="yes",
            read_gt="yes",
            used_in_gradient="yes_early" if "wacv" in bid else "no",
            used_in_hparam_selection="yes_regression",
            zero_touch_sealed="False",
            r68_role=role,
            r68_ruling=ruling,
        )

    # Write family_ledger.csv
    fieldnames = [
        "domain", "family_id", "board_id", "side_or_views", "source_dataset", "license_note",
        "annotation_scope", "seen_metadata", "seen_image", "read_gt",
        "used_in_gradient", "used_in_hparam_selection", "zero_touch_sealed",
        "r68_role", "r68_ruling",
    ]
    out_csv = ART_R68 / "family_ledger.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(ledger_rows)

    summary = {
        "schema_version": "phase1_round68_family_audit_v1",
        "total_ledger_rows": len(ledger_rows),
        "sealed_holdout_gt_opened": False,
        "fpic12_window_overlap_audit": fpic_win_overlap,
        "fics_kinship_clusters": {
            "s5_s6_s7": "Same hardware family (PI74FCT244/245/541TQA + ALTERA EPM7128SQC100-15)",
            "s14_s15": "Shared Lattice ispLS 2064VE markings",
            "s21_s22_s23": "Shared IBM36 KOREA/JAPAN AMSRC board family",
            "s27_s28_s29": "CRITICAL: Shared TRACO POWER TES 2N-1221 + 220;AHC;8R9 markings; s27 is in Qwen3 TRAIN_FICS while s28 & s29 are in fics_dev6 -> fics_dev6 is downgraded to exposed dev regression!",
            "s9": "Excluded due to WACV 2019 overlap",
        },
        "fpic_cc_explanation": "cc_XX in pcb_<id>f_cc_<cc> denotes FPIC color_checker.csv capture session (camera + lighting + date), NOT shared physical PCB identity! For example, cc_10 is Nikon D850 + blue lamp 100% (explaining why pcb_4f_cc_10 is dimly blue-lit) shared by distinct boards pcb_4f (MSP-EXP430FR2433) and pcb_8f (Dell TG065). Conversely, pcb_13f/15f/16f/17f share the same product (Cisco WIC-1DSU-T1).",
    }
    (CACHE_RAW_R68 / "family_audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("FAMILY_LEDGER_OK rows=", len(ledger_rows))
    for bid, ov in fpic_win_overlap.items():
        print(f"  FPIC overlap {bid}: sum_gt={ov['sum_window_gt']} uniq_gt={ov['unique_physical_gt']} dup_gt={ov['duplicate_physical_gt_count']} pairs={len(ov['pairwise_overlaps'])}")
        for p in ov["pairwise_overlaps"]:
            print(f"    {p['win_a']} <-> {p['win_b']}: area={p['pixel_inter_area']} iou={p['window_iou']} shared_strict_gt={len(p['shared_strict_gt_details'])} -> {p['shared_strict_gt_details']}")


if __name__ == "__main__":
    main()
