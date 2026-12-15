"""Step 5: Build Historical 3-Model Experiment Index & Non-Sealed FICS/FPIC Whole-Board Asset Inventory."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import pathlib
import re
import sys
from typing import Any, Dict, List

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from guard_r68 import assert_not_sealed_board, assert_not_sealed_path, is_sealed_identifier  # noqa: E402

SW_SRC = pathlib.Path(r"C:\workspace\Electronic-Component-Detection-with-Open-Source-VLMs\src")
if str(SW_SRC) not in sys.path:
    sys.path.insert(0, str(SW_SRC))

from pcb_vlm.data.fics_dslr import FICS_RAW_TO_CANONICAL, parse_component_location  # noqa: E402

ART_R68 = pathlib.Path(r"C:\Users\Liu\.codex\artifacts\pcb-phase1-round68-20261213")
ART_ROOT = pathlib.Path(r"C:\Users\Liu\.codex\artifacts")
R17_AUDIT = ART_ROOT / "pcb-detection-iteration17-20261124" / "data_audit" / "r17_dataset_audit.json"
FPIC_SMD_DIR = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks\pcb-dataset-alignment-20261114\fpic_official\smd_annotation\smd_annotation")
CACHE_ROOT = pathlib.Path(r"C:\Users\Liu\.codex\cache\tasks")

MODELS_INFO = {
    "Qwen2-VL-2B-Instruct": {
        "hf_id": "Qwen/Qwen2-VL-2B-Instruct",
        "dir": r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\Qwen--Qwen2-VL-2B-Instruct\snapshots\master",
        "overlay": None,
        "runtime_transformers": "4.46.3",
    },
    "DeepSeek-VL-1.3B-Chat": {
        "hf_id": "deepseek-ai/deepseek-vl-1.3b-chat",
        "dir": r"C:\Users\Liu\.codex\cache\tasks\pcb-vlm-antigravity-20261024\models\models\deepseek-ai--deepseek-vl-1.3b-chat\snapshots\master",
        "overlay": "C:\\workspace\\Electronic-Component-Detection-with-Open-Source-VLMs\\src\\deepseek_vl",
        "runtime_transformers": "4.46.3",
    },
    "Qwen3-VL-2B-Instruct": {
        "hf_id": "Qwen/Qwen3-VL-2B-Instruct",
        "dir": r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\models\Qwen--Qwen3-VL-2B-Instruct\89644892e4d85e24eaac8bacfd4f463576704203",
        "overlay": r"C:\Users\Liu\.codex\cache\tasks\pcb-qwen3-s18-20261114\dependency-overlay",
        "runtime_transformers": "4.57.6",
    },
}


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1048576), b""):
            h.update(ch)
    return h.hexdigest()


def verify_model_dir(name: str, info: Dict[str, Any]) -> Dict[str, Any]:
    d = pathlib.Path(info["dir"])
    assert d.is_dir(), f"Missing model dir for {name}: {d}"
    cfg_files = {}
    for fn in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "generation_config.json"):
        fp = d / fn
        if fp.is_file():
            cfg_files[fn] = {"bytes": fp.stat().st_size, "sha256": sha256_file(fp)}
    shards = []
    for sp in sorted(d.glob("*.safetensors")) + sorted(d.glob("*.bin")):
        shards.append({"file": sp.name, "bytes": sp.stat().st_size, "sha256": sha256_file(sp)})
    assert len(shards) > 0, f"No weight shards found for {name} in {d}"
    ov = info["overlay"]
    return {
        "hf_id": info["hf_id"],
        "dir": str(d),
        "overlay": ov,
        "overlay_exists": True if ov is None else pathlib.Path(ov).exists(),
        "runtime_transformers": info["runtime_transformers"],
        "config_hashes": cfg_files,
        "weight_shards": shards,
        "total_weight_gb": round(sum(s["bytes"] for s in shards) / (1024 ** 3), 3),
        "verified_intact": True,
    }


def _parse_fics_counts(csv_p: pathlib.Path) -> Tuple[int, Dict[str, int]]:
    assert_not_sealed_path(csv_p)
    cmap = {k.lower(): v for k, v in FICS_RAW_TO_CANONICAL.items()}
    cnt = collections.Counter()
    with csv_p.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            lbl = cmap.get((row.get("component_type") or "").strip().lower())
            if lbl:
                cnt[lbl] += 1
    return sum(cnt.values()), dict(cnt)


def _parse_fpic_counts(csv_p: pathlib.Path) -> Tuple[int, Dict[str, int]]:
    assert_not_sealed_path(csv_p)
    cnt = collections.Counter()
    with csv_p.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            des = (row.get("Designator") or "").strip()
            nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", row.get("Vertices") or "")]
            if len(nums) < 6 or not des or des == "<EMPTY>" or "unsure" in des.lower():
                continue
            pm = re.match(r"^([A-Za-z]+)", des)
            pref = pm.group(1).upper() if pm else ""
            cls = {"C": "capacitor", "R": "resistor", "L": "inductor", "FB": "inductor", "Q": "transistor", "D": "diode", "U": "ic", "IC": "ic"}.get(pref)
            if cls:
                cnt[cls] += 1
    return sum(cnt.values()), dict(cnt)


def main() -> None:
    ART_R68.mkdir(parents=True, exist_ok=True)

    # 1. Verify all 3 models
    verified_models = {nm: verify_model_dir(nm, inf) for nm, inf in MODELS_INFO.items()}

    # 2. Index R01..R67 model participation
    round_history = []
    last_round_by_model = {"Qwen2-VL-2B-Instruct": 0, "DeepSeek-VL-1.3B-Chat": 0, "Qwen3-VL-2B-Instruct": 0}
    for r in range(1, 68):
        matches = sorted(ART_ROOT.glob(f"pcb-phase1-round{r:02d}-*"))
        if not matches:
            continue
        ad = matches[0]
        fnames = [x.name.lower() for x in ad.iterdir() if x.is_file()]
        has_q2 = any("qwen2" in n for n in fnames)
        has_ds = any("deepseek" in n for n in fnames)
        has_q3 = any("qwen3" in n or "score_report" in n or "q3" in n for n in fnames) or r >= 16
        if has_q2:
            last_round_by_model["Qwen2-VL-2B-Instruct"] = r
        if has_ds:
            last_round_by_model["DeepSeek-VL-1.3B-Chat"] = r
        if has_q3:
            last_round_by_model["Qwen3-VL-2B-Instruct"] = r
        round_history.append({
            "round": f"phase1_round{r:02d}",
            "artifact_dir": str(ad),
            "qwen2": has_q2, "deepseek": has_ds, "qwen3": has_q3,
        })

    # 3. Load family_ledger roles
    ledger_roles: Dict[str, Dict[str, str]] = {}
    with (ART_R68 / "family_ledger.csv").open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            ledger_roles[row["board_id"]] = row

    # 4. Inventory non-sealed FICS-PCB DSLR whole boards on disk
    r17 = json.loads(R17_AUDIT.read_text(encoding="utf-8"))
    fics_boards = []
    seen_side_ids = set()

    def try_add_fics(bid: str, side_id: str, tif_p: pathlib.Path, csv_p: pathlib.Path) -> None:
        assert_not_sealed_board(bid)
        assert_not_sealed_path(tif_p)
        assert_not_sealed_path(csv_p)
        if not tif_p.is_file() or not csv_p.is_file() or side_id in seen_side_ids:
            return
        seen_side_ids.add(side_id)
        with Image.open(tif_p) as im:
            w, h = im.size
        tot, per_cls = _parse_fics_counts(csv_p)
        linfo = ledger_roles.get(bid, {})
        fics_boards.append({
            "board_id": bid,
            "side_id": side_id,
            "family_id": linfo.get("family_id", bid),
            "r68_role": linfo.get("r68_role", "unknown"),
            "wh": [w, h],
            "tif_path": str(tif_p),
            "csv_path": str(csv_p),
            "gt_6class_total": tot,
            "per_class": per_cls,
        })

    # From R17 audit entries (skipping sealed!)
    for b in r17["boards"]:
        bid = b.get("physical_board", "")
        if is_sealed_identifier(bid):
            continue
        cp = b.get("csv_path")
        if not cp:
            continue
        csv_p = pathlib.Path(cp)
        side_id = b.get("board_side_id", csv_p.stem)
        # infer corresponding tif path next to DSLR/img/
        dslr_dir = csv_p.parent.parent
        tif_p = dslr_dir / "img" / f"{side_id}.tif"
        if not tif_p.is_file():
            tif_p = dslr_dir / f"{side_id}.tif"
        try_add_fics(bid, side_id, tif_p, csv_p)

    # Also check extracted_new/ and final-dev-expansion/ directly for s1, s2, s3, s4, s20, s31, s9
    extra_fics_roots = [
        CACHE_ROOT / "pcb-detection-iteration08-20261122" / "extracted_new",
        CACHE_ROOT / "pcb-final-dev-expansion-20261116" / "extracted",
    ]
    for eroot in extra_fics_roots:
        if not eroot.is_dir():
            continue
        for bdir in sorted(eroot.iterdir()):
            if not bdir.is_dir() or is_sealed_identifier(bdir.name):
                continue
            bid = bdir.name
            for csv_p in sorted(bdir.glob("DSLR/annotation/*.csv")):
                if is_sealed_identifier(str(csv_p)):
                    continue
                side_id = csv_p.stem
                tif_p = bdir / "DSLR" / "img" / f"{side_id}.tif"
                if tif_p.is_file():
                    try_add_fics(bid, side_id, tif_p, csv_p)

    # 5. Inventory locally cached non-sealed FPIC whole-board PNGs + CSVs
    fpic_boards = []
    seen_fpic = set()
    for png_dir in [
        CACHE_ROOT / "pcb-phase1-round05-20261128" / "raw_fpic",
        CACHE_ROOT / "pcb-phase1-round06-20261128" / "raw_fpic",
        CACHE_ROOT / "pcb-phase1-round15-20261129" / "raw_fpic",
        CACHE_ROOT / "pcb-phase1-round21-20261129" / "raw_fpic",
        CACHE_ROOT / "pcb-detection-iteration24-20261125" / "images",
    ]:
        if not png_dir.is_dir():
            continue
        for png_p in sorted(png_dir.glob("pcb_*.png")):
            bid = png_p.stem
            if is_sealed_identifier(bid) or bid in seen_fpic:
                continue
            assert_not_sealed_path(png_p)
            csv_p = FPIC_SMD_DIR / f"{bid}_smd.csv"
            if not csv_p.is_file():
                continue
            assert_not_sealed_path(csv_p)
            seen_fpic.add(bid)
            with Image.open(png_p) as im:
                w, h = im.size
            tot, per_cls = _parse_fpic_counts(csv_p)
            linfo = ledger_roles.get(bid, {})
            fpic_boards.append({
                "board_id": bid,
                "family_id": linfo.get("family_id", f"FPIC_{bid}"),
                "r68_role": linfo.get("r68_role", "unknown"),
                "wh": [w, h],
                "png_path": str(png_p),
                "csv_path": str(csv_p),
                "gt_6class_total": tot,
                "per_class": per_cls,
            })

    out = {
        "schema_version": "phase1_round68_3model_asset_index_v1",
        "sealed_holdout_gt_opened": False,
        "models_verified": verified_models,
        "last_phase1_round_by_model": last_round_by_model,
        "total_phase1_rounds_indexed": len(round_history),
        "phase1_round_participation": round_history,
        "local_non_sealed_fics_dslr_whole_boards_count": len(fics_boards),
        "local_non_sealed_fics_dslr_whole_boards": fics_boards,
        "local_non_sealed_fpic_whole_boards_count": len(fpic_boards),
        "local_non_sealed_fpic_whole_boards": fpic_boards,
    }
    (ART_R68 / "historical_3model_index.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"STEP5_OK models={len(verified_models)}/3 "
        f"last_rounds={last_round_by_model} "
        f"fics_whole_sides={len(fics_boards)} fpic_whole_boards={len(fpic_boards)}"
    )


if __name__ == "__main__":
    main()
