#!/usr/bin/env python3
"""Audit aggregated per-board, per-class counts and emit paired comparison JSON.

This tool validates pre-aggregated per-board, per-class detection count tables
(gt, pred, tp, tp75) and computes paired comparisons between a reference method
and a candidate method across matched seeds. It verifies aggregated count
evidence only and cannot recompute raw bounding-box matches from scratch.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

EXPECTED_FIELDS: tuple[str, ...] = (
    "scope",
    "method",
    "seed",
    "board",
    "family",
    "label",
    "gt",
    "pred",
    "tp",
    "tp75",
)

CLASSES: tuple[str, ...] = (
    "capacitor",
    "resistor",
    "inductor",
    "diode",
    "transistor",
    "ic",
)
CLASS_SET: frozenset[str] = frozenset(CLASSES)
FRONT_COHORT_BOARDS: tuple[str, ...] = ("s1_front", "s2_front", "s3_front")


class ValidationError(ValueError):
    """Raised when CSV input or paired-comparison invariants are violated."""


@dataclass(frozen=True, slots=True)
class Row:
    scope: str
    method: str
    seed: int
    board: str
    family: str
    label: str
    gt: int
    pred: int
    tp: int
    tp75: int


def _require_nonempty(raw: str, field: str, line_no: int) -> str:
    if not raw or not raw.strip() or raw != raw.strip():
        raise ValidationError(
            f"Line {line_no}: field '{field}' must be a non-empty trimmed string, got {raw!r}."
        )
    return raw


def _parse_nonneg_int(raw: str, field: str, line_no: int) -> int:
    if not raw or not (raw.isascii() and raw.isdigit()):
        raise ValidationError(
            f"Line {line_no}: field '{field}' must be a non-negative integer, got {raw!r}."
        )
    return int(raw)


def load_and_validate_csv(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load, validate, and index all scopes in an aggregated count CSV file."""
    csv_path = Path(path)
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            header = next(reader, None)
            if header is None:
                raise ValidationError("CSV file is empty (missing header row).")
            if tuple(header) != EXPECTED_FIELDS:
                raise ValidationError(
                    f"Invalid CSV header: expected {list(EXPECTED_FIELDS)}, got {header}."
                )

            rows: list[Row] = []
            for line_no, raw_row in enumerate(reader, start=2):
                if len(raw_row) != len(EXPECTED_FIELDS):
                    raise ValidationError(
                        f"Line {line_no}: expected {len(EXPECTED_FIELDS)} fields, got {len(raw_row)}."
                    )
                scope = _require_nonempty(raw_row[0], "scope", line_no)
                method = _require_nonempty(raw_row[1], "method", line_no)
                seed = _parse_nonneg_int(raw_row[2], "seed", line_no)
                board = _require_nonempty(raw_row[3], "board", line_no)
                family = _require_nonempty(raw_row[4], "family", line_no)
                label = _require_nonempty(raw_row[5], "label", line_no)
                if label not in CLASS_SET:
                    raise ValidationError(
                        f"Line {line_no}: unknown label {label!r}; expected one of {list(CLASSES)}."
                    )
                gt = _parse_nonneg_int(raw_row[6], "gt", line_no)
                pred = _parse_nonneg_int(raw_row[7], "pred", line_no)
                tp = _parse_nonneg_int(raw_row[8], "tp", line_no)
                tp75 = _parse_nonneg_int(raw_row[9], "tp75", line_no)

                limit = min(gt, pred)
                if tp > limit:
                    raise ValidationError(
                        f"Line {line_no}: tp ({tp}) exceeds min(gt={gt}, pred={pred})={limit}."
                    )
                if tp75 > limit:
                    raise ValidationError(
                        f"Line {line_no}: tp75 ({tp75}) exceeds min(gt={gt}, pred={pred})={limit}."
                    )

                rows.append(
                    Row(
                        scope=scope,
                        method=method,
                        seed=seed,
                        board=board,
                        family=family,
                        label=label,
                        gt=gt,
                        pred=pred,
                        tp=tp,
                        tp75=tp75,
                    )
                )
    except OSError as exc:
        raise ValidationError(f"Failed to read CSV file: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValidationError(f"CSV file is not valid UTF-8: {exc}") from exc

    if not rows:
        raise ValidationError("CSV file contains header only and no data rows.")
    return _validate_and_index_rows(rows)


def _validate_and_index_rows(rows: Sequence[Row]) -> dict[str, dict[str, Any]]:
    scopes: dict[str, dict[str, Any]] = {}
    for row in rows:
        scope_data = scopes.setdefault(
            row.scope,
            {
                "board_family": {},
                "gt_map": {},
                "arms": defaultdict(lambda: defaultdict(dict)),
            },
        )

        board_family: dict[str, str] = scope_data["board_family"]
        existing_family = board_family.get(row.board)
        if existing_family is None:
            board_family[row.board] = row.family
        elif existing_family != row.family:
            raise ValidationError(
                f"Scope {row.scope!r}, board {row.board!r}: conflicting families "
                f"{existing_family!r} vs {row.family!r}."
            )

        bl_key = (row.board, row.label)
        gt_map: dict[tuple[str, str], int] = scope_data["gt_map"]
        existing_gt = gt_map.get(bl_key)
        if existing_gt is None:
            gt_map[bl_key] = row.gt
        elif existing_gt != row.gt:
            raise ValidationError(
                f"Scope {row.scope!r}, board {row.board!r}, label {row.label!r}: "
                f"inconsistent gt across arms ({existing_gt} vs {row.gt})."
            )

        cell_map: dict[tuple[str, str], Row] = scope_data["arms"][row.method][row.seed]
        if bl_key in cell_map:
            raise ValidationError(
                f"Duplicate row for (scope={row.scope!r}, method={row.method!r}, "
                f"seed={row.seed}, board={row.board!r}, label={row.label!r})."
            )
        cell_map[bl_key] = row

    for scope_name, scope_data in scopes.items():
        board_family = scope_data["board_family"]
        expected_boards = sorted(board_family)
        expected_grid = {(board, cls) for board in expected_boards for cls in CLASSES}

        present_front = {
            board: board_family[board]
            for board in FRONT_COHORT_BOARDS
            if board in board_family
        }
        if len(set(present_front.values())) > 1:
            raise ValidationError(
                f"Scope {scope_name!r}: boards {list(FRONT_COHORT_BOARDS)} must share "
                f"one family when present, got {present_front}."
            )

        arms: dict[str, dict[int, dict[tuple[str, str], Row]]] = scope_data["arms"]
        for method_name, seed_map in arms.items():
            for seed_val, cell_map in seed_map.items():
                actual_keys = set(cell_map)
                if actual_keys != expected_grid:
                    missing = sorted(expected_grid - actual_keys)
                    raise ValidationError(
                        f"Scope {scope_name!r}, method {method_name!r}, seed {seed_val}: "
                        f"incomplete board x class product; missing {len(missing)} cell(s), "
                        f"e.g. {missing[:5]}."
                    )
        scope_data["arms"] = {m: dict(smap) for m, smap in arms.items()}

    return scopes


def _safe_f1(tp: int, denom: int) -> float | None:
    if denom == 0:
        return None
    val = (2.0 * tp) / denom
    if not math.isfinite(val):
        raise ValidationError("Encountered non-finite F1 value.")
    return val


def _diff_optional(cand: float | None, ref: float | None) -> float | None:
    if cand is None or ref is None:
        return None
    diff = cand - ref
    if not math.isfinite(diff):
        raise ValidationError("Encountered non-finite metric difference.")
    return diff


def _summarize_series(values: Sequence[float | int | None]) -> dict[str, float | None]:
    if not values or any(v is None for v in values):
        return {"mean": None, "sample_std": None}
    nums = [float(v) for v in values if v is not None]
    mean_val = statistics.fmean(nums)
    std_val = statistics.stdev(nums) if len(nums) >= 2 else None
    if not math.isfinite(mean_val) or (std_val is not None and not math.isfinite(std_val)):
        raise ValidationError("Encountered non-finite summary statistic.")
    return {"mean": mean_val, "sample_std": std_val}


def _compute_arm_metrics(
    cell_map: dict[tuple[str, str], Row],
    boards: Sequence[str],
) -> dict[str, Any]:
    total_gt = 0
    total_pred = 0
    total_tp = 0
    total_tp75 = 0
    total_fp = 0
    total_fn = 0
    total_sae = 0

    per_class: dict[str, dict[str, Any]] = {}
    class_f1s: list[float | None] = []

    for cls in CLASSES:
        c_gt = 0
        c_pred = 0
        c_tp = 0
        c_tp75 = 0
        c_sae = 0
        for board in boards:
            row = cell_map[(board, cls)]
            c_gt += row.gt
            c_pred += row.pred
            c_tp += row.tp
            c_tp75 += row.tp75
            c_sae += abs(row.pred - row.gt)

        c_fp = c_pred - c_tp
        c_fn = c_gt - c_tp
        c_f1 = _safe_f1(c_tp, c_gt + c_pred)
        class_f1s.append(c_f1)

        per_class[cls] = {
            "gt": c_gt,
            "pred": c_pred,
            "tp": c_tp,
            "tp75": c_tp75,
            "fp": c_fp,
            "fn": c_fn,
            "sae": c_sae,
            "f1": c_f1,
        }

        total_gt += c_gt
        total_pred += c_pred
        total_tp += c_tp
        total_tp75 += c_tp75
        total_fp += c_fp
        total_fn += c_fn
        total_sae += c_sae

    micro_f1 = _safe_f1(total_tp, total_gt + total_pred)
    if any(f1 is None for f1 in class_f1s):
        macro_f1: float | None = None
    else:
        macro_f1 = sum(f1 for f1 in class_f1s if f1 is not None) / len(CLASSES)
        if not math.isfinite(macro_f1):
            raise ValidationError("Encountered non-finite macro F1 value.")

    return {
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "macro6_zero": (sum(f or 0.0 for f in class_f1s) / len(CLASSES)) if boards else None,
        "sae": total_sae,
        "totals": {
            "gt": total_gt,
            "pred": total_pred,
            "tp": total_tp,
            "tp75": total_tp75,
            "fp": total_fp,
            "fn": total_fn,
            "sae": total_sae,
        },
        "per_class": per_class,
    }


def _compare_subset(
    ref_seeds: dict[int, dict[tuple[str, str], Row]],
    cand_seeds: dict[int, dict[tuple[str, str], Row]],
    seeds: Sequence[int],
    boards: Sequence[str],
    excluded_family: str | None,
) -> dict[str, Any]:
    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        ref_m = _compute_arm_metrics(ref_seeds[seed], boards)
        cand_m = _compute_arm_metrics(cand_seeds[seed], boards)
        diff_m = {
            "micro_f1": _diff_optional(cand_m["micro_f1"], ref_m["micro_f1"]),
            "macro_f1": _diff_optional(cand_m["macro_f1"], ref_m["macro_f1"]),
            "macro6_zero": _diff_optional(cand_m["macro6_zero"], ref_m["macro6_zero"]),
            "sae": cand_m["sae"] - ref_m["sae"],
        }
        per_seed.append(
            {
                "seed": seed,
                "reference": ref_m,
                "candidate": cand_m,
                "diff": diff_m,
            }
        )

    def _arm_summary(key: str) -> dict[str, dict[str, float | None]]:
        return {
            "micro_f1": _summarize_series([entry[key]["micro_f1"] for entry in per_seed]),
            "macro_f1": _summarize_series([entry[key]["macro_f1"] for entry in per_seed]),
            "macro6_zero": _summarize_series([entry[key]["macro6_zero"] for entry in per_seed]),
            "sae": _summarize_series([entry[key]["sae"] for entry in per_seed]),
        }

    return {
        "excluded_family": excluded_family,
        "board_count": len(boards),
        "boards": list(boards),
        "summary": {
            "reference": _arm_summary("reference"),
            "candidate": _arm_summary("candidate"),
            "diff": _arm_summary("diff"),
        },
        "per_seed": per_seed,
    }


def build_paired_summary(
    csv_path: str | Path,
    scope: str,
    reference: str,
    candidate: str,
    seed: int | None = None,
) -> dict[str, Any]:
    """Build the overall and leave-one-family-out paired comparison payload."""
    if reference == candidate:
        raise ValidationError("Select two distinct methods for a paired comparison.")
    scopes = load_and_validate_csv(csv_path)
    if scope not in scopes:
        raise ValidationError(
            f"Scope {scope!r} not found; available scopes: {sorted(scopes)}."
        )

    scope_data = scopes[scope]
    arms: dict[str, dict[int, dict[tuple[str, str], Row]]] = scope_data["arms"]
    if reference not in arms:
        raise ValidationError(
            f"Reference method {reference!r} not found in scope {scope!r}; "
            f"available methods: {sorted(arms)}."
        )
    if candidate not in arms:
        raise ValidationError(
            f"Candidate method {candidate!r} not found in scope {scope!r}; "
            f"available methods: {sorted(arms)}."
        )

    ref_seeds = arms[reference]
    cand_seeds = arms[candidate]
    ref_seed_set = set(ref_seeds)
    cand_seed_set = set(cand_seeds)
    if seed is not None:
        if seed not in ref_seed_set or seed not in cand_seed_set:
            raise ValidationError(f"Seed {seed!r} must be present for both selected methods.")
    elif ref_seed_set != cand_seed_set:
        raise ValidationError(
            f"Seed mismatch in scope {scope!r} between reference {reference!r} and "
            f"candidate {candidate!r}: only_in_reference={sorted(ref_seed_set - cand_seed_set)}, "
            f"only_in_candidate={sorted(cand_seed_set - ref_seed_set)}."
        )

    seeds = sorted(ref_seed_set) if seed is None else [seed]
    board_family: dict[str, str] = scope_data["board_family"]
    all_boards = sorted(board_family)
    families = sorted(set(board_family.values()))

    overall = _compare_subset(
        ref_seeds=ref_seeds,
        cand_seeds=cand_seeds,
        seeds=seeds,
        boards=all_boards,
        excluded_family=None,
    )
    leave_one_family_out = {
        fam: _compare_subset(
            ref_seeds=ref_seeds,
            cand_seeds=cand_seeds,
            seeds=seeds,
            boards=[b for b in all_boards if board_family[b] != fam],
            excluded_family=fam,
        )
        for fam in families
    }

    return {
        "evidence_scope": "aggregated_per_board_per_class_counts_only",
        "note": (
            "Audits aggregated per-board, per-class counts only; "
            "does not recompute raw bounding-box matches."
        ),
        "scope": scope,
        "reference": reference,
        "candidate": candidate,
        "macro_policy": "macro_f1 requires all denominators positive. Project macro6_zero scores a double-zero class as 0.",
        "diff_definition": "candidate - reference",
        "classes": list(CLASSES),
        "seeds": seeds,
        "available_seeds": {"reference": sorted(ref_seed_set), "candidate": sorted(cand_seed_set)},
        "families": families,
        "board_families": {b: board_family[b] for b in all_boards},
        "overall": overall,
        "leave_one_family_out": leave_one_family_out,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit aggregated per-board, per-class count CSVs and print paired "
            "comparison JSON (does not recompute raw box matches)."
        )
    )
    parser.add_argument("csv_path", help="Path to the aggregated count CSV file.")
    parser.add_argument("--scope", required=True, help="Data protocol scope to evaluate.")
    parser.add_argument("--reference", required=True, help="Reference method name.")
    parser.add_argument("--candidate", required=True, help="Candidate method name.")
    parser.add_argument("--seed", type=int, help="Audit one named seed present in both methods. Default requires equal sets.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        payload = build_paired_summary(
            csv_path=args.csv_path,
            scope=args.scope,
            reference=args.reference,
            candidate=args.candidate,
            seed=args.seed,
        )
        output = json.dumps(payload, indent=2, allow_nan=False)
    except (ValueError, csv.Error, OverflowError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
