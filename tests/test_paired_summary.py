"""Unit tests for paired_summary.py."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import statistics
import tempfile
import unittest
from pathlib import Path
from typing import Any

from scripts import paired_summary as ps


def _write_csv(
    directory: Path,
    rows: list[list[Any]],
    header: tuple[str, ...] | list[str] | None = ps.EXPECTED_FIELDS,
    name: str = "evidence.csv",
) -> Path:
    path = directory / name
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if header is not None:
            writer.writerow(header)
        writer.writerows(rows)
    return path


def _make_grid_rows(
    scope: str,
    method: str,
    seed: int,
    board_families: dict[str, str],
    gt: int = 2,
    pred: int = 2,
    tp: int = 1,
    tp75: int = 1,
    overrides: dict[tuple[str, str], tuple[int, int, int, int]] | None = None,
) -> list[list[Any]]:
    overrides = overrides or {}
    out: list[list[Any]] = []
    for board, family in board_families.items():
        for cls in ps.CLASSES:
            g, p, t, t75 = overrides.get((board, cls), (gt, pred, tp, tp75))
            out.append([scope, method, seed, board, family, cls, g, p, t, t75])
    return out


class PairedSummaryTests(unittest.TestCase):
    def test_multi_seed_lofo_sae_and_tp75_above_tp(self) -> None:
        boards = {"s1_front": "fam_s", "s2_front": "fam_s", "b1": "fam_b"}
        rows: list[list[Any]] = []
        # Reference arm: allow tp75 > tp as long as tp75 <= min(gt, pred).
        rows += _make_grid_rows(
            "main",
            "ref",
            0,
            boards,
            gt=2,
            pred=2,
            tp=1,
            tp75=1,
            overrides={("s1_front", "capacitor"): (2, 2, 1, 2)},
        )
        rows += _make_grid_rows("main", "ref", 1, boards, gt=2, pred=2, tp=1, tp75=1)
        # Candidate arm: opposing board errors (+2 and -2) must add to SAE=4.
        rows += _make_grid_rows(
            "main",
            "cand",
            0,
            boards,
            gt=2,
            pred=2,
            tp=2,
            tp75=2,
            overrides={
                ("s1_front", "capacitor"): (2, 4, 2, 2),
                ("s2_front", "capacitor"): (2, 0, 0, 0),
            },
        )
        rows += _make_grid_rows("main", "cand", 1, boards, gt=2, pred=2, tp=2, tp75=2)
        # Extra scope in the same CSV file should coexist cleanly.
        rows += _make_grid_rows("aux", "other_m", 7, {"x1": "fam_x"})

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(Path(tmp), rows)
            stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                rc = ps.main([str(csv_path), "--scope", "main", "--reference", "ref", "--candidate", "cand"])

        self.assertEqual(rc, 0)
        self.assertEqual(stderr_buf.getvalue(), "")
        data = json.loads(stdout_buf.getvalue())

        self.assertEqual(data["seeds"], [0, 1])
        self.assertEqual(data["diff_definition"], "candidate - reference")

        # Seed 0 overall checks
        s0 = data["overall"]["per_seed"][0]
        self.assertEqual(s0["reference"]["per_class"]["capacitor"]["tp75"], 4)
        self.assertEqual(s0["candidate"]["per_class"]["capacitor"]["sae"], 4)
        self.assertEqual(s0["candidate"]["sae"], 4)
        self.assertAlmostEqual(s0["candidate"]["micro_f1"], 17 / 18)
        self.assertAlmostEqual(s0["candidate"]["macro_f1"], 17 / 18)
        self.assertAlmostEqual(s0["diff"]["micro_f1"], 4 / 9)
        self.assertEqual(s0["diff"]["sae"], 4)

        # Overall paired summary across seeds [0, 1]
        diff_summary = data["overall"]["summary"]["diff"]
        self.assertAlmostEqual(diff_summary["micro_f1"]["mean"], 17 / 36)
        self.assertAlmostEqual(
            diff_summary["micro_f1"]["sample_std"],
            statistics.stdev([4 / 9, 0.5]),
        )
        self.assertAlmostEqual(diff_summary["sae"]["mean"], 2.0)
        self.assertAlmostEqual(diff_summary["sae"]["sample_std"], math.sqrt(8.0))

        # Leave-one-family-out checks
        lofo_s = data["leave_one_family_out"]["fam_s"]
        self.assertEqual(lofo_s["boards"], ["b1"])
        self.assertAlmostEqual(lofo_s["summary"]["diff"]["micro_f1"]["mean"], 0.5)
        self.assertAlmostEqual(lofo_s["summary"]["diff"]["micro_f1"]["sample_std"], 0.0)

        lofo_b = data["leave_one_family_out"]["fam_b"]
        self.assertEqual(lofo_b["boards"], ["s1_front", "s2_front"])
        self.assertAlmostEqual(lofo_b["summary"]["diff"]["micro_f1"]["mean"], 11 / 24)
        self.assertAlmostEqual(
            lofo_b["summary"]["diff"]["micro_f1"]["sample_std"],
            statistics.stdev([5 / 12, 0.5]),
        )

    def test_single_seed_sample_std_is_null(self) -> None:
        boards = {"b1": "fam_a", "b2": "fam_b"}
        rows = (
            _make_grid_rows("s", "a", 42, boards, gt=2, pred=2, tp=1, tp75=1)
            + _make_grid_rows("s", "b", 42, boards, gt=2, pred=2, tp=2, tp75=2)
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(Path(tmp), rows)
            data = ps.build_paired_summary(csv_path, "s", "a", "b")

        diff_summary = data["overall"]["summary"]["diff"]
        self.assertAlmostEqual(diff_summary["micro_f1"]["mean"], 0.5)
        self.assertIsNone(diff_summary["micro_f1"]["sample_std"])
        self.assertAlmostEqual(diff_summary["macro_f1"]["mean"], 0.5)
        self.assertIsNone(diff_summary["macro_f1"]["sample_std"])

    def test_zero_denominator_and_no_silent_macro_drop(self) -> None:
        boards = {"b1": "fam_a"}
        zero_ic = {("b1", "ic"): (0, 0, 0, 0)}
        rows = (
            _make_grid_rows("s", "a", 0, boards, gt=2, pred=2, tp=1, tp75=1, overrides=zero_ic)
            + _make_grid_rows("s", "b", 0, boards, gt=2, pred=2, tp=2, tp75=2, overrides=zero_ic)
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(Path(tmp), rows)
            data = ps.build_paired_summary(csv_path, "s", "a", "b")

        s0 = data["overall"]["per_seed"][0]
        self.assertIsNone(s0["reference"]["per_class"]["ic"]["f1"])
        self.assertIsNotNone(s0["reference"]["micro_f1"])
        self.assertIsNone(s0["reference"]["macro_f1"])
        self.assertIsNone(s0["diff"]["macro_f1"])
        self.assertIsNone(data["overall"]["summary"]["diff"]["macro_f1"]["mean"])

        # Excluding the only family leaves zero boards -> overall denominator 0 -> null F1.
        lofo_empty = data["leave_one_family_out"]["fam_a"]["per_seed"][0]
        self.assertIsNone(lofo_empty["reference"]["micro_f1"])
        self.assertIsNone(lofo_empty["reference"]["macro_f1"])

    def test_invalid_inputs_rejected(self) -> None:
        boards = {"s1_front": "fam_s", "s2_front": "fam_s"}
        base_a = _make_grid_rows("s", "a", 0, boards)
        base_b = _make_grid_rows("s", "b", 0, boards)

        cases: list[tuple[str, list[list[Any]], list[str] | tuple[str, ...] | None]] = [
            ("empty_file", [], None),
            ("header_only", [], ps.EXPECTED_FIELDS),
            ("bad_header", base_a + base_b, [*ps.EXPECTED_FIELDS[:-1], "bad_col"]),
            ("unknown_label", [[*base_a[0][:5], "unknown", *base_a[0][6:]]] + base_a[1:] + base_b, ps.EXPECTED_FIELDS),
            ("negative_gt", [[*base_a[0][:6], -1, 0, 0, 0]] + base_a[1:] + base_b, ps.EXPECTED_FIELDS),
            ("negative_seed", _make_grid_rows("s", "a", -1, boards) + _make_grid_rows("s", "b", -1, boards), ps.EXPECTED_FIELDS),
            ("tp_exceeds_min", [[*base_a[0][:6], 2, 1, 2, 1]] + base_a[1:] + base_b, ps.EXPECTED_FIELDS),
            ("tp75_exceeds_min", [[*base_a[0][:6], 1, 2, 1, 2]] + base_a[1:] + base_b, ps.EXPECTED_FIELDS),
            ("duplicate_row", base_a + [base_a[0]] + base_b, ps.EXPECTED_FIELDS),
            ("incomplete_grid", base_a[:-1] + base_b, ps.EXPECTED_FIELDS),
            ("conflicting_board_family", [[*base_a[0][:4], "fam_other", *base_a[0][5:]]] + base_a[1:] + base_b, ps.EXPECTED_FIELDS),
            ("front_cohort_mismatch", _make_grid_rows("s", "a", 0, {"s1_front": "f1", "s2_front": "f2"}) + _make_grid_rows("s", "b", 0, {"s1_front": "f1", "s2_front": "f2"}), ps.EXPECTED_FIELDS),
            ("gt_mismatch_across_arms", base_a + _make_grid_rows("s", "b", 0, boards, gt=3), ps.EXPECTED_FIELDS),
            ("seed_mismatch", base_a + _make_grid_rows("s", "b", 1, boards), ps.EXPECTED_FIELDS),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, rows, header in cases:
                with self.subTest(case=name):
                    csv_path = _write_csv(tmp_dir, rows, header=header, name=f"{name}.csv")
                    with self.assertRaises(ps.ValidationError):
                        ps.build_paired_summary(csv_path, "s", "a", "b")

            # Verify CLI error handling emits diagnostics only to stderr and nothing to stdout.
            bad_path = _write_csv(tmp_dir, [], header=None, name="cli_empty.csv")
            stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                rc = ps.main([str(bad_path), "--scope", "s", "--reference", "a", "--candidate", "b"])
            self.assertEqual(rc, 1)
            self.assertEqual(stdout_buf.getvalue(), "")
            self.assertIn("Error:", stderr_buf.getvalue())


class EdgeChecks(unittest.TestCase):
    def test_explicit_seed_and_unpaired(self):
        rows = [row for method, seed in [("a", 42), ("a", 102), ("b", 42)]
                for row in _make_grid_rows("s", method, seed, {"b": "f", "c": "g"})]
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_csv(Path(tmp), rows)
            with self.assertRaises(ps.ValidationError):
                ps.build_paired_summary(p, "s", "a", "b")
            with self.assertRaises(ps.ValidationError):
                ps.build_paired_summary(p, "s", "a", "b", seed=102)
            r = ps.build_paired_summary(p, "s", "a", "b", seed=42)
            self.assertEqual(r["seeds"], [42])
            self.assertEqual(r["available_seeds"]["reference"], [42, 102])
            self.assertEqual(len(r["overall"]["per_seed"]), 1)
            self.assertEqual(len(r["leave_one_family_out"]["g"]["per_seed"]), 1)

    def test_distinct_methods_and_missing_class(self):
        a = _make_grid_rows("s", "a", 0, {"b": "f"}, gt=2)
        a[-1][6:] = [0, 0, 0, 0]
        b = [[row[0], "b", *row[2:]] for row in a]
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_csv(Path(tmp), a + b)
            with self.assertRaises(ps.ValidationError):
                ps.build_paired_summary(p, "s", "a", "a")
            r = ps.build_paired_summary(p, "s", "a", "b")["overall"]["per_seed"][0]
            self.assertIsNone(r["reference"]["macro_f1"])
            self.assertEqual(r["diff"]["macro6_zero"], 0)
            self.assertIsNotNone(r["candidate"]["macro6_zero"])


if __name__ == "__main__":
    unittest.main()
