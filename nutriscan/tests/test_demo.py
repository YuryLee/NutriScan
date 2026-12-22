"""Offline checks for the browser app, with optional local experiment artifacts."""

import csv
import math
import sys
import unittest
from pathlib import Path
from statistics import fmean

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP), str(APP.parent)]

import report
import server
from cafe_study import demo_matched
from runtime_paths import RUN

PREDICTIONS = RUN / "summary/per_image.csv"
TABLE = RUN / "joint_items/densities.json"


class ComparisonTest(unittest.TestCase):
    def test_assets(self):
        for name, (path, _) in server.ASSETS.items():
            self.assertTrue((server.STATIC / path).is_file(), name)

    def test_matched_counts_and_normalization(self):
        full, *sites = report.benchmarks()
        self.assertEqual((full["valid"], full["total"]), (1202, 1208))
        self.assertEqual(
            [(s["valid"], s["total"]) for s in sites],
            [(500, 503), (227, 228), (475, 477)],
        )
        with (report.RESULTS / "scale.csv").open(encoding="utf-8-sig") as f:
            sd = next(
                row for row in csv.DictReader(f)
                if row["scope"] == "联合训练集" and row["note"] == "总体标准差"
            )
        self.assertEqual(set(full["rows"]), {"q_zero", "r_mask", "q_mask", "q_items"})
        for key, summary in full["rows"].items():
            rows = [s["rows"][key] for s in sites]
            for row in rows:
                self.assertTrue(all(math.isfinite(v) and v >= 0 for v in row))
                score = fmean(
                    value / float(sd[k])
                    for value, k in zip(row[:-1], report.FIELDS[:-1], strict=True)
                )
                self.assertAlmostEqual(row[-1], score, places=10)
            self.assertEqual(summary[:-1], [row[0] for row in rows])
            self.assertAlmostEqual(summary[-1], fmean(row[-1] for row in rows))
        self.assertEqual(
            [round(x, 2) for x in full["rows"]["q_items"][:3]], [62.42, 101.94, 43.17]
        )
        self.assertEqual(round(full["rows"]["q_items"][-1], 4), 0.2729)

    @unittest.skipUnless(PREDICTIONS.is_file(), "no local per-image output")
    def test_recompute_from_image_ids(self):
        saved = demo_matched.read(report.RESULTS / "demo_matched.csv")
        for row, expected in zip(demo_matched.compute(PREDICTIONS), saved, strict=True):
            for key, value in row.items():
                if key in report.FIELDS:
                    self.assertAlmostEqual(value, float(expected[key]), places=10)
                else:
                    self.assertEqual(str(value), expected[key])


@unittest.skipUnless(TABLE.is_file(), "no local training density table")
class ItemTest(unittest.TestCase):
    def test_edit_from_guide(self):
        from nutrition import calculate, FIELDS

        dishes = [["杂粮饭", 212], ["洋葱炒肉", 153], ["炒西葫芦", 131], ["炒卷心菜", 119]]
        for mass, expected in [
            (212, [513.7, 615, 25.7, 86.7, 14.6]),
            (150, [440.8, 553, 23.7, 67.9, 14.1]),
        ]:
            dishes[0][1] = mass
            result = calculate(dishes)
            self.assertEqual([round(result[k], 1) for k in FIELDS], expected)
            self.assertFalse(any(d["used_train_mean"] for d in result["dishes"]))

    def test_duplicates_unknown_and_invalid_grams(self):
        from nutrition import calculate

        result = calculate([[" 杂粮饭", 30], ["杂粮饭", 70], ["未收录的菜", 1]])
        rice, other = result["dishes"]
        self.assertEqual(rice["mass"], 100)
        self.assertTrue(other["used_train_mean"])
        for grams in (0, -1, 10001, True, float("nan"), float("inf"), "100"):
            with self.assertRaises(ValueError):
                calculate([["杂粮饭", grams]])


if __name__ == "__main__":
    unittest.main()
