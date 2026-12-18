"""Verify published per-image results and export the report tables (no GPU)."""

import argparse
import csv
import io
import math
from pathlib import Path
from statistics import fmean

from openpyxl import load_workbook
from predict_items import read, summarize

HERE = Path(__file__).resolve().parent
BOOK = HERE.parent / "NutriScan_deliverables" / "NutriScan-results.xlsx"
OUT = HERE / "metrics"
SIZES = {"Café 1": 649, "Café 2": 228, "DFood-TJ": 477}
# Starting indices of the five predictions in each workbook row.
OFFSETS = {"Qwen D 查表": 8, "Qwen D 直接": 13, "ResNet-50 联合": 18, "Qwen 9B 零样本": 23}
TABLES = {
    "整餐全项": "overall",
    "同图查表": "matched",
    "识别和克数": "foods",
    "配对区间": "paired",
    "训练轨迹": "epochs",
    "秤屏四组合": "display",
    "查表遮挡": "lookup_display",
    "查表逐轮": "lookup_epochs",
    "单项和多项": "meal_size",
    "旧子集消融": "ablations",
    "早期方法": "earlier_methods",
}


def check_vector(actual, expected, tol=1e-9):
    if len(actual) != len(expected) or any(
        not math.isclose(x, y, rel_tol=1e-10, abs_tol=tol)
        for x, y in zip(actual, expected)
    ):
        raise ValueError(f"Mismatch: {actual} vs. {expected}")


def verify(wb, tables):
    summary = list(wb["总览"].values)
    scales = summary[11][2:7]
    photos = list(wb["逐图预测"].values)[3:]
    by_id = {r[1]: r for r in photos}
    if len(photos) != len(by_id) or len(by_id) != sum(SIZES.values()):
        raise ValueError("Invalid set of test IDs")
    for domain, size in SIZES.items():
        if sum(r[0] == domain for r in photos) != size:
            raise ValueError(domain)

    # Parse the archived text again and use the standalone per-gram calculator.
    table = read(OUT / "densities.json")
    seen = set()
    for domain, key, status, raw, *_ in list(wb["原始回答"].values)[3:]:
        r = by_id[key]
        result = summarize({"ended": status != "truncated", "raw": raw}, table)
        if key in seen or domain != r[0] or status != r[2] or result["status"] != status:
            raise ValueError(f"Inconsistent response for {key}")
        seen.add(key)
        if status == "ok":
            check_vector(list(result["total"].values()), r[8:13], 5.1e-6)
        elif any(x is not None for x in r[8:13]):
            raise ValueError(f"Invalid response scored for {key}")
    if seen != by_id.keys():
        raise ValueError("Missing generated text")

    def valid(row, model):
        start = OFFSETS[model]
        return all(x is not None and math.isfinite(x) for x in row[start:start + 5])

    def recompute(rows, model, n, reference):
        if len(rows) != n:
            raise ValueError(f"{model}: wrong image count")
        i = OFFSETS[model]
        mae = [fmean(abs(r[i + j] - r[3 + j]) for r in rows) for j in range(5)]
        score = fmean(v / s for v, s in zip(mae, scales))
        check_vector([*mae, score], reference)
        return score

    scores = {}
    for domain, model, size, n, _, *ref in tables["整餐全项"][1:]:
        if model not in OFFSETS:  # Released author weights are aggregate-only here.
            continue
        rows = [r for r in photos if r[0] == domain and valid(r, model)]
        scores[model, domain] = recompute(rows, model, n, ref)
    for model, _, *values in summary[3:7]:
        s = [scores[model, d] for d in SIZES]
        check_vector(s + [fmean(s)], values[:4])
        print(f"{model}: {fmean(s):.6f}")
    sets = {
        "查表与直接": ("Qwen D 查表", "Qwen D 直接"),
        "零样本与联合": ("Qwen 9B 零样本", "Qwen D 直接", "ResNet-50 联合"),
        "四模型共同有效": tuple(OFFSETS),
    }
    for scope, domain, model, n, *ref in tables["同图查表"][1:]:
        rows = [r for r in photos if r[0] == domain and all(valid(r, m) for m in sets[scope])]
        recompute(rows, model, n, ref)
    print(f"Verified {len(photos)} images and {len(tables['同图查表']) - 1} paired rows.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Replace CSVs after verification.")
    args = p.parse_args()
    wb = load_workbook(BOOK, read_only=True, data_only=True)
    try:
        tables = {name: list(wb[name].values)[2:] for name in TABLES}
        verify(wb, tables)
    finally:
        wb.close()
    for name, rows in tables.items():
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow([s.replace("\n", " ") for s in rows[0]])
        writer.writerows(rows[1:])
        path = OUT / (TABLES[name] + ".csv")
        if args.write:
            path.write_text(buf.getvalue(), encoding="utf-8")
        elif path.read_text(encoding="utf-8") != buf.getvalue():
            raise ValueError(f"{name} differs from {path.name}")
    print(f"{len(TABLES)} CSV files {'written' if args.write else 'verified'}.")


if __name__ == "__main__":
    main()
