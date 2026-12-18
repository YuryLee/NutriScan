"""Build the static Pages dashboard and its download from the published workbook."""

import argparse
import csv
import io
import json
import math
from pathlib import Path
from openpyxl import load_workbook

from export_metrics import BOOK, TABLES, OFFSETS, SIZES, verify

SITE = Path(__file__).resolve().parents[1] / "docs"
DOMAINS = {"Café 1": "cafe1", "Café 2": "cafe2", "DFood-TJ": "dfood"}
MODELS = {
    "Qwen D 直接": "joint", "ResNet-50 联合": "resnet",
    "Qwen 9B 零样本": "zero", "ResNet-50 发布": "released", "Qwen D 查表": "lookup",
}
PHOTOS = {
    "dish_1562784388": "谷物沙拉拼盘", "dfood_002629": "杂粮饭套餐",
    "dish_1573760187": "牛肉土豆泥", "dish_1558637932": "玉米水果盘",
    "dfood_003056": "杂粮饭配时蔬",
}
OIL = "dish_1564675157"
SCALE = "dfood_003121"


def dashboard(tables):
    scores = {d: {"n": SIZES[name], "main": {}, "paired": {}}
              for name, d in DOMAINS.items()}
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["实验", "测试集", "方法", "输入图数", "计分图数", "热量 MAE (kcal)",
                     "重量 MAE (g)", "蛋白质 MAE (g)", "碳水 MAE (g)", "脂肪 MAE (g)", "SD-NMAE"])

    def add(scope, domain, model, count, vals):
        section = scores[DOMAINS[domain]]
        label = "主实验" if scope == "main" else "拓展实验（共同有效）"
        if model == "ResNet-50 发布":
            label = "作者权重参照"
        writer.writerow([label, domain, model, section["n"], count, *vals])
        section[scope][MODELS[model]] = {"count": count, "values": vals}

    for domain, model, n, valid, _, *vals in tables["整餐全项"][1:]:
        assert n == SIZES[domain]
        if model != "Qwen D 查表":
            add("main", domain, model, valid, vals)
    for scope, domain, model, valid, *vals in tables["同图查表"][1:]:
        if scope == "查表与直接":
            add("paired", domain, model, valid, vals)
    for data in scores.values():
        assert set(data["main"]) == {"joint", "resnet", "zero", "released"}
        assert set(data["paired"]) == {"joint", "lookup"}
        assert data["paired"]["joint"]["count"] == data["paired"]["lookup"]["count"]
    return scores, buf.getvalue()


def examples(book, tables):
    photos = {r[1]: r for r in book["逐图预测"].iter_rows(min_row=4, values_only=True)}
    parts = {key: [] for key in [*PHOTOS, OIL]}
    for row in book["逐项贡献"].iter_rows(min_row=4, values_only=True):
        if row[1] in parts and row[5] is not None:
            parts[row[1]].append(dict(name=row[2], mass=row[5], kcal=row[9],
                                      correction=(row[4] - row[5]) * row[8] if row[4] else 0))
    samples = []
    for key, title in PHOTOS.items():
        r = photos[key]
        pred = {MODELS[name]: r[i:i + 5] for name, i in OFFSETS.items()}
        assert all(math.isfinite(v) for values in pred.values() for v in values)
        assert math.isclose(sum(x["kcal"] for x in parts[key]), pred["lookup"][0])
        path = f"assets/{key}.webp"
        assert (SITE / path).is_file()
        foods = [{k: x[k] for k in ("name", "mass", "kcal")} for x in parts[key]]
        samples.append(dict(id=key, title=title, domain=DOMAINS[r[0]], photo=path,
                            pred=pred, truth=r[3:8], parts=foods))

    corrections = {x["name"]: x["correction"] for x in parts[OIL]}
    assert all(not delta or k in {"olive oil", "sweet potato"} for k, delta in corrections.items())
    oil = dict(est=photos[OIL][8], true=photos[OIL][3],
               oil=corrections["olive oil"], potato=corrections["sweet potato"])

    # Per-image predictions for this single illustration come from cross_display.py
    # (cross_predictions.csv, qwen, dfood_003121). Aggregates use all 477 images.
    mass = {"visible_visible": 119, "visible_masked": 260,
            "masked_visible": 119, "masked_masked": 139}
    assert photos[SCALE][14] == mass["visible_visible"]
    scale = {"box": [280, 1123, 800, 1412], "truth": photos[SCALE][4], "cases": {}}
    for method, _, train, test, d, n, kcal, grams, *_ in tables["秤屏四组合"][1:]:
        if method == "Qwen D 直接" and d == "DFood-TJ":
            assert n == SIZES[d]
            key = "_".join("visible" if x == "原图" else "masked" for x in (train, test))
            scale["cases"][key] = dict(mass=mass[key], kcal=kcal, mae=grams)
    assert scale["cases"].keys() == mass.keys()

    depth = {"cafe1": {}, "cafe2": {}}
    methods = {"D 单图 RGB": "rgb", "D 深度置黑": "blank", "D RGB-D": "depth"}
    for rule, method, d, _, n, _, kcal, grams, *_ in tables["旧子集消融"][1:]:
        if rule == "旧测试选轮" and method in methods and d in ("Café 1", "Café 2"):
            dest = depth[DOMAINS[d]]
            assert dest.setdefault("n", n) == n
            dest[methods[method]] = [kcal, grams]
    assert all(len(row) == 4 for row in depth.values())
    return samples, oil, scale, depth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if Pages data is stale.")
    args = parser.parse_args()
    wb = load_workbook(BOOK, read_only=True, data_only=True)
    try:
        tables = {name: list(wb[name].values)[2:] for name in TABLES}
        verify(wb, tables)
        score, download = dashboard(tables)
        samples, oil, scale, depth = examples(wb, tables)
    finally:
        wb.close()
    # Published ResNet prediction on the synthetic cover, excluded from the study.
    hero = [474.32781982421875, 407.5426025390625, 38.47045135498047,
            49.42765426635742, 26.59406089782715]
    data = dict(score=score, samples=samples, oil=oil, scale=scale, depth=depth, hero=hero)
    js = "window.NUTRISCAN=" + json.dumps(data, ensure_ascii=False, allow_nan=False,
                                         separators=(",", ":")) + ";\n"
    for name, content in [("assets/results.js", js), ("files/NutriScan-metrics.csv", "\ufeff" + download)]:
        path = SITE / name
        if args.check:
            if path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"{name} differs from the workbook")
        else:
            path.write_text(content, encoding="utf-8")
        print(name, "verified" if args.check else "written")


if __name__ == "__main__":
    main()
