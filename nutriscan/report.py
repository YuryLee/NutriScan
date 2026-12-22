"""Render matched photo-level results. The four-way comparison extends the main report."""

import csv
from statistics import fmean
from runtime_paths import REPO

RESULTS = REPO / "cafe_study/holdout_results"
MODELS = {
    "q_mask": "Qwen3.5-9B D · 联合微调",
    "q_items": "Qwen3.5-9B · 逐食材估重查表",
    "r_mask": "ResNet-50 · 联合训练",
    "q_zero": "Qwen3.5-9B · 零样本",
    "r_author": "ResNet-50 · 作者权重",
}
EPOCH = {"q_zero": "—", "r_mask": "13", "q_mask": "13", "q_items": "5"}
SITES = {
    "Café 1": "Nutrition5k 第一食堂",
    "Café 2": "Nutrition5k 第二食堂",
    "DFood-TJ": "DFood-TJ 中餐（秤屏遮挡）",
}
FIELDS = ["calories", "mass", "protein", "carb", "fat", "score"]


def benchmarks():
    with (RESULTS / "demo_matched.csv").open(encoding="utf-8-sig", newline="") as f:
        matched = list(csv.DictReader(f))
    items = []
    for site, label in SITES.items():
        subset = [r for r in matched if r["site"] == site]
        ((valid, count),) = {(int(r["valid"]), int(r["n"])) for r in subset}
        by_model = {r["model"]: r for r in subset}
        if by_model.keys() != EPOCH.keys() or len(subset) != len(EPOCH):
            raise ValueError("Missing matched cohort")
        rows = {}
        for key, epoch in EPOCH.items():
            r = by_model[key]
            if (
                r["view"] != ("遮挡" if site == "DFood-TJ" else "RGB")
                or r["epoch"] != epoch
            ):
                raise ValueError("Unexpected test view or checkpoint")
            rows[key] = [float(r[k]) for k in FIELDS]
        items.append(dict(label=label, valid=valid, total=count, rows=rows))
    overall = {
        key: [i["rows"][key][0] for i in items]
        + [fmean(i["rows"][key][-1] for i in items)]
        for key in EPOCH
    }
    return [
        dict(
            label="三域汇总",
            valid=sum(i["valid"] for i in items),
            total=sum(i["total"] for i in items),
            rows=overall,
        ),
        *items,
    ]
