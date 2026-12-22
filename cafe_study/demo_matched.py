"""Recompute the four-way demo comparison on identical photos, checking report rows."""

import argparse
import csv
import math
from pathlib import Path
from statistics import fmean

RESULTS = Path(__file__).resolve().parent / "holdout_results"
MODELS = {
    "Qwen 9B 零样本": ("q_zero", "—"),
    "ResNet-50 联合 · 遮挡": ("r_mask", "13"),
    "Qwen D 联合 · 遮挡": ("q_mask", "13"),
    "Qwen D 查表 · 遮挡": ("q_items", "5"),
}
SITES = {"Café 1": "RGB", "Café 2": "RGB", "DFood-TJ": "遮挡"}
FIELDS = ("calories", "mass", "protein", "carb", "fat")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        yield from csv.DictReader(fp)


def compute(source):
    reference = {(r["site"], r["model"]): r for r in read(RESULTS / "matched.csv")}
    (sd,) = [
        r
        for r in read(RESULTS / "scale.csv")
        if r["scope"] == "联合训练集" and r["note"] == "总体标准差"
    ]
    truth = {s: {} for s in SITES}
    predictions = {(s, m): {} for s in SITES for m in MODELS}
    for r in read(source):
        site, name, key = r["site"], r["model"], r["id"]
        if name not in MODELS or SITES.get(site) != r["view"]:
            continue
        if r["epoch"] != MODELS[name][1]:
            raise ValueError((name, r["epoch"]))
        target = tuple(float(r["true_" + k]) for k in FIELDS)
        pred = predictions[site, name]
        if key in pred or truth[site].setdefault(key, target) != target:
            raise ValueError(("duplicate ID or conflicting labels", site, key))
        pred[key] = tuple(float(r["pred_" + k] or "nan") for k in FIELDS)
    for site, view in SITES.items():
        target = truth[site]
        if not target or any(
            predictions[site, m].keys() != target.keys() for m in MODELS
        ):
            raise ValueError(("unpaired input", site))
        ids = [
            key
            for key in target
            if all(math.isfinite(v) for m in MODELS for v in predictions[site, m][key])
        ]
        for name, (model, epoch) in MODELS.items():
            pred = predictions[site, name]
            mae = {
                k: fmean(abs(pred[key][i] - target[key][i]) for key in ids)
                for i, k in enumerate(FIELDS)
            }
            score = fmean(mae[k] / float(sd[k]) for k in FIELDS)
            row = dict(
                model=model,
                site=site,
                view=view,
                epoch=epoch,
                n=len(target),
                valid=len(ids),
                **mae,
                score=score,
            )
            if model != "q_items":
                expected = reference[site, name]
                for field in ("n", "valid", *FIELDS, "score"):
                    if not math.isclose(
                        float(expected[field]), row[field], rel_tol=1e-10, abs_tol=1e-10
                    ):
                        raise ValueError(
                            ("Mismatch with matched.csv", site, name, field)
                        )
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("per_image", type=Path)
    parser.add_argument("--out", type=Path, default=RESULTS / "demo_matched.csv")
    args = parser.parse_args()
    rows = list(compute(args.per_image))
    with args.out.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for key, _ in MODELS.values():
        sub = [r for r in rows if r["model"] == key]
        print(key, sum(r["valid"] for r in sub), fmean(r["score"] for r in sub))
