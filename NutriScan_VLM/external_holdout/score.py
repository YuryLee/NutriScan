"""Score the frozen models on the same additional scans; bootstrap paired differences by capture day."""

import csv
from datetime import datetime
from itertools import combinations
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parent
TARGETS = ("calories", "mass", "protein", "carb", "fat")
MODELS = ("resnet50", "direct3b", "direct9b", "grams9b", "itemkcal9b", "direct9b_zero", "grams9b_zero", "foodlmm")
LOCAL_TIME = ZoneInfo("America/Los_Angeles")


def indexed(filename):
    with filename.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {row["dish_id"]: row for row in rows}
    assert len(by_id) == len(rows), filename
    return by_id


def write_csv(filename, rows):
    with (ROOT / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    truth = indexed(ROOT / "manifest.csv")
    inventory = indexed(ROOT / "inventory.csv")
    ids = sorted(truth)
    assert set(ids) == set(inventory)
    cafes = np.array([inventory[d]["cafe"] for d in ids])
    target = np.array([[float(truth[d][t]) for t in TARGETS] for d in ids])
    assert np.isfinite(target).all()
    scores, predictions, abs_errors = [], [], {}
    for model in MODELS:
        resnet = model == "resnet50"
        path = ROOT / ("resnet50_predictions.csv" if resnet else f"{model}/predictions.csv")
        rows = indexed(path)
        assert set(rows) == set(ids), path
        values = []
        for d in ids:
            row = rows[d]
            if resnet:
                assert all(float(row["true_" + t]) == float(truth[d][t]) for t in TARGETS)
            pred = [row[("pred_" if resnet else "") + t] for t in TARGETS]
            values.append([float(v) if v else np.nan for v in pred])
            predictions.append({
                "dish_id": d, "cafe": inventory[d]["cafe"], "model": model,
                "status": "numeric_head" if resnet else row["status"],
                **{"true_" + t: truth[d][t] for t in TARGETS},
                **dict(zip(("pred_" + t for t in TARGETS), pred)),
            })
        values = np.array(values)
        assert not np.isinf(values).any()
        error = values - target
        abs_errors[model] = np.abs(error)
        for cafe in ("cafe2", "cafe1"):
            in_group = cafes == cafe
            for i, t in enumerate(TARGETS):
                usable = error[in_group & np.isfinite(error[:, i]), i]
                scores.append({
                    "cafe": cafe, "model": model, "target": t, "group_n": int(in_group.sum()),
                    "valid_n": len(usable), "mae": np.abs(usable).mean() if len(usable) else "",
                    "bias": usable.mean() if len(usable) else "",
                })
    write_csv("metrics.csv", scores)
    write_csv("per_meal.csv", predictions)

    # Same-day scans may include incremental versions of the same plate.
    day = np.array([datetime.fromtimestamp(int(d.split("_")[1]), LOCAL_TIME).date() for d in ids])
    paired = []
    for left, right in combinations(MODELS, 2):
        for i, t in enumerate(TARGETS):
            diff = abs_errors[left][:, i] - abs_errors[right][:, i]
            use = (cafes == "cafe2") & np.isfinite(diff)
            if not use.any():
                continue
            dates, idx = np.unique(day[use], return_inverse=True)
            totals = np.bincount(idx, weights=diff[use])
            counts = np.bincount(idx)
            draws = np.random.default_rng(42).integers(len(dates), size=(10000, len(dates)))
            distribution = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
            low, high = np.quantile(distribution, [0.025, 0.975])
            paired.append({
                "cafe": "cafe2", "left": left, "right": right, "target": t, "n": int(use.sum()),
                "days": len(dates), "left_mae_minus_right_mae": diff[use].mean(),
                "ci95_low": low, "ci95_high": high,
            })
    write_csv("paired_date_bootstrap.csv", paired)


if __name__ == "__main__":
    main()
