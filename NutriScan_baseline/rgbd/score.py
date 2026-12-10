"""Summarize paired absolute errors and resample whole collection days in each café."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

TARGETS = ("calories", "mass", "protein", "carb", "fat")
SEEDS = (17, 42, 73)


def read(path, cohort):
    with path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["cohort"] == cohort]
    ids = [r["dish_id"] for r in rows]
    truth = np.array([[float(r["true_" + t]) for t in TARGETS] for r in rows])
    forecasts = np.array([[float(r["pred_" + t]) for t in TARGETS] for r in rows])
    assert len(ids) == len(set(ids)) and np.isfinite(forecasts).all() and np.isfinite(truth).all()
    return ids, truth, forecasts


def cluster_interval(differences, ids):
    zone = ZoneInfo("America/Los_Angeles")
    days = [datetime.fromtimestamp(int(dish.removeprefix("dish_")), zone).date() for dish in ids]
    unique, groups = np.unique(days, return_inverse=True)
    totals = np.zeros((len(unique), differences.shape[1]))
    np.add.at(totals, groups, differences)
    sizes = np.bincount(groups)
    sample = np.random.default_rng(2026).integers(len(unique), size=(10000, len(unique)))
    boots = totals[sample].sum(axis=1) / sizes[sample].sum(axis=1, keepdims=True)
    return len(unique), np.percentile(boots, [2.5, 97.5], axis=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = {}
    for cohort, n in (("cafe1", 648), ("cafe2", 228)):
        errors = {}
        rows = {}
        reference_ids, reference_truth = None, None
        for method, folder, suffix in (("rgb", "rgb", ""), ("rgbd", "rgbd", ""),
                                        ("rgbd_blank_at_test", "rgbd", "_blank")):
            per_seed = []
            for seed in SEEDS:
                ids, truth, forecast = read(args.runs / folder / f"seed_{seed}{suffix}.csv", cohort)
                if reference_ids is None:
                    reference_ids, reference_truth = ids, truth
                assert len(ids) == n and ids == reference_ids and np.array_equal(truth, reference_truth)
                per_seed.append(np.abs(forecast - truth))
            errors[method] = np.stack(per_seed)
            rows[method] = dict(mae=dict(zip(TARGETS, errors[method].mean(axis=(0, 1)))),
                                per_seed_mae={str(s): dict(zip(TARGETS, e.mean(axis=0)))
                                              for s, e in zip(SEEDS, per_seed)})
        differences = (errors["rgbd"] - errors["rgb"]).mean(axis=0)
        days, bounds = cluster_interval(differences, reference_ids)
        diff = {t: dict(mae_delta=d, ci95=list(ci)) for t, d, ci in
                zip(TARGETS, differences.mean(axis=0), bounds.T)}
        report[cohort] = dict(meals=n, collection_days=days, results=rows, rgbd_minus_rgb=diff)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for cohort, values in report.items():
        print(cohort, values["rgbd_minus_rgb"]["calories"], flush=True)


if __name__ == "__main__":
    main()
