"""Evaluate the frozen models on the same DFood-TJ images and recorded portions."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from scripts.evaluate import FIELDS, TARGETS, check_ids, indexed, parse_response  # noqa: E402

MODELS = ("resnet50", "direct9b_zero", "direct9b", "grams9b_zero", "grams9b", "itemkcal9b", "foodlmm", "direct3b")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return indexed(csv.DictReader(stream))


def write_table(name, rows):
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_predictions(model, gold):
    if model == "resnet50":
        rows = csv_rows(ROOT / "resnet50_predictions.csv")
        check_ids(rows, gold, model)
        for d, row in rows.items():
            if any(float(row["true_" + t]) != float(gold[d][t]) for t in TARGETS):
                raise ValueError(f"ResNet label mismatch at {d}")
        return {d: {"status": "numeric_head", **{t: row["pred_" + t] for t in TARGETS}} for d, row in rows.items()}
    if model in ("foodlmm", "direct3b"):
        with (ROOT / model / "raw.jsonl").open() as stream:
            raw = indexed(json.loads(line) for line in stream)
        predictions = {}
        for d, row in raw.items():
            if model == "foodlmm":
                values = row["predictions"]
                if any(row["head_values"][f] != [values[f]] for f in FIELDS):
                    raise ValueError(f"Missing or repeated FoodLMM head at {d}")
                status = "numeric_head"
            else:
                status, values = parse_response(row["response"])
            predictions[d] = {"status": status, **{t: (values or {}).get(f, "") for t, f in zip(TARGETS, FIELDS)}}
        return predictions
    return csv_rows(ROOT / model / "predictions.csv")


def score_subsets(subsets, errors, truth):
    rows = []
    for name, subset in subsets.items():
        for i, target in enumerate(TARGETS):
            for model in MODELS:
                valid = np.isfinite(errors[model][:, i]) & subset
                if valid.any():
                    rows.append({"stratum": name, "model": model, "target": target, "group_n": int(subset.sum()),
                                 "valid_n": int(valid.sum()), "mean_truth": truth[valid, i].mean(),
                                 "mae": np.abs(errors[model][valid, i]).mean()})
    return rows


def main():
    gold = csv_rows(ROOT / "manifest.csv")
    groups = csv_rows(ROOT / "groups.csv")
    check_ids(groups, gold, "group identifiers")
    ids = list(gold)
    group = np.array([groups[d]["participant_group"] for d in ids])
    occasions = np.array([groups[d]["occasion_group"] for d in ids])
    truth = np.array([[float(gold[d][t]) for t in TARGETS] for d in ids])
    assert np.isfinite(truth).all() and (truth >= 0).all()
    errors, per_portion = {}, []
    for model in MODELS:
        rows = read_predictions(model, gold)
        check_ids(rows, gold, model)
        values = []
        for d in ids:
            pred = {t: rows[d][t] for t in TARGETS}
            values.append([float(v) if v != "" else np.nan for v in pred.values()])
            per_portion.append({"dish_id": d, "model": model, "status": rows[d]["status"],
                                **{"true_" + t: gold[d][t] for t in TARGETS},
                                **{"pred_" + t: v for t, v in pred.items()}})
        values = np.array(values)
        assert not np.isinf(values).any() and np.isfinite(values[:, 0]).any()
        errors[model] = values - truth
    write_table("per_portion.csv", per_portion)
    metrics = []
    common_calories = np.logical_and.reduce([np.isfinite(err[:, 0]) for err in errors.values()])
    for i, t in enumerate(TARGETS):
        supported = [m for m in MODELS if np.isfinite(errors[m][:, i]).any()]
        common = np.logical_and.reduce([np.isfinite(errors[m][:, i]) for m in supported])
        for model in supported:
            for scope, valid in (("available", np.isfinite(errors[model][:, i])), ("common", common),
                                 ("same_images_all_methods", common_calories & common)):
                e = errors[model][valid, i]
                ae = np.abs(e)
                mean_y = truth[valid, i].mean()
                # Give each eating occasion the same weight as a sensitivity check.
                _, k = np.unique(occasions[valid], return_inverse=True)
                occ_errors = np.bincount(k, weights=ae) / np.bincount(k)
                metrics.append({"scope": scope, "target": t, "model": model, "n": len(e), "total_n": len(ids),
                                "mae": ae.mean(), "median_absolute_error": np.median(ae),
                                "bias_pred_minus_true": e.mean(), "mean_truth": mean_y,
                                "mae_over_mean_truth_pct": 100 * ae.mean() / mean_y if mean_y else "",
                                "occasion_balanced_mae": occ_errors.mean()})
    write_table("metrics.csv", metrics)
    audited = csv_rows(ROOT / "scale_audit.csv")
    expected = sorted(ids, key=lambda d: hashlib.sha256(("dfood-display-audit-v1|" + d).encode()).digest())[:128]
    if set(audited) != set(expected):
        raise ValueError("Scale visibility sample differs from the fixed 128-image audit")
    strata = sorted({r["scale_visibility"] for r in audited.values()})
    scale_subsets = {label: np.array([d in audited and (label == "all_audited" or audited[d]["scale_visibility"] == label)
                                      for d in ids]) for label in ["all_audited", *strata]}
    write_table("scale_sensitivity.csv", score_subsets(scale_subsets, errors, truth))
    foods = csv_rows(ROOT / "food_counts.csv")
    check_ids(foods, gold, "food counts")
    food_counts = np.array([int(foods[d]["num_food_types"]) for d in ids])
    assert (food_counts >= 1).all()
    food_subsets = {"one": food_counts == 1, "multiple": food_counts > 1}
    food_subsets.update({f"{name}_common": subset & common_calories for name, subset in list(food_subsets.items())})
    write_table("by_food_count.csv", score_subsets(food_subsets, errors, truth))
    pairs = []
    for left, right in (("direct9b", "direct9b_zero"), ("grams9b", "grams9b_zero"), ("direct9b", "resnet50"),
                        ("direct9b", "grams9b"), ("direct9b", "foodlmm"), ("itemkcal9b", "grams9b")):
        for i, t in enumerate(TARGETS):
            diff = np.abs(errors[left][:, i]) - np.abs(errors[right][:, i])
            keep = np.isfinite(diff)
            if not keep.any():
                continue
            units, k = np.unique(group[keep], return_inverse=True)
            sums = np.bincount(k, weights=diff[keep])
            counts = np.bincount(k)
            draw = np.random.default_rng(42).integers(len(units), size=(10000, len(units)))
            low, high = np.quantile(sums[draw].sum(axis=1) / counts[draw].sum(axis=1), [.025, .975])
            pairs.append({"target": t, "left": left, "right": right, "n": int(keep.sum()),
                          "n_participants": len(units), "left_mae": np.abs(errors[left][keep, i]).mean(),
                          "right_mae": np.abs(errors[right][keep, i]).mean(), "difference": diff[keep].mean(),
                          "ci95_low": low, "ci95_high": high})
    write_table("paired_by_participant.csv", pairs)


if __name__ == "__main__":
    main()
