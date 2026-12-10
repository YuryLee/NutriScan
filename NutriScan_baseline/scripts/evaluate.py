#!/usr/bin/env python3
"""Evaluate five Nutrition5k targets, with one equally weighted row per dish.

Prediction columns: dish_id, true_calories, pred_calories, true_mass, pred_mass,
true_fat, pred_fat, true_carb, pred_carb, true_protein, pred_protein.
Manifest columns: dish_id, calories, mass, fat, carb, protein.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean, median

UNITS = {"calories": "kcal", "mass": "g", "fat": "g", "carb": "g", "protein": "g"}


def read_rows(path, columns):
    """Read numeric columns keyed by unique dish ID. Report malformed input by row."""
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        if len(header) != len(set(header)):
            raise ValueError(f"{path}: duplicate CSV column")
        missing = {"dish_id", *columns} - set(header)
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, 2):
            dish_id = (row["dish_id"] or "").strip()
            if not dish_id or dish_id in records:
                raise ValueError(f"{path}:{line}: empty or duplicate dish_id {dish_id!r}")
            values = {}
            for key in columns:
                try:
                    value = float(row[key])
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"{path}:{line}: invalid number in {key}") from exc
                if not math.isfinite(value):
                    raise ValueError(f"{path}:{line}: nonfinite value in {key}")
                values[key] = value
            records[dish_id] = values
    if not records:
        raise ValueError(f"{path}: no dishes")
    return records


def official_ids(path):
    """Official Nutrition5k split file: one dish_id per line (optional header)."""
    rows = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]
    if rows[:1] == ["dish_id"]:
        rows = rows[1:]
    if not rows or len(rows) != len(set(rows)) or any("," in item for item in rows):
        raise ValueError(f"{path}: expected one unique dish_id per line")
    return set(rows)


def preview(ids):
    return ", ".join(sorted(ids)[:5]) or "(none)"


def summarize(residuals):
    """Signed errors are prediction minus truth; positive bias means overestimation."""
    return {
        "mae": fmean(abs(v) for v in residuals),
        "bias": fmean(residuals),
    }


def evaluate(predictions_path, test_path, official_path=None, train_path=None):
    test = read_rows(test_path, UNITS)
    expected = set(test)
    report = {"test_manifest_dishes": len(test)}
    if official_path is not None:
        official = official_ids(official_path)
        expected &= official
        report.update(official_test_dishes=len(official),
                      official_test_dishes_outside_manifest=len(official - set(test)),
                      manifest_dishes_outside_official_test=len(set(test) - official))
    if not expected:
        raise ValueError("no expected test dishes after applying the official split")
    pred = read_rows(predictions_path, [prefix + key for key in UNITS
                                        for prefix in ("true_", "pred_")])
    missing, extra = expected - pred.keys(), pred.keys() - expected
    if missing or extra:
        raise ValueError(f"prediction IDs differ from expected test IDs: "
                         f"{len(missing)} missing ({preview(missing)}), "
                         f"{len(extra)} unexpected ({preview(extra)})")

    ids = sorted(expected)
    report.update(evaluated_dishes=len(ids), bias_definition="prediction minus ground truth",
                  targets={})
    train_medians = {}
    if train_path is not None:
        train = read_rows(train_path, UNITS)
        overlap = train.keys() & (official if official_path is not None else expected)
        if overlap:
            raise ValueError(f"{len(overlap)} train IDs also in test split: {preview(overlap)}")
        train_medians = {key: median(row[key] for row in train.values()) for key in UNITS}
        report["train_dishes_for_median"] = len(train)

    for key, unit in UNITS.items():
        errors = []
        for dish_id in ids:
            true_value = test[dish_id][key]
            # Allow float32 conversions and normal CSV roundoff in the prediction export.
            if not math.isclose(pred[dish_id]["true_" + key], true_value,
                                rel_tol=1e-5, abs_tol=1e-4):
                raise ValueError(f"{dish_id}: true_{key} differs from the test manifest")
            errors.append(pred[dish_id]["pred_" + key] - true_value)
        entry = {"unit": unit, "model": summarize(errors)}
        if train_medians:
            value = train_medians[key]
            entry["train_median"] = {
                "constant_prediction": value,
                **summarize([value - test[dish_id][key] for dish_id in ids]),
            }
        report["targets"][key] = entry
    return report, test, pred, ids


def draw_predictions(path, test, predictions, ids):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6), constrained_layout=True)
    for ax, (key, unit) in zip(axes.flat, UNITS.items()):
        true = [test[dish_id][key] for dish_id in ids]
        estimated = [predictions[dish_id]["pred_" + key] for dish_id in ids]
        ax.scatter(true, estimated, s=10, alpha=0.4, edgecolors="none")
        lo, hi = min(true + estimated), max(true + estimated)
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        ax.plot([lo, hi], [lo, hi], "--", color="0.3", lw=1)
        ax.set(title=key.capitalize(), xlabel=f"Ground truth ({unit})",
               ylabel=f"Prediction ({unit})", xlim=(lo, hi), ylim=(lo, hi))
        ax.set_aspect("equal", adjustable="box")
    axes.flat[-1].set_visible(False)
    fig.suptitle(f"Nutrition5k held-out predictions ({len(ids)} dishes)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--test-manifest", required=True, type=Path)
    parser.add_argument("--official-test-ids", type=Path,
                        help="optional official ID list; expected = test manifest ∩ list")
    parser.add_argument("--train-manifest", type=Path,
                        help="compute an additional constant predictor from training labels")
    parser.add_argument("--output-dir", "--out-dir", type=Path, required=True)
    parser.add_argument("--plot", action="store_true",
                        help="write a scatterplot for all five targets (requires matplotlib)")
    args = parser.parse_args()
    try:
        report, test, predictions, ids = evaluate(
            args.predictions, args.test_manifest, args.official_test_ids, args.train_manifest)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"Evaluation failed: {exc}\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.plot:
        draw_predictions(args.output_dir / "predictions_vs_truth.png", test, predictions, ids)
    (args.output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Evaluated {len(ids)} unique dishes. Bias = prediction minus truth.")
    for key, metric in report["targets"].items():
        model = metric["model"]
        line = (f"{key}: MAE {model['mae']:.4f} {metric['unit']}, "
                f"bias {model['bias']:+.4f} {metric['unit']}")
        if "train_median" in metric:
            line += f", train-median MAE {metric['train_median']['mae']:.4f} {metric['unit']}"
        print(line)


if __name__ == "__main__":
    main()
