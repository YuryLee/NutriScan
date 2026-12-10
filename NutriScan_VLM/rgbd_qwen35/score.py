"""Score matched RGB / measured-depth / blank-depth meal predictions and bootstrap capture days."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate import FIELDS, TARGETS, indexed, parse_response


def bootstrap_by_day(diffs, days):
    # Keep correlated scans together, and preserve meal-weighting when resampling clusters.
    labels, which = np.unique(days, return_inverse=True)
    n = len(labels)
    sizes = np.bincount(which)
    totals = np.zeros((n, diffs.shape[1]), dtype=float)
    np.add.at(totals, which, diffs)
    rng = np.random.default_rng(20261210)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=10000)
    return np.quantile((counts @ totals) / (counts @ sizes)[:, None], [0.025, 0.975], axis=0)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifests", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--rgb-cafe1", type=Path, required=True)
    p.add_argument("--rgb-cafe2", type=Path, required=True)
    p.add_argument("--summary", type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads((args.run / "run.json").read_text())
    assert cfg["limit"] is None
    paired = {"measured": {}, "blank": {}}
    for batch in sorted(args.run.glob("batch_*.json")):
        for row in json.loads(batch.read_text()):
            group = paired[row["mode"]]
            assert row["dish_id"] not in group
            group[row["dish_id"]] = parse_response(row["response"])[1]
    scores, effects, per_meal = [], [], []
    all_ids = set()
    for index, (cohort, rgb_file) in enumerate((("cafe1", args.rgb_cafe1), ("cafe2", args.rgb_cafe2))):
        manifest = args.manifests / f"test_{cohort}.csv"
        assert hashlib.sha256(manifest.read_bytes()).hexdigest() == cfg["manifest_sha256"][index]
        with manifest.open(newline="") as f:
            truth = indexed(csv.DictReader(f))
        with rgb_file.open() as f:
            base_rows = indexed(json.loads(line) for line in f)
        rgb_config = json.loads(rgb_file.with_suffix(".config.json").read_text())
        for key in ("adapter_sha256", "weight_index_sha256"):
            assert rgb_config[key] == cfg[key], key
        assert (rgb_config["adapter"] is None) == (cfg["adapter_sha256"] is None)
        assert rgb_config["config_sha256"] == cfg["model_config_sha256"]
        assert rgb_config["image_size"] == cfg["image_size"] and rgb_config["vision_tokens"] == 100
        assert rgb_config["precision"] == cfg["precision"] and rgb_config["attention"] == cfg["attention"]
        assert not rgb_config["enable_thinking"] and rgb_config["num_beams"] == 1
        assert rgb_config["max_new_tokens"] == cfg["max_new_tokens"] and not rgb_config["do_sample"]
        assert not (all_ids & truth.keys()) and len(truth) == (649,228)[index]
        original_count = len(truth)
        assert cfg["empty_depth_dishes"] == ["dish_1564159636"]
        truth = {d: row for d, row in truth.items() if d not in cfg["empty_depth_dishes"]}
        assert len(truth) == (648, 228)[index]
        all_ids.update(truth)
        predictions = {"rgb": {d: parse_response(base_rows[d]["response"])[1] for d in truth}, **paired}
        keep = [d for d in truth if all(group[d] is not None for group in predictions.values())]
        if not keep:
            raise ValueError(f"No mutually scoreable rows in {cohort}")
        days = [datetime.fromtimestamp(int(d.split("_")[1]), ZoneInfo("America/Los_Angeles")).date().isoformat()
                for d in keep]
        y = np.array([[float(truth[d][target]) for target in TARGETS] for d in keep])
        errors = {}
        for mode, pred in predictions.items():
            yhat = np.array([[pred[d][field] for field in FIELDS] for d in keep])
            errors[mode] = np.abs(yhat - y)
            means = errors[mode].mean(axis=0)
            scores.append(dict(cohort=cohort, mode=mode, original=original_count, attempted=len(truth),
                               valid=sum(pred[d] is not None for d in truth), scored=len(keep),
                               **{f"{k}_mae": float(v) for k, v in zip(FIELDS, means)}))
            for d in truth:
                row = dict(cohort=cohort, dish_id=d, mode=mode, shared=d in keep)
                row.update({f"true_{k}": truth[d][t] for k,t in zip(FIELDS,TARGETS)})
                row.update({f"pred_{k}": pred[d][k] if pred[d] else "" for k in FIELDS})
                per_meal.append(row)
        for ref in ("rgb", "blank"):
            delta = errors["measured"] - errors[ref]
            lo, hi = bootstrap_by_day(delta, days)
            for field, point, lower, upper in zip(FIELDS, delta.mean(axis=0), lo, hi):
                effects.append(dict(cohort=cohort, contrast=f"measured_minus_{ref}", field=field,
                                    scored=len(keep), capture_days=len(set(days)),
                                    delta_mae=float(point), lower95=float(lower), upper95=float(upper)))
    assert set(paired["measured"]) == set(paired["blank"]) == all_ids
    args.summary.mkdir(exist_ok=True, parents=True)
    write_csv(args.summary / "metrics.csv", scores)
    write_csv(args.summary / "paired_effects.csv", effects)
    write_csv(args.run / "per_meal.csv", per_meal)


if __name__ == "__main__":
    main()
