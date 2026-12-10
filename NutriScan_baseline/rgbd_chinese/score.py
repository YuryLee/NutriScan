"""Score the DFood-TJ ResNet comparison on common images with participant-clustered intervals."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE.parent))
from NutriScan_baseline.rgbd.score import SEEDS, TARGETS, read
from NutriScan_VLM.rgbd_chinese.score import bootstrap_participants, participant_groups


def dish_ids(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return [r["dish_id"] for r in csv.DictReader(stream)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--manifests", type=Path, required=True)
    p.add_argument("--source-zip", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    ids = dish_ids(a.manifests / "test_dfood_raw.csv")
    clean = dish_ids(a.manifests / "test_dfood_clean.csv")
    train = dish_ids(a.manifests / "train_dfood.csv")
    groups = participant_groups(a.source_zip)
    assert len(ids) == len(set(ids)) == 656 and len(set(clean)) == len(clean) == 477
    assert set(clean) < set(ids) and len(set(train)) == 1663
    assert {groups[d] for d in train}.isdisjoint(groups[d] for d in ids)
    errors, truth = {}, None
    for mode, folder, suffix in (("rgb", "rgb", ""), ("relative", "rgbd", ""), ("ablated", "rgbd", "_blank")):
        per_seed = []
        for seed in SEEDS:
            seen, actual, predicted = read(a.runs / folder / f"seed_{seed}{suffix}.csv", "dfood")
            assert seen == ids
            if truth is None:
                truth = actual
            assert np.array_equal(actual, truth)
            per_seed.append(np.abs(predicted - actual))
        errors[mode] = np.stack(per_seed)
    report = {}
    index = {d: i for i, d in enumerate(ids)}
    for cohort, subset in (("raw", ids), ("clean", clean)):
        rows = [index[d] for d in subset]
        people = [groups[d] for d in subset]
        assert len(set(people)) == 10
        per_meal = {k: e[:, rows, :].mean(axis=0) for k, e in errors.items()}
        delta = per_meal["relative"] - per_meal["rgb"]
        lo, hi = bootstrap_participants(delta, people)
        report[cohort] = dict(meals=len(rows), participants=len(set(people)), seeds=list(SEEDS),
                              mae={k: dict(zip(TARGETS, v.mean(axis=0))) for k, v in per_meal.items()},
                              delta={k: dict(value=d, lower95=l, upper95=h) for k, d, l, h in
                                     zip(TARGETS, delta.mean(axis=0), lo, hi)},
                              per_seed_mae={k: {str(s): dict(zip(TARGETS, e[i, rows].mean(axis=0)))
                                                for i, s in enumerate(SEEDS)} for k, e in errors.items()})
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
