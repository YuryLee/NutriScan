"""Compare the base model and RGB-trained LoRA on the intersection of all six outputs."""

import argparse
import csv
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.evaluate import FIELDS

MODES = ("rgb", "blank", "measured")


def read(path):
    records = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (row["cohort"], row["dish_id"], row["mode"])
            if key in records or row["mode"] not in MODES:
                raise ValueError(f"Unexpected or duplicate record in {path}: {key}")
            records[key] = row
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = {"zero_shot": read(args.base), "rgb_lora": read(args.lora)}
    if runs["zero_shot"].keys() != runs["rgb_lora"].keys():
        raise ValueError("Different cohorts, dish IDs, or conditions")
    summary = []
    for cohort in ("cafe1", "cafe2"):
        ids = sorted(d for (c, d, m) in runs["zero_shot"] if c == cohort and m == "rgb")
        keep = []
        for dish in ids:
            rows = [data[cohort, dish, mode] for data in runs.values() for mode in MODES]
            if len({tuple(float(r["true_" + f]) for f in FIELDS) for r in rows}) != 1:
                raise ValueError(f"Ground truth differs for {dish}")
            if all(all(r["pred_" + f] for f in FIELDS) for r in rows):
                keep.append(dish)
        if not keep:
            raise ValueError(f"No common scoreable meals in {cohort}")
        for model, data in runs.items():
            for mode in MODES:
                same = [data[cohort, dish, mode] for dish in keep]
                mae = {f + "_mae": math.fsum(abs(float(r["pred_" + f]) - float(r["true_" + f]))
                                             for r in same) / len(same) for f in FIELDS}
                summary.append(dict(cohort=cohort, model=model, mode=mode, attempted=len(ids),
                                    scored=len(keep), **mae))
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0])
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
