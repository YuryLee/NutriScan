"""Rebuild the extra overhead-image labels from the public Nutrition5k metadata."""

import argparse
import csv
from collections import Counter
from pathlib import Path
import shutil


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "NutriScan_baseline"
TARGETS = ("calories", "mass", "fat", "carb", "protein")


def read_ids(path):
    with path.open(newline="") as stream:
        return {row["dish_id"] for row in csv.DictReader(stream)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-manifests", type=Path,
                        help="Also export the two Nutrition5k test manifests for RGB-D evaluation")
    args = parser.parse_args()
    available = read_ids(HERE / "official_rgb_objects.csv")
    known = set()
    for split in ("train", "test"):
        known.update(read_ids(BASE / "manifests" / f"author_{split}_candidate.csv"))
    wanted = available - known
    labels, cafes = {}, {}
    for cafe in ("cafe1", "cafe2"):
        path = BASE / "data/nutrition5k_dataset/metadata" / f"dish_metadata_{cafe}.csv"
        with path.open(encoding="latin1", newline="") as stream:
            for dish, kcal, mass, fat, carb, protein, *items in csv.reader(stream):
                if dish not in wanted:
                    continue
                if dish in cafes:
                    raise ValueError(f"Duplicate official metadata for {dish}")
                if cafe == "cafe2":
                    if len(items) % 7 or not items:
                        raise ValueError(f"Invalid ingredient records for {dish}")
                    # Accumulate in the published ingredient order to keep archived CSV hashes stable.
                    totals = [0.0] * 4
                    for offset in range(0, len(items), 7):
                        for i in range(4):
                            totals[i] += float(items[offset + 3 + i])
                    kcal, fat, carb, protein = totals
                else:
                    kcal, fat, carb, protein = map(float, (kcal, fat, carb, protein))
                labels[dish] = (kcal, mass, fat, carb, protein)
                cafes[dish] = cafe
    if set(labels) != wanted or Counter(cafes.values()) != {"cafe1": 18, "cafe2": 228}:
        raise ValueError("The public RGB index and the reconstructed split do not match the study")

    with (HERE / "manifest.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dish_id", *TARGETS))
        writer.writerows((dish, *labels[dish]) for dish in sorted(wanted))
    with (HERE / "inventory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dish_id", "cafe"))
        writer.writerows((dish, cafes[dish]) for dish in sorted(wanted))
    if args.test_manifests:
        args.test_manifests.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(BASE / "manifests/author_test_candidate.csv", args.test_manifests / "test_cafe1.csv")
        with (args.test_manifests / "test_cafe2.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("dish_id", *TARGETS))
            writer.writerows((dish, *labels[dish]) for dish in sorted(wanted) if cafes[dish] == "cafe2")


if __name__ == "__main__":
    main()
