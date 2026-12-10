"""Create dish-level manifests using the official split for overhead capture."""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/nutrition5k_dataset"
COLUMNS = ["dish_id", "calories", "mass", "fat", "carb", "protein"]


def main():
    images = {
        p.parent.name
        for p in (DATA / "imagery/realsense_overhead").glob("dish_*/rgb.png")
    }
    if len(images) != 3490:
        raise SystemExit(
            f"Expected complete public overhead release (3490 pictures), found {len(images)}."
        )
    targets = {}
    for path in sorted((DATA / "metadata").glob("dish_metadata_cafe*.csv")):
        with path.open(newline="", encoding="latin-1") as fp:
            for row in csv.reader(fp):
                dish = row[0]
                vals = list(map(float, row[1:6]))
                if (
                    dish in targets
                    or len(vals) != 5
                    or not all(math.isfinite(x) for x in vals)
                ):
                    raise ValueError(f"Invalid/duplicate dish {dish}")
                targets[dish] = vals
    out = ROOT / "manifests"
    out.mkdir(exist_ok=True)
    report = {
        "total_rgb": len(images),
        "total_labels": len(targets),
        "split_prefix": "depth",
    }
    used = set()
    for split in ("train", "test"):
        official = (DATA / f"dish_ids/splits/depth_{split}_ids.txt").read_text().split()
        assert len(official) == len(set(official)) and not (used & set(official))
        used.update(official)
        keep = sorted(set(official) & images & targets.keys())
        report[split] = {
            "official_count": len(official),
            "included": len(keep),
            "missing_image": sorted(set(official) - images),
            "missing_label": sorted(set(official) - targets.keys()),
        }
        with (out / f"{split}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            w.writerows([dish, *targets[dish]] for dish in keep)
    report["images_outside_official_split"] = len(images - used)
    (out / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
