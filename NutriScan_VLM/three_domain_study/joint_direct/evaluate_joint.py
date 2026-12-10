"""Prepare the inference-only image tree or score the joint adapter's saved raw answers."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from evaluate import FIELDS, TARGETS, parse_response

MANIFEST = HERE.parent / "manifests/test_extended.csv"
RAW = HERE / "predictions.jsonl"
IMAGE_ROOT = HERE / "test_images"


def read_manifest():
    with MANIFEST.open(newline="") as f:
        rows = list(csv.DictReader(f))
    counts = Counter(row["domain"] for row in rows)
    if counts != Counter(cafe1=649, cafe2=228, dfood=656) or len(rows) != len(
        {row["dish_id"] for row in rows}
    ):
        raise ValueError(f"Unexpected test composition {counts}")
    return rows


def prepare(rows):
    IMAGE_ROOT.mkdir(exist_ok=True)
    for row in rows:
        original = Path(row["image_path"])
        if not original.is_file():
            raise FileNotFoundError(original)
        path = IMAGE_ROOT / row["dish_id"]
        if original.name == "rgb.png":
            expected = original.parent.resolve()
            if not path.exists():
                path.symlink_to(expected, target_is_directory=True)
            if path.resolve() != expected:
                raise ValueError(path)
        else:
            path.mkdir(exist_ok=True)
            image = path / "rgb.png"
            if not image.exists():
                image.symlink_to(original.resolve())
            if image.resolve() != original.resolve():
                raise ValueError(image)


def score(rows):
    with RAW.open() as f:
        raw = [json.loads(line) for line in f]
    if [r["dish_id"] for r in raw] != [r["dish_id"] for r in rows]:
        raise ValueError("Raw predictions do not match the test manifest")
    result = {}
    with (HERE / "predictions.csv").open("w", newline="") as f:
        columns = [
            "dish_id",
            "domain",
            "status",
            *["true_" + c for c in TARGETS],
            *["pred_" + c for c in TARGETS],
        ]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row, record in zip(rows, raw):
            status, values = parse_response(record["response"])
            domain = row["domain"]
            stats = result.setdefault(
                domain,
                dict(
                    attempted=0,
                    valid=0,
                    statuses=Counter(),
                    mae={key: 0.0 for key in FIELDS},
                ),
            )
            stats["statuses"][status] += 1
            stats["attempted"] += 1
            entry = dict(dish_id=row["dish_id"], domain=domain, status=status)
            for key, field in zip(TARGETS, FIELDS):
                target = float(row[key])
                entry["true_" + key] = target
                entry["pred_" + key] = None if values is None else values[field]
                if values is not None:
                    stats["mae"][field] += abs(values[field] - target)
            stats["valid"] += values is not None
            writer.writerow(entry)
    for group in result.values():
        group["mae"] = {key: val / group["valid"] for key, val in group["mae"].items()}
    (HERE / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    operations = {"prepare": prepare, "score": score}
    if len(sys.argv) != 2 or sys.argv[1] not in operations:
        sys.exit("Use prepare or score")
    operations[sys.argv[1]](read_manifest())
