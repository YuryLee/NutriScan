"""Validate a rerun against its original 649-dish protocol and export predictions."""

import csv
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from scripts.evaluate import indexed, parse_response  # noqa: E402


def main():
    manifest = HERE.parent / "manifest.csv"
    with manifest.open(newline="") as handle:
        dishes = list(indexed(csv.DictReader(handle)))
    name = "direct_lora_raw"
    raw = HERE / f"{name}.jsonl"
    actual = json.loads((HERE / f"{name}.config.json").read_text())
    reference = json.loads(
        (PROJECT / "direct_qwen35/results" / f"{name}.config.json").read_text()
    )
    run_specific = {
        "replicas", "device_types", "test_count", "manifest_sha256",
    }
    differences = {
        key for key in reference.keys() | actual.keys()
        if reference.get(key) != actual.get(key)
    }
    if differences - run_specific:
        raise ValueError(f"Different inference protocol: {differences - run_specific}")
    if actual["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("Manifest changed after inference")

    with raw.open() as handle:
        outputs = indexed(json.loads(line) for line in handle)
    if list(outputs) != dishes or actual["test_count"] != len(dishes):
        raise ValueError("Raw outputs and manifest IDs do not match")
    fields = {
        "calories": "calories_kcal", "mass": "mass_g", "fat": "fat_g",
        "carb": "carb_g", "protein": "protein_g",
    }
    with (HERE / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dish_id", *fields, "status"])
        writer.writeheader()
        for dish, row in outputs.items():
            status, values = parse_response(row["response"])
            writer.writerow({
                "dish_id": dish, "status": status,
                **{key: (values or {}).get(field) for key, field in fields.items()},
            })


if __name__ == "__main__":
    main()
