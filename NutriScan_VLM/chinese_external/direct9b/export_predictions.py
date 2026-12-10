"""Verify both DFood-TJ whole-meal runs against the frozen Nutrition5k protocols."""

import csv
import hashlib
import json
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parents[1]
PROJECT = EXPERIMENT.parent
sys.path.insert(0, str(PROJECT))
from scripts.evaluate import FIELDS, TARGETS, indexed, parse_response


def export(variant, stem, manifest, dishes):
    out = EXPERIMENT / variant
    config_file = f"{stem}.config.json"
    actual = json.loads((out / config_file).read_text())
    reference = json.loads((PROJECT / "external_holdout" / variant / config_file).read_text())
    run_specific = {"replicas", "device_types", "test_count", "manifest_sha256"}
    differences = {
        key for key in actual.keys() | reference.keys()
        if reference.get(key) != actual.get(key) and key not in run_specific
    }
    if differences or actual["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError(f"Manifest or inference configuration mismatch in {variant}: {differences}")
    with (out / f"{stem}.jsonl").open() as stream:
        outputs = indexed(json.loads(line) for line in stream)
    if list(outputs) != dishes or len(dishes) != actual["test_count"]:
        raise ValueError(f"Prediction IDs differ from manifest for {variant}")
    with (out / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dish_id", "calories", "mass", "fat", "carb", "protein", "status"])
        writer.writeheader()
        for dish, record in outputs.items():
            status, quantities = parse_response(record["response"])
            values = {target: (quantities or {}).get(field) for target, field in zip(TARGETS, FIELDS)}
            writer.writerow({"dish_id": dish, "status": status, **values})


if __name__ == "__main__":
    manifest = EXPERIMENT / "manifest.csv"
    with manifest.open(newline="") as stream:
        dishes = list(indexed(csv.DictReader(stream)))
    export("direct9b", "direct_lora_raw", manifest, dishes)
    export("direct9b_zero", "raw", manifest, dishes)
