"""Verify the base-only generation protocol and extract its five raw predictions."""

import csv
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from scripts.evaluate import FIELDS, TARGETS, indexed, parse_response


def main():
    manifest = HERE.parent / "manifest.csv"
    with manifest.open(newline="") as stream:
        expected = list(indexed(csv.DictReader(stream)))
    config = json.loads((HERE / "raw.config.json").read_text())
    lora = json.loads((HERE.parent / "direct9b/direct_lora_raw.config.json").read_text())
    if config["adapter"] is not None or config["adapter_sha256"] is not None:
        raise ValueError("Zero-shot inference unexpectedly used an adapter")
    if config["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("The test manifest changed after inference")
    differences = {key for key in config.keys() | lora.keys() if config.get(key) != lora.get(key)}
    unexpected = differences - {"adapter", "adapter_sha256", "device_types", "replicas"}
    if unexpected:
        raise ValueError(f"Protocol differs from direct LoRA in {sorted(unexpected)}")
    with (HERE / "raw.jsonl").open() as stream:
        records = indexed(json.loads(line) for line in stream)
    if list(records) != expected or len(expected) != config["test_count"]:
        raise ValueError("Generated dish IDs differ from the test manifest")
    with (HERE / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dish_id", "calories", "mass", "fat", "carb", "protein", "status"])
        writer.writeheader()
        for dish, record in records.items():
            status, quantities = parse_response(record["response"])
            values = {target: (quantities or {}).get(field) for target, field in zip(TARGETS, FIELDS)}
            writer.writerow({"dish_id": dish, **values, "status": status})


if __name__ == "__main__":
    main()
