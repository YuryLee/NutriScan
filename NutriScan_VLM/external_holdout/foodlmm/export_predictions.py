"""Verify the published FoodDialogues splits and export the fixed-head predictions."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "published_inference" / "foodlmm"
FIELDS = {"calories": "calories_kcal", "mass": "mass_g", "fat": "fat_g",
          "carb": "carb_g", "protein": "protein_g"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_weights():
    revisions, weights = {}, {}
    for folder, manifest in (("checkpoint", "model_manifest"), ("clip", "clip_manifest")):
        source = json.loads((SOURCE / f"{manifest}.json").read_text())
        revisions[source["id"]] = source["sha"]
        for metadata in source["siblings"]:
            path = SOURCE / folder / metadata["rfilename"]
            if path.is_file() and metadata.get("lfs"):
                digest = sha256(path)
                if digest != metadata["lfs"]["sha256"]:
                    raise ValueError(f"Mismatch between local weights and release: {path}")
                weights[str(path.relative_to(SOURCE))] = digest
    return revisions, weights


def main():
    manifest = HERE.parent / "manifest.csv"
    with manifest.open(newline="") as handle:
        dishes = [row["dish_id"] for row in csv.DictReader(handle)]
    with (HERE.parent / "inventory.csv").open(newline="") as handle:
        cafe = {r["dish_id"]: r["cafe"] for r in csv.DictReader(handle)}
    raw = HERE / "raw.jsonl"
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    if len(set(dishes)) != len(dishes) or [r["dish_id"] for r in rows] != dishes:
        raise ValueError("Incomplete or unordered raw output")
    upstream_files = {x["path"]: x for x in json.loads((SOURCE / "data_files.json").read_text())}
    by_dish = {}
    hashes = {}
    for split in ("train", "test"):
        path = SOURCE / f"author_{split}_ids.json"
        data = path.read_bytes()
        oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if oid != upstream_files[f"{split}_id.json"]["oid"]:
            raise ValueError(f"FoodDialogues {split} list differs from the published one")
        hashes[split] = hashlib.sha256(data).hexdigest()
        for dish in json.loads(data):
            if dish in by_dish:
                raise ValueError("Duplicate dish ID in FoodDialogues split files")
            by_dish[dish] = split

    results = HERE / "predictions.csv"
    overlap = HERE / "fooddialogues_membership.csv"
    counts = Counter()
    with results.open("w",newline="") as predictions, overlap.open("w",newline="") as membership:
        writer = csv.DictWriter(predictions, fieldnames=["dish_id", *FIELDS, "status"])
        split_writer = csv.writer(membership)
        writer.writeheader()
        split_writer.writerow(["dish_id", "cafe", "fooddialogues_split"])
        for row in rows:
            dish = row["dish_id"]
            split = by_dish.get(dish, "unlisted")
            counts[cafe[dish], split] += 1
            split_writer.writerow([dish, cafe[dish], split])
            numbers = {}
            for key, field in FIELDS.items():
                values = row["head_values"][field]
                if len(values) != 1 or not math.isfinite(values[0]) or row["predictions"][field] != values[0]:
                    raise ValueError(f"Incomplete output at {dish}, {field}")
                numbers[key] = values[0]
            writer.writerow({"dish_id": dish, **numbers, "status": "numeric_head"})

    revisions, weights = verify_weights()
    report = {
        "rows": len(rows), "batch_size": 16, "precision": "bfloat16",
        "fixed_template": "TOTAL_DETAILS_NUTRITION[0]",
        "published_revisions": revisions, "verified_release_sha256": weights,
        "manifest_sha256": sha256(manifest), "raw_sha256": sha256(raw),
        "predictions_sha256": sha256(results), "membership_sha256": sha256(overlap),
        "inference_code_sha256": sha256(SOURCE / "infer.py"), "split_sha256": hashes,
        "cohorts": {f"{cafe}.{split}": count for (cafe, split), count in sorted(counts.items())}
    }
    (HERE / "audit.json").write_text(json.dumps(report,indent=2) + "\n")


if __name__ == "__main__":
    main()
