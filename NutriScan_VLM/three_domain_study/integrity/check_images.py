"""Check the image files in both training domains against all evaluation pictures."""
import base64
import csv
import hashlib
import io
import json
import struct
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from itertools import product
from pathlib import Path

from PIL import Image, ImageOps

OUT = Path(__file__).resolve().parent
STUDY = OUT.parent
HERE = STUDY.parent
N5 = HERE.parent / "NutriScan_baseline/data/nutrition5k_dataset"
TRAIN = ("train_cafe1", "train_dfood")
EVAL = ("test_cafe1", "test_cafe2", "test_dfood_raw", "test_dfood_clean")


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def inspect(row):
    dish = row["dish_id"]
    raw = Path(row["image_path"]).read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        h = hashlib.sha256(struct.pack(">II", *rgb.size))
        h.update(rgb.tobytes())
    md5 = base64.b64encode(hashlib.md5(raw).digest()).decode()
    return dish, (hashlib.sha256(raw).hexdigest(), h.hexdigest(), md5)


def make_groups(cohort, signatures, col):
    groups = defaultdict(set)
    for k in cohort:
        groups[signatures[k][col]].add(k)
    return groups


def main():
    m = STUDY / "manifests"
    lookup = {}
    cohorts = {}
    for name in TRAIN + EVAL:
        records = rows(m / (name + ".csv"))
        keys = {r["dish_id"] for r in records}
        assert len(keys) == len(records)
        cohorts[name] = keys
        for r in records:
            if r["dish_id"] in lookup:
                assert r == lookup[r["dish_id"]]
            lookup[r["dish_id"]] = r
    assert len(lookup) == 5791
    with ThreadPoolExecutor(max_workers=8) as pool:
        sig = dict(pool.map(inspect, lookup.values()))
    official = {r["dish_id"]: r["md5_base64"]
                for r in rows(HERE / "external_holdout/official_rgb_objects.csv")}
    dfood = {f'dfood_{int(r["source_image_number"]):06d}': r
             for r in rows(HERE / "chinese_external/image_fingerprints.csv")}
    for k, (bytes_hash, rgb_hash, md5) in sig.items():
        if k.startswith("dish_"):
            assert official[k] == md5, k
        else:
            assert dfood[k]["byte_sha256"] == bytes_hash and dfood[k]["pixel_sha256"] == rgb_hash, k
    report = {"files_verified": len(sig), "n5_official_md5_verified": sum(k.startswith("dish_") for k in sig),
              "df_archive_hash_verified": sum(k.startswith("dfood_") for k in sig), "within": {}, "pairs": []}
    for name, ids in cohorts.items():
        report["within"][name] = {"rows": len(ids), "distinct_bytes": len({sig[k][0] for k in ids}),
                                  "distinct_rgb": len({sig[k][1] for k in ids})}
    hits = []
    for left, right in product(TRAIN, EVAL):
        a, b = cohorts[left], cohorts[right]
        report_row = {"train": left, "test": right, "same_dish_ids": len(a & b)}
        for col, key in [(0, "byte_sha256"), (1, "oriented_rgb_sha256")]:
            lhs = make_groups(a, sig, col)
            rhs = make_groups(b, sig, col)
            cross = sorted(set(lhs) & set(rhs))
            report_row[key] = {"unique_shared": len(cross), "train_rows": sum(len(lhs[s]) for s in cross),
                               "test_rows": sum(len(rhs[s]) for s in cross)}
            for s in cross:
                hits.append({"train": left, "test": right, "comparison": key,
                             "train_ids": sorted(lhs[s]), "test_ids": sorted(rhs[s])})
        report["pairs"].append(report_row)
    # Identical measured ingredient ID/grams lists are shared labels, not proof of identical photos.
    recipes = {}
    for cafe in ("cafe1", "cafe2"):
        with (N5 / f"metadata/dish_metadata_{cafe}.csv").open(encoding="latin1", newline="") as f:
            for r in csv.reader(f):
                recipes[r[0]] = tuple(sorted((r[i], Decimal(r[i+2])) for i in range(6, len(r), 7)))
    report["recipe_signature"] = {}
    for right in ("test_cafe1", "test_cafe2"):
        train = defaultdict(set)
        test = defaultdict(set)
        for k in cohorts["train_cafe1"]:
            train[recipes[k]].add(k)
        for k in cohorts[right]:
            test[recipes[k]].add(k)
        both = set(train) & set(test)
        report["recipe_signature"][right] = {"same_numeric_ingredient_lists":len(both),
                                             "train_ids":sum(len(train[s]) for s in both),
                                             "eval_ids":sum(len(test[s]) for s in both)}
    scale_data = {r["dish_id"]: r["scale_visibility"] for r in rows(HERE / "chinese_external/scale_audit.csv")}
    report["scale_visibility"] = {"whole_audit": dict(Counter(scale_data.values()))}
    for name in ("train_dfood","test_dfood_raw","test_dfood_clean"):
        report["scale_visibility"][name] = dict(Counter(v for k, v in scale_data.items() if k in cohorts[name]))
    raw_groups = make_groups(cohorts["test_dfood_raw"], sig, 1)
    duplicates = [ds for ds in raw_groups.values() if len(ds) > 1]
    keys = ("calories", "mass", "protein", "carb", "fat")
    inconsistent = [ds for ds in duplicates if len({tuple(float(lookup[k][f]) for f in keys) for k in ds}) > 1]
    report["raw_dfood_eval_label_conflicts_within_656"] = {
        "identical_rgb_groups": len(duplicates), "rows_in_identical_rgb_groups": sum(map(len, duplicates)),
        "identical_rgb_groups_with_discordant_five_labels": len(inconsistent),
        "rows_in_discordant_groups": sum(map(len, inconsistent)),
        "largest_calorie_span": max(max(float(lookup[k]["calories"]) for k in ds)
                                    - min(float(lookup[k]["calories"]) for k in ds) for ds in inconsistent)}
    report["exact_hits"] = hits
    (OUT / "image_audit.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()
