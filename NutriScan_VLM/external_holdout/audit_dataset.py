"""Check the additional overhead cohort against the released images and raw labels."""

import base64
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1] / "NutriScan_baseline"
DATA = BASE / "data/nutrition5k_dataset"
TARGETS = ("calories", "mass", "fat", "carb", "protein")


def table(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def keys(path):
    records = table(path)
    ids = {row["dish_id"] for row in records}
    assert len(ids) == len(records)
    return ids


def capture_time(dish):
    return datetime.fromtimestamp(int(dish.split("_")[1]), timezone.utc)


def main():
    train = keys(BASE / "manifests/author_train_candidate.csv")
    old_test = keys(BASE / "manifests/author_test_candidate.csv")
    old = train | old_test
    truth = {row["dish_id"]: row for row in table(ROOT / "manifest.csv")}
    src = {row["dish_id"]: row for row in table(ROOT / "inventory.csv")}
    release = {row["dish_id"]: row for row in table(ROOT / "official_rgb_objects.csv")}
    assert len(train) == 2595 and len(old_test) == 649 and not (train & old_test)
    assert set(truth) == keys(ROOT / "manifest.csv") == set(src) == set(release) - old
    assert old <= set(release)
    image_root = DATA / "imagery/realsense_overhead"
    assert {p.parent.name for p in image_root.glob("dish_*/rgb.png")} == set(release)
    for dish, obj in release.items():
        raw = (image_root / dish / "rgb.png").read_bytes()
        checksum = base64.b64encode(hashlib.md5(raw).digest()).decode("ascii")
        assert len(raw) == int(obj["size"]) and checksum == obj["md5_base64"], dish
    extra_hashes = {release[d]["md5_base64"] for d in truth}
    assert len(extra_hashes) == len(truth)
    assert not (extra_hashes & {release[d]["md5_base64"] for d in old})

    densities = {int(row["id"]): [float(row[k]) for k in ("cal/g", "fat(g)", "carb(g)", "protein(g)")]
                 for row in table(DATA / "metadata/ingredients_metadata.csv")}
    all_ids = set()
    ingredient_ids = {}
    recipes = {}
    cafe_rows = {}
    max_error = dict.fromkeys(TARGETS, 0.)
    cafe2_mass_error = cafe2_item_error = 0.
    cafe2_item_count = 0
    for cafe in ("cafe1", "cafe2"):
        cafe_rows[cafe] = set()
        with (DATA / f"metadata/dish_metadata_{cafe}.csv").open(encoding="latin1", newline="") as stream:
            for row in csv.reader(stream):
                dish = row[0]
                assert dish not in all_ids and len(row) >= 13 and (len(row) - 6) % 7 == 0
                all_ids.add(dish)
                cafe_rows[cafe].add(dish)
                totals = list(map(float, row[1:6]))
                parts = [row[i:i + 7] for i in range(6, len(row), 7)]
                ingredient_ids[dish] = {int(p[0].split("_")[1]) for p in parts}
                recipes[dish] = tuple(sorted((p[0], float(p[2])) for p in parts))
                summed = [math.fsum(float(p[i]) for p in parts) for i in (3, 2, 4, 5, 6)]
                if cafe == "cafe1":
                    for target, total, calc in zip(TARGETS, totals, summed):
                        max_error[target] = max(max_error[target], abs(total - calc))
                if dish not in truth:
                    continue
                assert src[dish]["cafe"] == cafe
                if cafe == "cafe2":
                    assert [totals[i] for i in (0, 2, 3, 4)] == [0.] * 4
                    assert summed[0] > 0
                    cafe2_item_count += len(parts)
                    cafe2_mass_error = max(cafe2_mass_error, abs(totals[1] - summed[1]))
                    for part in parts:
                        per_gram = densities[int(part[0].split("_")[1])]
                        for value, density in zip(map(float, part[3:]), per_gram):
                            cafe2_item_error = max(cafe2_item_error, abs(value - float(part[2]) * density))
                    expected = [summed[0], totals[1], *summed[2:]]
                else:
                    expected = totals
                for target, value in zip(TARGETS, expected):
                    assert math.isfinite(value) and value >= 0
                    assert math.isclose(float(truth[dish][target]), value, abs_tol=1e-8), (dish, target)
    assert all_ids >= set(release)
    assert max_error["calories"] < 0.001 and cafe2_mass_error < 0.0001 and cafe2_item_error < 1e-9
    assert old <= cafe_rows["cafe1"]
    side = {row["dish_id"]: row["cameras"] for row in table(ROOT / "side_coverage.csv")}
    assert set(side) == all_ids - set(release)
    train_ingredients = set.union(*(ingredient_ids[d] for d in train))
    train_recipes = {recipes[d] for d in train}
    splits = {f.stem: set(f.read_text().splitlines()) for f in (DATA / "dish_ids/splits").glob("*.txt")}
    food_dir = ROOT.parent / "published_inference/foodlmm"
    for split in ("train", "test"):
        splits["fooddialogues_" + split] = set(json.loads((food_dir / f"author_{split}_ids.json").read_text()))
    groups = {}
    for cafe, dishes in cafe_rows.items():
        extra = dishes & set(truth)
        unseen = {d: ingredient_ids[d] - train_ingredients for d in extra}
        groups[cafe] = {
            "metadata_rows": len(dishes), "extra_overhead": len(extra),
            "side_video_only_nonempty_objects": sum(bool(side[d]) for d in dishes & set(side)),
            "missing_both_views": sum(not side[d] for d in dishes & set(side)),
            "extra_samples_with_training_recipe_and_exact_component_weights": sum(recipes[d] in train_recipes for d in extra),
            "extra_samples_with_finetuning_unseen_ingredient_ids": sum(bool(i) for i in unseen.values()),
            "finetuning_unseen_ingredient_ids_in_extra_samples": len(set.union(*unseen.values())),
            "extra_id_overlap": {name: len(ids & extra) for name, ids in splits.items()},
            "extra_first_last_capture_utc": [capture_time(x).isoformat() for x in (min(extra), max(extra))],
        }
    summary = {
        "all_dish_ids": len(all_ids), "overhead_rgb_files_checked_against_gcs_md5": len(release),
        "without_overhead_rgb": len(all_ids - set(release)), "author_reconstructed_train": len(train),
        "author_reconstructed_test": len(old_test), "author_extra_id_overlap": len(old & set(truth)),
        "author_extra_rgb_file_overlap": 0, "extra_rows": len(truth), "groups": groups,
        "days_between_last_old_and_first_cafe2_scan": (
            capture_time(min(cafe_rows["cafe2"] & set(truth))) - capture_time(max(old))
        ).total_seconds() / 86400,
        "cafe1_ingredient_sums_max_absolute_errors": max_error,
        "cafe2_extra_ingredient_rows": cafe2_item_count,
        "cafe2_extra_max_mass_discrepancy_g": cafe2_mass_error,
        "cafe2_extra_max_ingredient_nutrition_vs_density_times_grams_error": cafe2_item_error,
    }
    (ROOT / "dataset_audit.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
