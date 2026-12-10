"""Prepare DFoodTJ-F-Nutr v3 from the official CC0 archive using openpyxl and xlrd."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import zipfile

import openpyxl
import xlrd


ROOT = Path(__file__).resolve().parent
FOLDER = "DFoodTJ-F-Nutr/"
ZIP_MD5 = "b67cc4116e2c734296fbd6cd99cd50bc"
TARGETS = {"calories": "Calorie (kcal)", "mass": "Weight (g)", "fat": "Fat (g)",
           "carb": "Carbohydrate (g)", "protein": "Protein (g)", "fiber": "Fiber (g)"}


def csv_write(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def unambiguous_groups(portions, totals, image_keys):
    images = defaultdict(list)
    food = {}
    for (_, signature), ids in portions.items():
        for n in ids:
            food[n] = signature
            images[image_keys[n]].append(n)
    conflicts = {k for k, ids in images.items() if len({food[n] for n in ids}) > 1
                 or len({tuple(totals[n].values()) for n in ids}) > 1}
    parent = {n: n for n, key in image_keys.items() if key not in conflicts}

    def root(n):
        while n != parent[n]:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for collection in (portions.values(), images.values()):
        for ids in collection:
            good = [n for n in ids if n in parent]
            if good:
                representative = min(root(n) for n in good)
                for n in good:
                    parent[root(n)] = representative
    connected = defaultdict(list)
    for n in parent:
        connected[root(n)].append(n)
    result = sorted((sorted(v) for v in connected.values()), key=min)
    assert all(len({tuple(totals[i].values()) for i in group}) == 1 for group in result)
    stats = dict(distinct_image_signatures=len(images), repeated_image_groups=sum(len(v) > 1 for v in images.values()),
                 files_in_repeated_image_groups=sum(len(v) for v in images.values() if len(v) > 1),
                 conflicting_image_groups=len(conflicts), conflicting_image_files=sum(len(images[k]) for k in conflicts),
                 portion_groups_with_only_conflicted_images=sum(all(image_keys[i] in conflicts for i in ids)
                                                                 for ids in portions.values()))
    return result, stats


def prepare(archive, labels_only, fingerprints=None):
    with zipfile.ZipFile(archive) as z:
        raw = openpyxl.load_workbook(io.BytesIO(z.read(FOLDER + "truth/truth_raw.xlsx")),
                                     data_only=True, read_only=True)
        rows = iter(raw["Sheet1"].values)
        columns = next(rows)
        by_image = defaultdict(list)
        occasions = {}
        for cells in rows:
            row = dict(zip(columns, cells))
            if row["Image ID"] is not None:
                image_number = int(row["Image ID"])
                assert image_number not in occasions
                occasions[image_number] = (row["Patient ID"], row["Date"])
            assert row["Patient ID"] == occasions[image_number][0]
            assert all(math.isfinite(row[name]) and row[name] >= 0 for name in TARGETS.values())
            by_image[image_number].append(row)
        raw.close()
        summary = xlrd.open_workbook(file_contents=z.read(FOLDER + "truth/truth.xls")).sheet_by_index(0)
        summary_columns = summary.row_values(0)
        summary_by_image = {int(summary.cell_value(i, 0)): dict(zip(summary_columns, summary.row_values(i)))
                            for i in range(1, summary.nrows)}
        png_ids = {int(Path(i.filename).stem) for i in z.infolist() if i.filename.endswith(".png")}
        assert set(by_image) == png_ids == set(summary_by_image) == set(range(1, 3281))
        portions = defaultdict(list)
        totals = {}
        disagreement = []
        for n, parts in by_image.items():
            key = tuple(sorted((int(r["Food ID"]), float(r["Weight (g)"])) for r in parts))
            portions[(occasions[n], key)].append(n)
            totals[n] = {k: round(math.fsum(r[col] for r in parts), 6) for k, col in TARGETS.items()}
            for k, col in TARGETS.items():
                if k != "mass" and abs(totals[n][k] - summary_by_image[n][col]) > 0.00001:
                    disagreement.append({"source_image_number": n, "field": k,
                                         "component_sum": totals[n][k], "published_total": summary_by_image[n][col]})

        info = {int(Path(i.filename).stem): i for i in z.infolist() if i.filename.endswith(".png")}
        image_keys = {n: (i.CRC, i.file_size) for n, i in info.items()}
        if fingerprints:
            with fingerprints.open(newline="") as f:
                images = {int(r["source_image_number"]): r for r in csv.DictReader(f)}
            assert set(images) == set(image_keys)
            assert len({r["byte_sha256"] for r in images.values()}) == len(set(image_keys.values()))
            image_keys = {n: r["pixel_sha256"] for n, r in images.items()}
        retained, image_audit = unambiguous_groups(portions, totals, image_keys)
        participant_ids, occasion_ids = {}, {}
        manifest, groups = [], []
        for group_no, nums in enumerate(retained, 1):
            n = min(nums)
            assert all(totals[n] == totals[i] for i in nums)
            assert totals[n]["mass"] > 0 and totals[n]["calories"] > 0
            occ = occasions[n]
            participant = participant_ids.setdefault(occ[0], f"participant_{len(participant_ids) + 1:03d}")
            occasion = occasion_ids.setdefault(occ, f"occasion_{len(occasion_ids) + 1:04d}")
            dish = f"dfood_{n:06d}"
            manifest.append({"dish_id": dish, **{k: totals[n][k] for k in TARGETS if k != "fiber"}})
            groups.append({"dish_id": dish, "source_image_number": n, "participant_group": participant,
                           "occasion_group": occasion, "portion_group": f"portion_{group_no:04d}",
                           "views_with_same_annotation": len(nums)})
            if not labels_only:
                img = z.read(FOLDER + f"img/{n:06d}.png")
                if not img.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
                    raise ValueError(dish)
                dest = ROOT / "images" / dish / "rgb.png"
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists() or dest.read_bytes() != img:
                    temp = dest.with_suffix(".tmp")
                    temp.write_bytes(img)
                    temp.replace(dest)
        suffix = "_verified" if fingerprints else ""
        csv_write(f"manifest{suffix}.csv", manifest)
        csv_write(f"groups{suffix}.csv", groups)
        selected_foods = [{r["Food ID"] for r in by_image[g["source_image_number"]]} for g in groups]
        csv_write(f"food_counts{suffix}.csv", [
            {"dish_id": g["dish_id"], "num_food_types": len(foods)}
            for g, foods in zip(groups, selected_foods)
        ])
        audit = dict(source_doi="10.57760/sciencedb.28012", version="V3", license="CC0 1.0",
                     filename="DFoodTJ-F-Nutr.zip", official_archive_bytes=4247942139,
                     official_archive_md5=ZIP_MD5, actual_archive_md5=None,
                     source_images=len(png_ids), raw_occasion_count=len(set(occasions.values())),
                     raw_portions=len(portions), portions=len(manifest), occasions=len(occasion_ids),
                     participants=len(participant_ids), ingredient_rows=sum(map(len, by_image.values())),
                     retained_distinct_food_ids=len(set.union(*selected_foods)),
                     retained_single_food_category=sum(len(xs) == 1 for xs in selected_foods),
                     retained_multiple_food_categories=sum(len(xs) > 1 for xs in selected_foods),
                     raw_portion_group_sizes=dict(Counter(map(len, portions.values()))),
                     retained_group_sizes=dict(Counter(map(len, retained))), duplicate_audit=image_audit,
                     item_sum_vs_summary_disagreements=disagreement,
                     chosen_view="lowest remaining source image number in the connected group of equal images and equal occasion/food-ID/gram servings",
                     label_rule="sum the columns in truth_raw.xlsx for the selected image",
                     angle_field_present=False, target_units={"calories": "kcal", "mass": "g", "fat": "g",
                                                              "carb": "g", "protein": "g"})
        if not fingerprints:
            assert (len(manifest), len(occasion_ids), len(participant_ids)) == (2176, 908, 91)
    if not labels_only:
        with archive.open("rb") as f:
            digest = hashlib.md5()
            while block := f.read(4 * 1024 * 1024):
                digest.update(block)
        assert digest.hexdigest() == ZIP_MD5
        audit["actual_archive_md5"] = digest.hexdigest()
    audit["image_matching"] = "oriented RGB pixel SHA-256" if fingerprints else "CRC32 and uncompressed file size"
    (ROOT / f"data_audit{suffix}.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"{len(manifest)} distinct labelled portions, {len(occasion_ids)} meal occasions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "source/DFoodTJ-F-Nutr.zip")
    parser.add_argument("--labels-only", action="store_true")
    parser.add_argument("--fingerprints", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.labels_only, args.fingerprints)
