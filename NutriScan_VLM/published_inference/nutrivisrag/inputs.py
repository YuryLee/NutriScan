"""Author-split evaluation IDs and training-only multimodal reference annotations."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
BASE = HERE.parents[2] / "NutriScan_baseline"
IMAGES = BASE / "data/nutrition5k_dataset/imagery/realsense_overhead"
META = BASE / "data/nutrition5k_dataset/metadata"
FIELDS = {"calories_kcal":"calories", "mass_g":"mass", "carb_g":"carb", "protein_g":"protein", "fat_g":"fat"}

def manifest(split):
    with (BASE / f"manifests/author_{split}_candidate.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))

def annotations():
    refs = {r["dish_id"] : {"total":{k:round(float(r[v]),2) for k,v in FIELDS.items()}, "items": []}
            for r in manifest("train")}
    for path in sorted(META.glob("dish_metadata_cafe*.csv")):
        with path.open(encoding="latin1",newline="") as handle:
            for row in csv.reader(handle):
                if row[0] not in refs:
                    continue
                for i in range(6,len(row),7):
                    refs[row[0]]["items"].append(dict(
                        food=row[i+1], mass_g=round(float(row[i+2]),2),
                        calories_kcal=round(float(row[i+3]),2), fat_g=round(float(row[i+4]),2),
                        carb_g=round(float(row[i+5]),2), protein_g=round(float(row[i+6]),2)))
    assert len(refs)==2595 and all(v["items"] for v in refs.values())
    return refs

def query_ids():
    return [r["dish_id"] for r in manifest("test")]

def read_neighbors():
    return json.loads((RESULTS / "neighbors.json").read_text())
