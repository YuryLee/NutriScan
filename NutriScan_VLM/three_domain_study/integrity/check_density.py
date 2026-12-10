"""Check agreement between v3 published DFood nutrient labels and its composition table."""

import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import openpyxl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NAMES = {
    "calories": "Energy mass density (kcal/g)",
    "protein": "Protein mass density (g/g)",
    "carb": "Carbohydrate mass density (g/g)",
    "fat": "Fat mass density (g/g)",
}


def records(path, member):
    with ZipFile(path) as z:
        w = openpyxl.load_workbook(io.BytesIO(z.read(member)), data_only=True, read_only=True)
        rows = iter(w.active.values)
        header = next(rows)
        for r in rows:
            if any(v is not None for v in r):
                yield dict(zip(header,r))
        w.close()


def main():
    den = {}
    for row in records(ROOT / "seg_weight/DFoodTJ-Nutr.zip", "DFoodTJ-Nutr/density.xlsx"):
        if row["Food ID"] is not None:
            den[int(row["Food ID"])] = {k:float(row[v]) for k,v in NAMES.items()}
    calc = defaultdict(lambda:defaultdict(float))
    did = None
    for r in records(ROOT.parent / "chinese_external/source/DFoodTJ-F-Nutr.zip",
                     "DFoodTJ-F-Nutr/truth/truth_raw.xlsx"):
        if r["Image ID"] is not None:
            did = f'dfood_{int(r["Image ID"]):06}'
        g = float(r["Weight (g)"])
        values=den[int(r["Food ID"])]
        for name,density in values.items():calc[did][name] += g*density
        calc[did]["mass"] += g
    report = {}
    for cohort in ["dfood_raw","dfood_clean"]:
        with (ROOT / f"manifests/test_{cohort}.csv").open() as f: truth=list(csv.DictReader(f))
        values={}
        for field in tuple(NAMES)+("mass",):
            errors = [abs(calc[r["dish_id"]][field]-float(r[field])) for r in truth]
            values[field] = dict(mae=math.fsum(errors)/len(errors),max_error=max(errors),
                                 images_different_by_more_than_1e_5=sum(e>1e-5 for e in errors))
        report[cohort] = {"n":len(truth),"actual_class_and_mass_lookup":values}
    (HERE/"density_audit.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
