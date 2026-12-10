"""Intersect the pre-existing blinded scale visibility audit with DFood's held-out portion images."""

import csv
import json
import math
from pathlib import Path

from verify_scores import original_joint_values

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DF = ROOT.parent / "chinese_external"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    audit = {x["dish_id"]:x["scale_visibility"] for x in rows(DF/"scale_audit.csv")}
    test = {x["dish_id"]:x for x in rows(ROOT/"manifests/test_dfood_clean.csv")}
    ids = sorted(set(audit) & set(test))
    predictions = {"resnet50":{}, "resnet_dfood":{}, "direct9b_zero":{}, "direct9b":{}, "joint":{}}
    for r in rows(DF/"per_portion.csv"):
        if r["model"] in ("resnet50","direct9b_zero","direct9b") and r["dish_id"] in ids and r["pred_mass"]:
            predictions[r["model"]][r["dish_id"]] = (float(r["pred_calories"]), float(r["pred_mass"]))
    for r in rows(ROOT/"resnet_dfood/predictions.csv"):
        if r["dish_id"] in ids:
            predictions["resnet_dfood"][r["dish_id"]] = (float(r["pred_calories"]),float(r["pred_mass"]))
    predictions["joint"] = {k:v[:2] for k,v in original_joint_values().items() if k in ids and v is not None}
    seg = ROOT/"seg_weight/predictions.csv"
    if seg.is_file():
        predictions["seg"] = {r["dish_id"]:(float(r["pred_calories"]),float(r["pred_mass"]))
                              for r in rows(seg) if r["dish_id"] in ids and r["pred_mass"]}
    results = []
    for label in sorted(set(audit.values())):
        picked=[k for k in ids if audit[k] == label]
        for m, p in predictions.items():
            kept = [k for k in picked if k in p]
            ce = [abs(p[k][0] - float(test[k]["calories"])) for k in kept]
            ge = [abs(p[k][1] - float(test[k]["mass"])) for k in kept]
            results.append({"scale_visibility": label, "model": m, "attempted":len(picked), "valid":len(kept),
                            "calorie_mae": math.fsum(ce)/len(ce) if ce else None,
                            "mass_mae": math.fsum(ge)/len(ge) if ge else None,
                            "mass_error_at_most_1e-6g": sum(e <= 1e-6 for e in ge)})
    with (HERE/"scale_results.csv").open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    print(results)


if __name__ == "__main__":
    main()
