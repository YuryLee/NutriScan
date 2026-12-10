"""Recalculate comparison metrics from the assembled per-image table without compare.py."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
COLS = ("calories", "mass", "protein", "carb", "fat")
JSON_COLS = ("calories_kcal", "mass_g", "protein_g", "carb_g", "fat_g")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def original_joint_values():
    records = {}
    with (ROOT / "joint_direct/predictions.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            raw = r["response"].strip()
            if raw.startswith("```") and raw.endswith("```"):
                raw = "\n".join(raw.splitlines()[1:-1])
            try:
                result = json.loads(raw)
                if not isinstance(result, dict) or set(result) != set(JSON_COLS):
                    raise ValueError("fields")
                vals = [result[k] for k in JSON_COLS]
                if not all(type(x) in (float, int) and math.isfinite(x) for x in vals):
                    raise ValueError("nonfinite")
            except (ValueError, OverflowError):
                vals = None
            assert r["dish_id"] not in records
            records[r["dish_id"]] = vals
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=ROOT / "comparison")
    output = parser.parse_args().comparison
    cohort_ids = {}
    all_truth = {}
    for k, fname in [("cafe1","test_cafe1"),("cafe2","test_cafe2"),("dfood","test_dfood_raw"),("dfood_clean","test_dfood_clean")]:
        rs = read(ROOT / f"manifests/{fname}.csv")
        cohort_ids[k] = [r["dish_id"] for r in rs]
        all_truth.update({r["dish_id"]:np.array([float(r[c]) for c in COLS]) for r in rs})
    forecasts = defaultdict(dict)
    raw = original_joint_values()
    seg = {x["dish_id"]:x for x in read(ROOT / "seg_weight/predictions.csv")}
    expected = set(all_truth)
    assert set(raw) == expected == set(seg) and len(expected) == 1533
    for r in read(output / "predictions.csv"):
        m,k = r["model"],r["dish_id"]
        assert k not in forecasts[m] and k in expected
        assert np.array_equal(all_truth[k],np.array([float(r["true_"+c]) for c in COLS]))
        values = [r["pred_"+c] for c in COLS]
        assert all(values) or not any(values)
        pred = np.array(list(map(float,values))) if all(values) else None
        if pred is not None:
            assert np.isfinite(pred).all()
        if m == "joint":
            if pred is None: assert raw[k] is None
            else: assert np.array_equal(pred,raw[k])
        if m == "seg":
            sx = [seg[k]["pred_"+c] for c in COLS]
            if pred is None: assert not any(sx)
            else: assert np.array_equal(pred,list(map(float,sx)))
        forecasts[m][k] = pred
    assert len(forecasts)==6 and all(set(v)==expected for v in forecasts.values())
    largest=0.0
    scores=read(output/"metrics.csv")
    for s in scores:
        ids=cohort_ids[s["cohort"]]; model=s["model"]; scope=s["scope"]
        required = set(forecasts) if scope=="all_six" else set(forecasts)-{"seg"} if scope=="direct_five" else {model}
        shared=[k for k in ids if all(forecasts[m][k] is not None for m in required)]
        own=sum(forecasts[model][k] is not None for k in ids)
        assert len(ids)==int(s["attempted"]) and own==int(s["valid"]) and len(ids)-own==int(s["invalid"])
        assert len(shared)==int(s["scored"])
        mae=np.mean(np.abs(np.stack([forecasts[model][k]-all_truth[k] for k in shared])),axis=0)
        diff=float(np.max(np.abs(mae-np.array([float(s[c+"_mae"]) for c in COLS]))))
        assert diff<1e-8
        largest=max(largest,diff)
    audit={"distinct_images":len(expected),"models":len(forecasts),"metric_rows":len(scores),
           "field_values_verified":len(scores)*5,"max_absolute_mae_difference":largest,
           "new_joint_original_responses_checked":len(raw),"segmentation_csv_rows_checked":len(seg)}
    (OUT/"score_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(audit,flush=True)


if __name__ == "__main__":
    main()
