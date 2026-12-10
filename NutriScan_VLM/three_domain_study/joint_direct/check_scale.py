"""Match pre-existing, prediction-blind kitchen-scale assessments to the author holdout."""

import csv
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
with (root / "predictions.csv").open(newline="") as file:
    raw = [row for row in csv.DictReader(file) if row["domain"] == "dfood"]
with (root.parents[1] / "chinese_external/scale_audit.csv").open(newline="") as file:
    annotated = {
        row["dish_id"]: row["scale_visibility"] for row in csv.DictReader(file)
    }
groups = defaultdict(list)
for row in raw:
    groups["full_author_holdout"].append(row)
    if row["dish_id"] in annotated:
        groups[annotated[row["dish_id"]]].append(row)
with (root / "scale_sensitivity.csv").open("w", newline="") as file:
    w = csv.writer(file)
    w.writerow(["scope", "n", "exact_mass_count", "mass_g_mae", "calories_kcal_mae"])
    for group in [
        "full_author_holdout",
        "readable_scale_digits",
        "scale_or_display_uncertain",
        "no_visible_scale_display",
    ]:
        rr = groups[group]
        exact = sum(float(r["pred_mass"]) == float(r["true_mass"]) for r in rr)
        maes = [
            sum(abs(float(r["pred_" + key]) - float(r["true_" + key])) for r in rr)
            / len(rr)
            if rr
            else ""
            for key in ["mass", "calories"]
        ]
        w.writerow([group, len(rr), exact, *maes])
