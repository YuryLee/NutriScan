"""Match the upstream notebook's printed training targets against official dishes."""
import csv
import json
from pathlib import Path
import re

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data/nutrition5k_dataset"


def main():
    notebook = HERE / "upstream/backend/model/training/nutrition5k_resnet50_regression.ipynb"
    cells = json.loads(notebook.read_text())["cells"]
    cell = next(c for c in cells if "".join(c["source"]).strip() == "print(train_target)")
    output = "".join(cell["outputs"][0]["text"])
    pattern = r"\[\s*((?:[-0-9.]+\s*,\s*){4}[-0-9.]+)\s*\]"
    printed = np.array([[float(x) for x in row.split(",")] for row in re.findall(pattern, output)])
    if printed.shape != (32, 5):
        raise ValueError(f"Unexpected shape of the saved training batch: {printed.shape}")

    labels = {}
    for path in sorted((DATA / "metadata").glob("dish_metadata_cafe*.csv")):
        with path.open(newline="") as stream:
            for row in csv.reader(stream):
                # Official columns: dish_id, calories, mass, fat, carb, protein, ingredients...
                if row[0] in labels:
                    raise ValueError(f"Duplicate metadata for {row[0]}")
                labels[row[0]] = [float(row[k]) for k in (5, 4, 3, 2, 1)]
    scaler = json.loads((HERE / "scaler.json").read_text())
    dishes = list(labels)
    normalized = (np.array(list(labels.values())) - scaler["mean"]) / scaler["scale"]
    test_ids = set((DATA / "dish_ids/splits/depth_test_ids.txt").read_text().splitlines())

    # Four digits following the decimal in the notebook, plus a float32 arithmetic margin.
    tolerance = 0.000051
    matches = []
    unique_test = []
    for index, row in enumerate(printed, 1):
        error = np.max(np.abs(normalized - row), axis=1)
        candidates = [dishes[j] for j in np.flatnonzero(error <= tolerance)]
        if len(candidates) == 1 and candidates[0] in test_ids:
            unique_test.append({"training_batch_row_1_based": index, "dish_id": candidates[0]})
        matches.append({"training_batch_row_1_based": index, "candidate_dish_ids": candidates})

    report = {
        "official_metadata_dishes": len(dishes), "saved_training_batch_rows": len(printed),
        "standardized_tolerance_per_target": tolerance,
        "globally_unique_matches": sum(len(m["candidate_dish_ids"]) == 1 for m in matches),
        "unique_matches_in_official_depth_test": unique_test,
        "all_matches": matches,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
