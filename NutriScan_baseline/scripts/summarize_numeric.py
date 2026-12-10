"""Inspect unaltered numeric predictions, including out-of-range regressions."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    frame = pd.read_csv(ROOT / "results/official_predictions.csv")
    targets = ["calories", "mass", "protein", "carb", "fat"]
    negative = frame[["pred_" + k for k in targets]].lt(0)
    counts = {
        "evaluated_dishes": len(frame),
        "nonfinite_dishes": int(
            (~np.isfinite(frame.filter(regex=r"^pred_"))).any(axis=1).sum()
        ),
        "dishes_with_any_negative": int(negative.any(axis=1).sum()),
        "targets": {},
    }
    for j, k in enumerate(targets):
        truth = frame["true_" + k]
        pred = frame["pred_" + k]
        counts["targets"][k] = {
            "negative_count": int(negative.iloc[:, j].sum()),
            "r2": 1
            - float(((pred - truth) ** 2).sum() / ((truth - truth.mean()) ** 2).sum()),
        }
    (ROOT / "results/official/numeric_checks.json").write_text(
        json.dumps(counts, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
