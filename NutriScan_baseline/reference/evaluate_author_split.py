"""Score the published weights on the reconstructed 649-dish test split."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import UNITS, evaluate, read_rows


def official_test_overlap(author_test_ids):
    _, truth, pred, _ = evaluate(ROOT / "results/released_predictions.csv",
                                  ROOT / "manifests/test.csv",
                                  ROOT / "data/nutrition5k_dataset/dish_ids/splits/depth_test_ids.txt")
    author_train_ids = set(read_rows(ROOT / "manifests/author_train_candidate.csv", UNITS))
    groups = {"in_author_train": author_train_ids, "in_author_test": author_test_ids,
              "outside_author_dataset": truth.keys() - author_train_ids - author_test_ids,
              "outside_author_train": truth.keys() - author_train_ids}
    results = {}
    for name, group in groups.items():
        dishes = sorted(truth.keys() & group)
        errors = {k: float(np.mean([abs(pred[i]["pred_" + k] - truth[i][k]) for i in dishes]))
                  for k in UNITS} if dishes else {}
        results[name] = {"dishes": len(dishes), "mae": errors}
    return results


def main():
    stats, truth, pred, _ = evaluate(REF / "author_split_predictions.csv",
                                     ROOT / "manifests/author_test_candidate.csv")
    source = json.loads((REF / "author_split_evidence.json").read_text())
    scaler = json.loads((REF / "scaler.json").read_text())
    keys = scaler["features"]
    # Preserve manifest order so the smaller final batch occupies the same position.
    y = np.array([[truth[i][k] for k in keys] for i in truth])
    yhat = np.array([[pred[i]["pred_" + k] for k in keys] for i in truth])
    error = yhat - y
    r2 = 1 - np.square(error).sum(axis=0) / np.square(y - y.mean(axis=0)).sum(axis=0)
    for k, score in zip(keys, r2):
        entry = stats["targets"][k]
        recorded = source["author_notebook_r2"][k]
        entry.update(r2=float(score), author_notebook_r2=recorded,
                     r2_difference=float(score - recorded))

    standardized_squared_error = np.square(error / scaler["scale"])
    batches = [standardized_squared_error[i:i + 32].mean() for i in range(0, len(y), 32)]
    stats.update(standardized_mse_equal_weight_per_dish=float(standardized_squared_error.mean()),
                 standardized_mse_equal_weight_per_batch=float(np.mean(batches)),
                 author_notebook_last_epoch_test_mse=0.1113)
    if (ROOT / "results/released_predictions.csv").exists():
        stats["official_test_overlap_by_group"] = official_test_overlap(set(truth))
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
