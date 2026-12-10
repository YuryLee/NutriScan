"""Reconstruct a candidate original split from the matching Kaggle v6 mirror.

The source's CSV order is retained while filtering by available Kaggle overhead
RGB IDs. Matching scaler moments establish content, not the original row order.
Compare the saved training examples and five author-reported R² values separately.
"""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np
import torch
from torch.utils.data import random_split

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "reference"
FIELDS = ["dish_id", "calories", "mass", "fat", "carb", "protein"]
CSV = REF / "kaggle_v6_dish_nutrition_values.csv"
IMAGES = REF / "kaggle_v6_overhead_rgb_ids.txt"
SCALER = json.loads((REF / "scaler.json").read_text())


def main():
    with CSV.open(newline="") as handle:
        raw = list(csv.DictReader(handle))
    image_ids = set(IMAGES.read_text().splitlines())
    assert len(raw) == 4768 and len(image_ids) == 3472
    rows = [row for row in raw if row["dish_id"] in image_ids]
    assert len(rows) == len({row["dish_id"] for row in rows}) == 3244
    y = np.array([[float(row[k]) for k in SCALER["features"]] for row in rows])
    np.testing.assert_allclose(y.mean(axis=0), SCALER["mean"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(y.var(axis=0), SCALER["variance"], atol=1e-9, rtol=0)
    train, test = random_split(rows, [2595, 649], generator=torch.Generator().manual_seed(42))
    training_ids = {record["dish_id"] for record in train}
    saved_batch = json.loads((REF / "training_batch_overlap.json").read_text())["all_matches"]
    unique = [record["candidate_dish_ids"][0] for record in saved_batch
              if len(record["candidate_dish_ids"]) == 1]
    official_test = set((ROOT / "data/nutrition5k_dataset/dish_ids/splits/depth_test_ids.txt").read_text().split())
    evidence = {
        "candidate_order": "Kaggle v6 dish_nutrition_values.csv original row order filtered by membership in the Kaggle v6 overhead RGB files",
        "kaggle_version_url": "https://www.kaggle.com/datasets/gillesokhin/nutrition5k-dataset/versions/6",
        "author_notebook_url": "https://github.com/Abdelrahman773/AI-food-image-analyzer-/blob/da81803d735b32a5f24c89aaa14823432a71c700/backend/model/training/nutrition5k_resnet50_regression.ipynb",
        "raw_csv_sha256": hashlib.sha256(CSV.read_bytes()).hexdigest(),
        "rgb_id_list_sha256": hashlib.sha256(IMAGES.read_bytes()).hexdigest(),
        "kaggle_csv_rows": len(raw), "kaggle_rgb_image_ids": len(image_ids),
        "intersection": len(rows), "train": len(train), "test": len(test),
        "max_abs_difference_scaler_mean": float(max(abs(y.mean(0)-SCALER["mean"]))),
        "max_abs_difference_scaler_variance": float(max(abs(y.var(0)-SCALER["variance"]))),
        "training_batch_unique_ids_found_in_candidate_training": len(training_ids.intersection(unique)),
        "training_batch_unique_ids": len(unique),
        "contradicted_training_ids": sorted(set(unique)-training_ids),
        "all_training_batch_rows_have_candidate_training_match": all(training_ids.intersection(record["candidate_dish_ids"]) for record in saved_batch),
        "candidate_author_train_intersection_official_depth_test": len(training_ids & official_test),
        "candidate_test_images_already_local": sum((ROOT / "data/nutrition5k_dataset/imagery/realsense_overhead" / row["dish_id"] / "rgb.png").is_file() for row in test),
        "author_notebook_r2": {"protein": .894243, "carb": .8336117, "fat": .8000821, "mass": .92074, "calories": .8801957},
        "torch_version_for_split": torch.__version__
    }
    (ROOT / "manifests").mkdir(exist_ok=True)
    for name, records in (("train", train), ("test", test)):
        dest = ROOT / "manifests" / f"author_{name}_candidate.csv"
        with dest.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(records)
    (REF / "author_split_evidence.json").write_text(json.dumps(evidence, indent=2)+"\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
