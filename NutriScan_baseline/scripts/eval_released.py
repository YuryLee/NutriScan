"""Run the published NutriScan inference recipe. See reference/AUDIT.md."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference"
MODEL_PATH = "backend/model/resnet50_nutrition_.pth"
SCALER_PATH = "backend/model/target_scaler.pkl"
TARGETS = ("protein", "carb", "fat", "mass", "calories")
REPORT_TARGETS = ("calories", "mass", "fat", "carb", "protein")


def load_reference(device, reference=REFERENCE):
    files = json.loads((reference / "upstream_manifest.json").read_text())["files"]
    expected = {item["path"]: item["sha256"] for item in files}
    weights_path = reference / "upstream" / MODEL_PATH
    with weights_path.open("rb") as handle:
        actual = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            actual.update(block)
        if actual.hexdigest() != expected[MODEL_PATH]:
            raise ValueError("Released model checksum mismatch")
        handle.seek(0)
        state = torch.load(handle, map_location="cpu", weights_only=True)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(TARGETS))
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    scaler = json.loads((reference / "scaler.json").read_text())
    raw = (reference / "upstream" / SCALER_PATH).read_bytes()
    if (tuple(scaler["features"]) != TARGETS or scaler["source_sha256"] != expected[SCALER_PATH]
            or hashlib.sha256(raw).hexdigest() != expected[SCALER_PATH]):
        raise ValueError("Scaler does not correspond to the published model")
    mean = np.array(scaler["mean"], dtype=np.float64)
    scale = np.array(scaler["scale"], dtype=np.float64)
    # The exact released joblib file stores two uncompressed float64 blocks here.
    # Cross-check the human-readable conversion without executing pickle bytecode.
    if (not np.array_equal(mean, np.frombuffer(raw, dtype="<f8", count=5, offset=448))
            or not np.array_equal(scale, np.frombuffer(raw, dtype="<f8", count=5, offset=640))):
        raise ValueError("Invalid scaler parameters")
    return model, mean, scale


class DishImages(Dataset):
    def __init__(self, data_root, manifest, image_root=None):
        self.image_root = image_root or data_root / "imagery" / "realsense_overhead"
        with manifest.open(newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if not self.rows or len({r["dish_id"] for r in self.rows}) != len(self.rows):
            raise ValueError("Empty manifest or duplicate dish IDs")
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        dish_id = self.rows[i]["dish_id"]
        path = self.image_root / dish_id / "rgb.png"
        with Image.open(path) as image:
            return i, self.preprocess(image.convert("RGB"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/nutrition5k_dataset")
    parser.add_argument("--image-root", type=Path, help="Directory containing one RGB image per dish ID")
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/test.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results/released_predictions.csv")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    model, mean, scale = load_reference(device)
    data = DishImages(args.data_root, args.manifest, args.image_root)
    loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.workers, shuffle=False)
    print(f"Inference: {len(data)} dishes, device={device}, batch={args.batch_size}", flush=True)
    cols = ["dish_id"] + [k + target for target in REPORT_TARGETS for k in ("true_", "pred_")]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(mode="w", newline="", dir=args.out.parent, delete=False)
    try:
        with tmp, torch.inference_mode():
            writer = csv.DictWriter(tmp, fieldnames=cols)
            writer.writeheader()
            for indices, images in loader:
                predictions = model(images.to(device)).cpu().numpy()
                # Match StandardScaler.inverse_transform's in-place float32 operations.
                predictions *= scale
                predictions += mean
                if not np.isfinite(predictions).all():
                    raise ValueError("Non-finite outputs")
                for i, pred in zip(indices.tolist(), predictions):
                    row = data.rows[i]
                    values = {"dish_id": row["dish_id"]}
                    for target, value in zip(TARGETS, pred):
                        values["true_" + target] = row[target]
                        values["pred_" + target] = float(value)
                    writer.writerow(values)
        os.replace(tmp.name, args.out)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    print("Saved", args.out, flush=True)


if __name__ == "__main__":
    main()
