"""Re-train the course ResNet-50 nutrition regressor, then evaluate its saved state."""

import argparse
import csv
import hashlib
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["protein", "carb", "fat", "mass", "calories"]  # upstream model order
DATA = ROOT / "data/nutrition5k_dataset/imagery/realsense_overhead"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
WEIGHTS = ROOT / "weights/resnet50-11ad3fa6.pth"
CHECKPOINT = ROOT / "weights/resnet50_official_split.pt"


def read_manifest(split):
    with (ROOT / f"manifests/{split}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def read_rgb(row):
    with Image.open(DATA / row["dish_id"] / "rgb.png") as image:
        return np.asarray(
            transforms.functional.resize(image.convert("RGB"), [224, 224]),
            dtype=np.uint8,
        )


def load_images(rows, device):
    # Resize once with PIL bilinear and keep raw uint8 images in memory for all epochs.
    with ThreadPoolExecutor(8) as pool:
        images = np.stack(list(pool.map(read_rgb, rows)))
    return torch.from_numpy(images).permute(0, 3, 1, 2).to(device)


def normalize(images):
    return transforms.functional.normalize(images.float().div_(255.0), MEAN, STD)


def make_model(pretrained=False):
    model = models.resnet50(weights=None)
    if pretrained:
        if not hashlib.sha256(WEIGHTS.read_bytes()).hexdigest().startswith("11ad3fa6"):
            raise RuntimeError("ImageNet V2 weight digest mismatch")
        model.load_state_dict(
            torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        )
    model.fc = torch.nn.Linear(model.fc.in_features, len(TARGETS))
    return model


def targets_for(rows):
    return np.asarray(
        [[float(row[k]) for k in TARGETS] for row in rows], dtype=np.float64
    )


def train(args, device):
    rows = read_manifest("train")
    values = targets_for(rows)
    center, scale = values.mean(axis=0), values.std(axis=0)
    if (scale <= 0).any():
        raise ValueError("Constant target in training split")
    y = torch.from_numpy(((values - center) / scale).astype("float32")).to(device)
    x = load_images(rows, device)
    model = make_model(pretrained=True).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = torch.nn.MSELoss()
    history = []
    for epoch in range(1, 16):
        start = time.monotonic()
        model.train()
        sum_loss = torch.zeros((), device=device)
        for idx in torch.randperm(len(x)).split(32):
            batch = normalize(x[idx])
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch), y[idx])
            loss.backward()
            optimizer.step()
            sum_loss += loss.detach() * len(idx)
        avg_loss = sum_loss.item() / len(x)
        if not np.isfinite(avg_loss):
            raise RuntimeError("Non-finite training loss")
        history.append(
            {
                "epoch": epoch,
                "mse_standardized": avg_loss,
                "seconds": time.monotonic() - start,
            }
        )
        print(history[-1], flush=True)
        (ROOT / "results/history.json").write_text(json.dumps(history, indent=2))
    info = dict(
        model="ResNet50",
        initial_weights="IMAGENET1K_V2",
        target_names=TARGETS,
        mean=center.tolist(),
        std=scale.tolist(),
        image_size=[224, 224],
        image_norm_mean=MEAN,
        image_norm_std=STD,
        epochs=15,
        batch_size=32,
        optimizer="Adam",
        lr=1e-4,
        seed=args.seed,
        train_count=len(rows),
        train_manifest_sha256=hashlib.sha256(
            (ROOT / "manifests/train.csv").read_bytes()
        ).hexdigest(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    )
    tmp = CHECKPOINT.with_suffix(".tmp")
    torch.save({"state_dict": model.state_dict(), "config": info}, tmp)
    tmp.replace(CHECKPOINT)
    (ROOT / "results/train_config.json").write_text(json.dumps(info, indent=2))


@torch.inference_mode()
def predict(device):
    # Compute the final metrics in IEEE float32 to support CPU/GPU replay.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    bundle = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    info = bundle["config"]
    assert info["target_names"] == TARGETS
    model = make_model()
    model.load_state_dict(bundle["state_dict"])
    model = model.to(device, memory_format=torch.channels_last).eval()
    rows = read_manifest("test")
    x = load_images(rows, device)
    outputs = torch.cat(
        [model(normalize(batch)).cpu() for batch in x.split(32)]
    ).numpy()
    pred = outputs * np.asarray(info["std"]) + np.asarray(info["mean"])
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite predictions")
    path = ROOT / "results/official_predictions.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["dish_id", *[prefix + k for k in TARGETS for prefix in ("true_", "pred_")]]
        )
        for row, estimate in zip(rows, pred):
            w.writerow(
                [
                    row["dish_id"],
                    *[v for k, e in zip(TARGETS, estimate) for v in (row[k], float(e))],
                ]
            )
    print(f"Evaluated {len(rows)} dishes with reloaded checkpoint.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if not args.eval_only:
        train(args, device)
    predict(device)


if __name__ == "__main__":
    main()
