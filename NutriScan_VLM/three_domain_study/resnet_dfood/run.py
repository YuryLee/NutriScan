"""Fine-tune released ResNet-50 on the DFood training participants and evaluate frozen weights."""

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.transforms import functional as TF

OUT = Path(__file__).resolve().parent
WORKSPACE = OUT.parents[2]
sys.path.insert(0, str(WORKSPACE / "NutriScan_baseline/scripts"))
from eval_released import MODEL_PATH, REFERENCE, TARGETS, load_reference
from train_baseline import make_model, normalize, targets_for

FIELDS = ("calories", "mass", "protein", "carb", "fat")
EPOCHS = 15
BATCH = 32
LR = 1e-4
SEED = 42


def load_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["dish_id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty manifest or duplicate dish ID in {path}")
    return rows


def audit_dfood(train, test):
    source = WORKSPACE / "NutriScan_VLM/chinese_external"
    group_rows = load_rows(source / "groups_verified.csv")
    groups = {r["dish_id"]: r for r in group_rows}
    with (source / "image_fingerprints.csv").open() as f:
        pixels = {int(r["source_image_number"]): r["pixel_sha256"] for r in csv.DictReader(f)}
    train_ids = [r["dish_id"] for r in train]
    eval_ids = [r["dish_id"] for r in test if r["domain"] == "dfood"]
    if not train_ids or not eval_ids:
        raise ValueError("DFood train and test required")
    train_numbers = [int(groups[k]["source_image_number"]) for k in train_ids]
    test_numbers = [int(groups[k]["source_image_number"]) for k in eval_ids]
    if max(train_numbers) > 2624 or min(test_numbers) < 2625:
        raise ValueError("DFood train/test image outside its official partition")
    overlap = {}
    for key in ("participant_group", "occasion_group", "portion_group"):
        left = {groups[k][key] for k in train_ids}
        right = {groups[k][key] for k in eval_ids}
        overlap[key] = len(left & right)
    overlap["pixel_sha256"] = len({pixels[i] for i in train_numbers} & {pixels[i] for i in test_numbers})
    if any(overlap.values()):
        raise ValueError(f"DFood train and test share records: {overlap}")
    return {"train": len(train_ids), "test": len(eval_ids), "overlap": overlap}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def images_on_device(rows, device):
    def decode(row):
        with Image.open(row["image_path"]) as im:
            resized = TF.resize(im.convert("RGB"), [224, 224])
            return np.asarray(resized, dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=8) as pool:
        images = np.stack(list(pool.map(decode, rows)))
    return torch.from_numpy(images).permute(0, 3, 1, 2).to(device)


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


@torch.no_grad()
def convert_target_scaler(model, original_mean, original_scale, new_mean, new_scale):
    # A change of output basis: both heads represent the same predictions in kcal/g.
    fc = model.fc
    ratio = fc.bias.new_tensor(original_scale / new_scale)
    shift = fc.bias.new_tensor((original_mean - new_mean) / new_scale)
    fc.weight.mul_(ratio[:, None])
    fc.bias.mul_(ratio).add_(shift)


def train(train_path, rows, device):
    values = targets_for(rows)
    mean, scale = values.mean(axis=0), values.std(axis=0)
    if not np.isfinite(values).all() or not (scale > 0).all():
        raise ValueError("Invalid training target or constant column")
    standardized = torch.from_numpy(((values - mean) / scale).astype(np.float32)).to(device)
    images = images_on_device(rows, device)
    model, old_mean, old_scale = load_reference(device)
    model.to(memory_format=torch.channels_last)
    with torch.no_grad():
        sample = normalize(images[:8])
        prior = model(sample).cpu().numpy() * old_scale + old_mean
        convert_target_scaler(model, old_mean, old_scale, mean, scale)
        current = model(sample).cpu().numpy() * scale + mean
        init_delta = np.abs(prior - current).max(axis=0)
        if init_delta.max() > 0.005:
            raise ValueError(f"Target scaler changed the initial estimates: {init_delta}")
    cfg = {
        "reference_weights_sha256": sha(REFERENCE / "upstream" / MODEL_PATH),
        "target_order": TARGETS, "training_manifest": str(train_path),
        "training_manifest_sha256": sha(train_path), "training_rows": len(rows),
        "mean": mean.tolist(), "std": scale.tolist(), "scaler_fitted_on": "train_dfood only",
        "max_initial_delta_on_first_8_training_rows": init_delta.tolist(),
        "optimization": "all parameters; Adam; standardized MSE; no augmentation",
        "epochs": EPOCHS, "lr": LR, "batch_size": BATCH, "seed": SEED,
        "selection": "fixed final epoch, no checkpoint selection on test sets",
        "preprocessing": "RGB PIL bilinear resize 224x224, ImageNet normalization, as released",
        "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
        "python_version": platform.python_version(), "train_tf32": device.type == "cuda",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    write_json(OUT / "config.json", cfg)
    torch.backends.cudnn.allow_tf32 = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = device.type == "cuda"
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = torch.nn.MSELoss()
    history = []
    for epoch in range(1, EPOCHS + 1):
        started = time.monotonic()
        model.train()
        loss_sum = torch.zeros((), device=device)
        for indices in torch.randperm(len(rows)).split(BATCH):
            batch = normalize(images[indices])
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), standardized[indices])
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(indices)
        epoch_loss = (loss_sum / len(rows)).item()
        if not np.isfinite(epoch_loss):
            raise ValueError(f"Nonfinite loss at epoch {epoch}")
        history.append(dict(epoch=epoch, rows=len(rows), standardized_mse=epoch_loss,
                            seconds=round(time.monotonic() - started, 2)))
        print(history[-1], flush=True)
        write_json(OUT / "history.json", history)
    temp = OUT / "resnet50_dfood.pt.tmp"
    torch.save(dict(state_dict=model.state_dict(), config=cfg), temp)
    temp.replace(OUT / "resnet50_dfood.pt")


@torch.inference_mode()
def evaluate(test_path, rows, device, cleaned, extra):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint = OUT / "resnet50_dfood.pt"
    bundle = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = make_model()
    model.load_state_dict(bundle["state_dict"])
    model.to(device, memory_format=torch.channels_last).eval()
    images = images_on_device(rows, device)
    scaled = torch.cat([model(normalize(x)).cpu() for x in images.split(BATCH)]).numpy()
    values = scaled * np.array(bundle["config"]["std"]) + np.array(bundle["config"]["mean"])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite regressor output")
    truth = targets_for(rows)
    keys = ["dish_id", "domain"] + [f"{prefix}_{k}" for k in FIELDS for prefix in ("true", "pred")]
    temp = OUT / "predictions.csv.tmp"
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row, yhat in zip(rows, values):
            rec = {"dish_id": row["dish_id"], "domain": row["domain"]}
            for i, tgt in enumerate(TARGETS):
                rec[f"true_{tgt}"] = row[tgt]
                rec[f"pred_{tgt}"] = float(yhat[i])
            w.writerow(rec)
    temp.replace(OUT / "predictions.csv")
    metrics = {}
    for domain in sorted({r["domain"] for r in rows}):
        mask = np.array([r["domain"] == domain for r in rows])
        abs_err = np.abs(values[mask] - truth[mask]).mean(axis=0)
        scores = dict(zip(TARGETS, abs_err))
        metrics[domain] = dict(n=int(mask.sum()), invalid=0, mae={k: scores[k] for k in FIELDS},
                               any_negative=int((values[mask] < 0).any(axis=1).sum()))
    kept = {r["dish_id"] for r in cleaned if r["domain"] == "dfood"}
    mask = np.array([r["dish_id"] in kept for r in rows])
    if int(mask.sum()) != len(kept):
        raise ValueError("Cleaned DFood images missing from raw evaluation")
    scores = dict(zip(TARGETS, np.abs(values[mask] - truth[mask]).mean(axis=0)))
    metrics["dfood_clean"] = dict(n=int(mask.sum()), invalid=0, mae={k: scores[k] for k in FIELDS},
                                  any_negative=int((values[mask] < 0).any(axis=1).sum()))
    info = dict(checkpoint_sha256=sha(checkpoint), test_manifest_sha256=sha(test_path),
                note="All finite raw regressor values retained, including negative predictions.",
                domains=metrics)
    write_json(OUT / "metrics.json", info)
    print(json.dumps(info, indent=2), flush=True)
    full_ids = {r["dish_id"] for r in rows if r["domain"] == "dfood"}
    if {r["dish_id"] for r in extra} != full_ids - kept:
        raise ValueError("Extra DFood rows must complement the clean representatives")
    model, mean, scale = load_reference(device)
    model.to(memory_format=torch.channels_last)
    indices = {r["dish_id"]: i for i, r in enumerate(rows)}
    extra_images = images[[indices[r["dish_id"]] for r in extra]]
    pred = torch.cat([model(normalize(x)).cpu() for x in extra_images.split(BATCH)]).numpy()
    pred *= scale
    pred += mean
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite released-model prediction")
    temp = OUT / "released_extra_predictions.csv.tmp"
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row, yhat in zip(extra, pred):
            rec = {"dish_id": row["dish_id"], "domain": row["domain"]}
            for i, tgt in enumerate(TARGETS):
                rec[f"true_{tgt}"] = row[tgt]
                rec[f"pred_{tgt}"] = float(yhat[i])
            w.writerow(rec)
    temp.replace(OUT / "released_extra_predictions.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifests", type=Path, default=OUT.parent / "manifests")
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()
    train_path = args.manifests / "train_dfood.csv"
    test_path = args.manifests / "test_extended.csv"
    cleaned = load_rows(args.manifests / "test_all.csv")
    extra = load_rows(args.manifests / "test_dfood_extra.csv")
    rows = load_rows(train_path)
    test = load_rows(test_path)
    if {r["domain"] for r in rows} != {"dfood"}:
        raise ValueError("Fine-tuning must contain only DFood training rows")
    if {r["dish_id"] for r in rows} & {r["dish_id"] for r in test}:
        raise ValueError("Train/test ID overlap")
    audit = audit_dfood(rows, cleaned)
    fingerprints = WORKSPACE / "NutriScan_VLM/chinese_external/image_fingerprints.csv"
    with fingerprints.open() as f:
        pixels = {int(r["source_image_number"]): r["pixel_sha256"] for r in csv.DictReader(f)}
    train_hashes = {pixels[int(r["dish_id"].split("_")[-1])] for r in rows}
    test_hashes = {pixels[int(r["dish_id"].split("_")[-1])] for r in test if r["domain"] == "dfood"}
    audit["raw_eval_overlap_pixels"] = len(train_hashes & test_hashes)
    if audit["raw_eval_overlap_pixels"] > 0:
        raise ValueError("Raw evaluation pictures occur in DFood training")
    write_json(OUT / "overlap_check.json", audit)
    device = torch.device(args.device)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if not args.eval_only:
        train(train_path, rows, device)
    evaluate(test_path, test, device, cleaned, extra)


if __name__ == "__main__":
    main()
