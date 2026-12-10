"""Compare matched RGB and RGB-D fine-tuning runs from the published ResNet-50."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
from eval_released import TARGETS, load_reference

SIZE = 224
BATCH = 32
EPOCHS = 5
SEEDS = (17, 42, 73)
RGB_LR = 1e-5
DEPTH_LR = 3e-4


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def cohort_rows(baseline, holdout):
    train = read(baseline / "manifests/author_train_candidate.csv")
    cafe1 = read(baseline / "manifests/author_test_candidate.csv")
    extra_cafe = {r["dish_id"]: r["cafe"] for r in read(holdout / "inventory.csv")}
    cafe2 = [r for r in read(holdout / "manifest.csv") if extra_cafe[r["dish_id"]] == "cafe2"]
    groups = {"train": train, "cafe1": cafe1, "cafe2": cafe2}
    assert [len(g) for g in groups.values()] == [2595, 649, 228]
    ids = [r["dish_id"] for g in groups.values() for r in g]
    assert len(ids) == len(set(ids))
    # One official object has an MD5 matching the empty file. Exclude it in both arms.
    images = baseline / "data/nutrition5k_dataset/imagery/realsense_overhead"
    empty = {dish for dish in ids if (images / dish / "depth_raw.png").stat().st_size == 0}
    if empty != {"dish_1564159636"}:
        raise ValueError(f"Unexpected set of empty depth files: {empty}")
    return {k: [r for r in rows if r["dish_id"] not in empty] for k, rows in groups.items()}


class PairedImages:
    def __init__(self, records, image_root, device):
        self.ids = [row["dish_id"] for row in records]
        self.truth = [[float(r[t]) for t in TARGETS] for r in records]
        self.targets = torch.tensor(self.truth, device=device, dtype=torch.float32)

        def pixels(dish):
            directory = image_root / dish
            with Image.open(directory / "rgb.png") as rgb, Image.open(directory / "depth_raw.png") as depth:
                if rgb.size != depth.size or np.asarray(depth).dtype not in (np.uint16, np.int32):
                    raise ValueError(f"Unexpected RGB-D pair for {dish}")
                color = rgb.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
                distance = depth.resize((SIZE, SIZE), Image.Resampling.NEAREST)
                z = np.asarray(distance)
                if not np.any(z > 0):
                    raise ValueError(f"No positive depth for {dish}")
                return np.asarray(color), np.minimum(z, 32767).astype(np.int16)

        rgb = np.empty((len(records), SIZE, SIZE, 3), np.uint8)
        depth = np.empty((len(records), SIZE, SIZE), np.int16)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i, (color, z) in enumerate(pool.map(pixels, self.ids)):
                rgb[i], depth[i] = color, z
        self.rgb = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device)
        self.depth = torch.from_numpy(depth).unsqueeze(1).to(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def batch(self, indices, use_depth):
        rgb = (self.rgb[indices].float() / 255 - self.mean) / self.std
        if use_depth:
            raw = self.depth[indices].float()
            z = torch.where(raw > 0, ((3600 - raw) / 300).clamp(-3, 3), -3.0)
        else:
            z = torch.zeros_like(rgb[:, :1])
        return torch.cat([rgb, z], dim=1).contiguous(memory_format=torch.channels_last)


class RGBDStem(nn.Module):
    """Two linear convolutions summed before BN equal a four-channel input convolution."""

    def __init__(self, original):
        super().__init__()
        self.rgb = original
        self.depth = nn.Conv2d(1, original.out_channels, original.kernel_size,
                               original.stride, original.padding, bias=False)
        nn.init.zeros_(self.depth.weight)

    def forward(self, x):
        return self.rgb(x[:, :3]) + self.depth(x[:, 3:])


def evaluate(model, groups, use_depth, mean, scale):
    model.eval()
    rows = []
    with torch.inference_mode():
        for cohort, data in groups.items():
            if cohort == "train":
                continue
            for start in range(0, len(data.ids), BATCH):
                ix = slice(start, start + BATCH)
                pred = (model(data.batch(ix, use_depth)) * scale + mean).cpu().numpy()
                if not np.isfinite(pred).all():
                    raise ValueError("Non-finite prediction")
                for dish, actual, forecast in zip(data.ids[ix], data.truth[ix], pred):
                    row = dict(cohort=cohort, dish_id=dish)
                    row.update({"true_" + t: v for t, v in zip(TARGETS, actual)})
                    row.update({"pred_" + t: float(v) for t, v in zip(TARGETS, forecast)})
                    rows.append(row)
    return rows


def save_predictions(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("rgb", "rgbd"), required=True)
    p.add_argument("--baseline-root", type=Path, default=BASE)
    p.add_argument("--holdout", type=Path, default=BASE.parent / "NutriScan_VLM/external_holdout")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = args.output / args.mode
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    records = cohort_rows(args.baseline_root, args.holdout)
    config = dict(mode=args.mode, source="released_resnet50", epochs=EPOCHS, batch_size=BATCH,
                  excluded_empty_depth=["dish_1564159636"], seeds=SEEDS, rgb_lr=RGB_LR, depth_lr=DEPTH_LR, optimizer="AdamW",
                  weight_decay=0.01, loss="MSE standardized by training split",
                  torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(0),
                  split_hashes={k: hashlib.sha256("\n".join(r["dish_id"] for r in v).encode()).hexdigest()
                                for k, v in records.items()})
    meta = output / "config.json"
    encoded = json.dumps(config, indent=2, sort_keys=True) + "\n"
    if meta.exists() and meta.read_text() != encoded:
        raise ValueError(f"Run settings changed in {output}")
    meta.write_text(encoded)
    image_root = args.baseline_root / "data/nutrition5k_dataset/imagery/realsense_overhead"
    groups = {name: PairedImages(rows, image_root, device) for name, rows in records.items()}
    def initial_model():
        return load_reference("cpu", args.baseline_root / "reference")

    fit_seeds(groups, args.mode, output, device, initial_model)


def fit_seeds(groups, mode, output, device, initial_model):
    use_depth = mode == "rgbd"
    train = groups["train"]
    train_scale = train.targets.std(dim=0, unbiased=False)
    for seed in SEEDS:
        dest = output / f"seed_{seed}.csv"
        if dest.exists():
            continue
        torch.manual_seed(seed)
        model, release_mean, release_scale = initial_model()
        model.conv1 = RGBDStem(model.conv1)
        model.to(device=device, memory_format=torch.channels_last)
        mean = torch.as_tensor(release_mean, device=device, dtype=torch.float32)
        scale = torch.as_tensor(release_scale, device=device, dtype=torch.float32)
        depth_kernel = model.conv1.depth.weight
        rgb_params = [param for param in model.parameters() if param is not depth_kernel]
        optimizer = torch.optim.AdamW([{"params": rgb_params, "lr": RGB_LR},
                                       {"params": [depth_kernel], "lr": DEPTH_LR}], weight_decay=0.01)
        order_rng = torch.Generator().manual_seed(seed)
        history = []
        for epoch in range(1, EPOCHS + 1):
            model.train()
            loss_sum = torch.zeros((), device=device)
            order = torch.randperm(len(train.ids), generator=order_rng).to(device)
            for ix in order.split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                physical = model(train.batch(ix, use_depth)) * scale + mean
                loss = ((physical - train.targets[ix]) / train_scale).square().mean()
                loss.backward()
                optimizer.step()
                loss_sum += loss.detach() * len(ix)
            mse = loss_sum.item() / len(train.ids)
            if not np.isfinite(mse):
                raise ValueError("Non-finite training loss")
            history.append(mse)
            print(f"{mode} seed={seed} epoch={epoch}/{EPOCHS} train_MSE={mse:.5f}", flush=True)
        if use_depth:
            save_predictions(output / f"seed_{seed}_blank.csv", evaluate(model, groups, False, mean, scale))
        torch.save(model.state_dict(), output / f"seed_{seed}.pt")
        (output / f"seed_{seed}_loss.json").write_text(json.dumps(history) + "\n")
        save_predictions(dest, evaluate(model, groups, use_depth, mean, scale))


if __name__ == "__main__":
    main()
