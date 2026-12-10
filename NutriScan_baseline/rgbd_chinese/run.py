"""Fine-tune a matched Chinese ResNet pair with or without RGB-derived relative depth."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "rgbd"))
from train import BATCH, DEPTH_LR, EPOCHS, RGB_LR, SEEDS, SIZE, TARGETS, fit_seeds, read
from train_baseline import make_model, normalize


class ChineseImages:
    def __init__(self, rows, depth_root, device):
        self.ids = [r["dish_id"] for r in rows]
        self.truth = [[float(r[k]) for k in TARGETS] for r in rows]
        self.targets = torch.tensor(self.truth, device=device, dtype=torch.float32)

        def decode(r):
            with Image.open(r["image_path"]) as original, Image.open(depth_root / (r["dish_id"] + ".png")) as depth:
                rgb = ImageOps.exif_transpose(original).convert("RGB")
                if depth.mode != "L" or rgb.size != depth.size:
                    raise ValueError(f"Unexpected view dimensions for {r['dish_id']}")
                return (np.asarray(rgb.resize((SIZE, SIZE), Image.Resampling.BILINEAR)),
                        np.asarray(depth.resize((SIZE, SIZE), Image.Resampling.BILINEAR)))

        with ThreadPoolExecutor(max_workers=6) as pool:
            pairs = list(pool.map(decode, rows))
        rgb, depth = zip(*pairs)
        self.rgb = torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2).to(device)
        self.depth = torch.from_numpy(np.stack(depth)).unsqueeze(1).to(device)

    def batch(self, ix, use_depth):
        rgb = normalize(self.rgb[ix])
        z = (self.depth[ix].float() - 128) / 127 if use_depth else torch.zeros_like(rgb[:, :1])
        return torch.cat([rgb, z], dim=1).contiguous(memory_format=torch.channels_last)


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["rgb", "rgbd"], required=True)
    p.add_argument("--manifests", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--depth", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    train = read(args.manifests / "train_dfood.csv")
    test = read(args.manifests / "test_dfood_raw.csv")
    assert len(train) == 1663 and len(test) == 656
    assert len({r["dish_id"] for r in train + test}) == len(train) + len(test)
    args.output.mkdir(exist_ok=True, parents=True)
    output = args.output / args.mode
    output.mkdir(exist_ok=True)
    bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    source = bundle["config"]
    assert tuple(source["target_order"]) == tuple(TARGETS)
    assert source["training_manifest_sha256"] == file_hash(args.manifests / "train_dfood.csv")
    config = dict(mode=args.mode, seeds=SEEDS, epochs=EPOCHS, batch_size=BATCH, rgb_lr=RGB_LR,
                  depth_lr=DEPTH_LR, source_sha256=file_hash(args.checkpoint),
                  train_sha256=source["training_manifest_sha256"], test_sha256=file_hash(args.manifests / "test_dfood_raw.csv"),
                  depth_config_sha256=file_hash(args.depth / "depth_config.json"),
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
    path = output / "config.json"
    cfg = json.dumps(config, indent=2) + "\n"
    if path.exists() and path.read_text() != cfg:
        raise ValueError("Run settings changed; use a fresh output directory")
    path.write_text(cfg)
    groups = {k: ChineseImages(rows, args.depth, device) for k, rows in (("train", train), ("dfood", test))}

    def initial_model():
        model = make_model()
        model.load_state_dict(bundle["state_dict"])
        return model, source["mean"], source["std"]

    fit_seeds(groups, args.mode, output, device, initial_model)


if __name__ == "__main__":
    main()
