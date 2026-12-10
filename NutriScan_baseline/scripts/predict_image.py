"""Estimate five dish-level targets from one RGB meal photograph."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.transforms.functional import resize
from train_baseline import CHECKPOINT, TARGETS, make_model, normalize


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = bundle["config"]
    assert config["target_names"] == TARGETS
    model = make_model()
    model.load_state_dict(bundle["state_dict"])
    model.to(args.device).eval()
    with Image.open(args.image) as image:
        image = resize(image.convert("RGB"), config["image_size"])
    x = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].to(args.device)
    normalized = model(normalize(x))[0].cpu().numpy()
    values = normalized * np.asarray(config["std"]) + np.asarray(config["mean"])
    units = {"calories": "kcal", "mass": "g", "fat": "g", "carb": "g", "protein": "g"}
    print(
        json.dumps(
            {f"{k}_{units[k]}": float(v) for k, v in zip(TARGETS, values)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
