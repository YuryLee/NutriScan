"""Turn the same RGB view seen by Qwen into a near-bright relative depth image."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import IMAGE_SIZE


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def view(path):
    # Preserve the exact RGB content and placement of protocol.prepare_image.
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    resized = ImageOps.contain(rgb, (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    left = round((IMAGE_SIZE - resized.width) / 2)
    top = round((IMAGE_SIZE - resized.height) / 2)
    square = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
    square.paste(resized, (left, top))
    return square, (left, top, left + resized.width, top + resized.height), rgb.size


def save_map(job):
    dst, array, box, size = job
    left, top, right, bottom = box
    area = array[top:bottom, left:right]
    lo, hi = np.percentile(area, [2, 98])
    if not np.isfinite(area).all() or hi <= lo:
        raise ValueError(f"Degenerate relative depth for {dst.stem}")
    scaled = 1 + np.rint(254 * np.clip((area - lo) / (hi - lo), 0, 1))
    im = Image.fromarray(scaled.astype(np.uint8)).resize(size, Image.Resampling.BILINEAR)
    temporary = dst.with_suffix(".part")
    im.save(temporary, format="PNG", compress_level=1)
    temporary.replace(dst)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Positive batch size required")
    entries = {}
    for path in args.manifests:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                dish, image = row["dish_id"], Path(row["image_path"])
                if dish in entries or Path(dish).name != dish:
                    raise ValueError(f"Duplicate or invalid meal ID {dish}")
                entries[dish] = image
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(model="depth-anything/Depth-Anything-V2-Large-hf",
                  files_sha256={p: sha256(args.model / p) for p in
                                ("model.safetensors", "config.json", "preprocessor_config.json")},
                  manifests_sha256=[sha256(p) for p in args.manifests],
                  script_sha256=sha256(Path(__file__)), batch_size=args.batch_size,
                  input_rgb_side=IMAGE_SIZE, output_percentiles=[2, 98],
                  torch=str(torch.__version__), dtype="float32", tensor_cores=False)
    config_path = args.out / "depth_config.json"
    if config_path.is_file() and config != json.loads(config_path.read_text()):
        raise ValueError("Depth-generation settings differ; choose a fresh output directory")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    todo = [d for d in entries if not (args.out / f"{d}.png").exists()]
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = AutoImageProcessor.from_pretrained(args.model, local_files_only=True, use_fast=True)
    model = AutoModelForDepthEstimation.from_pretrained(args.model, local_files_only=True).eval().cuda()
    print(f"Producing {len(todo)} maps of {len(entries)} images", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        writes = []
        for offset in range(0, len(todo), args.batch_size):
            dishes = todo[offset:offset + args.batch_size]
            views = list(pool.map(view, (entries[d] for d in dishes)))
            inputs = processor(images=[v[0] for v in views], return_tensors="pt").to("cuda")
            depth = model(**inputs).predicted_depth.unsqueeze(1)
            maps = torch.nn.functional.interpolate(depth, size=(IMAGE_SIZE, IMAGE_SIZE),
                      mode="bicubic", align_corners=False).squeeze(1).cpu().numpy()
            # Only one batch of PNG writes overlaps with the following model call.
            for future in writes:
                future.result()
            writes = [pool.submit(save_map, (args.out / f"{d}.png", arr, v[1], v[2]))
                      for d, arr, v in zip(dishes, maps, views)]
            if offset % (10 * args.batch_size) == 0:
                print(f"{offset + len(dishes)}/{len(todo)} inferred", flush=True)
        for future in writes:
            future.result()
    print("Verified completion:", len(entries), "maps", flush=True)


if __name__ == "__main__":
    main()
