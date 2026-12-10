"""Fetch and verify the official metric depth PNGs paired with an experiment's RGB images."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from download_data import DEFAULT_ROOT, download_group, list_objects


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--index", type=Path, required=True, help="Local verified-source object listing")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    rgb = args.data_root / "imagery/realsense_overhead"
    image_ids = {f.parent.name for f in rgb.glob("*/rgb.png")}
    if not image_ids:
        p.error(f"No RGB images in {rgb}")
    if args.index.is_file():
        objects = json.loads(args.index.read_text())
    else:
        objects = list_objects("imagery/realsense_overhead/", "*/depth_raw.png")
        if not objects:
            raise ValueError("The official metric-depth object listing is empty")
        args.index.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.index.with_suffix(".tmp")
        tmp.write_text(json.dumps(objects) + "\n")
        tmp.replace(args.index)
    selected = [obj for obj in objects if Path(obj["name"]).parent.name in image_ids]
    ids = {Path(obj["name"]).parent.name for obj in selected}
    assert len(ids) == len(selected) and all(Path(obj["name"]).name == "depth_raw.png" for obj in selected)
    print(f"Found metric depth for {len(ids)}/{len(image_ids)} local RGBs, "
          f"{sum(int(x['size']) for x in selected)/2**20:.1f} MiB", flush=True)
    empty = [Path(x["name"]).parent.name for x in selected if int(x["size"]) == 0]
    print("Official zero-byte depth objects:", empty, flush=True)
    download_group(args.data_root, selected, args.workers)


if __name__ == "__main__":
    main()
