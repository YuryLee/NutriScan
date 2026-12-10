"""Fingerprint all 3,280 source files and EXIF-oriented, RGB-decoded rasters."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
from pathlib import Path
import struct
import zipfile

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent


def digest_member(archive, name):
    blob = archive.read(name)
    with Image.open(io.BytesIO(blob)) as image:
        codec = image.format
        oriented = ImageOps.exif_transpose(image).convert("RGB")
        width, height = oriented.size
        digest = hashlib.sha256(struct.pack(">II", width, height))
        digest.update(oriented.tobytes())
    return {"source_image_number": int(Path(name).stem), "format": codec, "width": width,
            "height": height, "byte_sha256": hashlib.sha256(blob).hexdigest(),
            "pixel_sha256": digest.hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "source/DFoodTJ-F-Nutr.zip")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive, ThreadPoolExecutor(8) as pool:
        names = sorted(name for name in archive.namelist() if name.endswith(".png"))
        assert len(names) == 3280
        rows = list(pool.map(lambda name: digest_member(archive, name), names))
    with (ROOT / "image_fingerprints.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
