"""Verify the raw inputs, mask extents and Qwen cache independently, on CPU."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import struct
from collections import Counter
import numpy as np
from PIL import Image, ImageOps
import torch

from cohort import read, dump, digest
from extensions import EXT, DF, rows, image_path, path_of
from masked_inputs import check_lock, masked_input, FILL, marks
from vision import BASE_MODEL, load_processor, batch
from protocol import IMAGE_SIZE
from extra_views import get_cache


def main():
    torch.set_num_threads(2)
    lock = check_lock()
    refs = {
        int(r["source_image_number"]): r for r in read(DF / "image_fingerprints.csv")
    }
    audit = {r["dish_id"]: r for r in read(EXT / "split/pixels.csv")}
    prior = {
        r["dish_id"]
        for r in read(DF / "scale_audit.csv")
        if r["scale_visibility"] == "readable_scale_digits"
    }
    assert all(marks()[k] for k in prior if k in marks())
    data = get_cache("joint", "full")
    proc = load_processor(BASE_MODEL)

    def verify(k):
        info = audit[k]
        ref = refs[int(k.split("_")[1])]
        path = image_path(k)
        assert digest(path) == ref["byte_sha256"]
        with Image.open(path) as src:
            native = ImageOps.exif_transpose(src).convert("RGB")
        assert native.size == tuple(int(info[c]) for c in ("w", "h"))
        h = hashlib.sha256(struct.pack(">II", *native.size))
        h.update(native.tobytes())
        assert h.hexdigest() == ref["pixel_sha256"]
        orig = np.array(native)
        rect = marks()[k]
        if rect:
            x0, y0, x1, y1 = [int(info[c]) for c in ("x0", "y0", "x1", "y1")]
            w, h = native.size
            cx, cy, bw, bh = rect
            side = max(w, h)
            assert x0 == max(
                0, int(((2 * cx - bw) / 200) * side - (side - w) / 2 + 1e-7)
            )
            assert y0 == max(
                0, int(((2 * cy - bh) / 200) * side - (side - h) / 2 + 1e-7)
            )
            assert x1 == min(
                w, int(np.ceil(((2 * cx + bw) / 200) * side - (side - w) / 2 - 1e-7))
            )
            assert y1 == min(
                h, int(np.ceil(((2 * cy + bh) / 200) * side - (side - h) / 2 - 1e-7))
            )
            assert np.any(orig[y0:y1, x0:x1] != 128)
            orig[y0:y1, x0:x1] = FILL
        photo = masked_input(k)
        assert np.array_equal(orig, np.asarray(photo))
        return ImageOps.pad(
            photo,
            (IMAGE_SIZE, IMAGE_SIZE),
            method=Image.Resampling.BILINEAR,
            color=(0, 0, 0),
        )

    ids = [r["dish_id"] for r in read(path_of("groups"))]
    assert ids[:1663] == data["ids"] and set(ids) == set(audit) == set(marks())
    with ThreadPoolExecutor(5) as pool:
        for i in range(0, len(ids), 16):
            keys = ids[i : i + 16]
            images = list(pool.map(verify, keys))
            if i < 1663:
                n = min(1663 - i, len(keys))
                pixels = (
                    batch(proc, images[:n])
                    .pixel_values.reshape(n, 400, 1536)
                    .bfloat16()
                )
                assert torch.equal(pixels, data["values"][i : i + n])
            if i % 512 == 0:
                print("audited", i, flush=True)
    assert len(rows("joint_train")) == 4258
    counts = Counter(r["fold"] for r in audit.values() if r["masked"] == "1")
    areas = [float(r["area"]) for r in audit.values() if r["masked"] == "1"]
    summary = dict(
        mask_lock=lock,
        verified_byte_and_pixel_hashes=len(ids),
        exact_native_coverage=len(ids),
        exact_cache_matches=len(data["ids"]),
        previous_readable_audit_included=len(prior & set(ids)),
        masked=counts,
        unchanged=len(ids) - len(areas),
        area_on_masked_dict=dict(
            median=np.median(areas), mean=np.mean(areas), maximum=max(areas)
        ),
    )
    dump(EXT / "mask_checks.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
