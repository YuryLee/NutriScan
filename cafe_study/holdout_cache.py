"""Create training pixel caches for the locked protocol, without evaluating any holdout."""

from concurrent.futures import ThreadPoolExecutor
from holdout import SCRATCH, rows, SPLIT
from cohort import digest, dump, manifest
from masked_inputs import qwen_photo, ANNOTATIONS
from vision import BASE_MODEL, load_processor, batch, prepare_image
from extensions import image_path
from extra_views import depth_view, IMAGES
import torch
import json
import sys


def file_for(view):
    return SCRATCH / "cache" / (view + ".pt")


def prepare(view, proc):
    name = "train" if view in ("rgb", "sensor") else "df_train"
    keys = [r["dish_id"] for r in rows(name)]
    path = file_for(view)
    path.parent.mkdir(exist_ok=True, parents=True)
    meta = dict(
        view=view,
        manifest=digest(manifest(name)),
        lock=digest(SPLIT / "lock.json"),
        grid=[1, 20, 20],
        config=digest(BASE_MODEL / "config.json"),
        masks=digest(ANNOTATIONS),
    )
    if path.exists() and path.with_suffix(".json").exists():
        existing = json.loads(path.with_suffix(".json").read_text())
        assert (
            all(existing[k] == v for k, v in meta.items())
            and digest(path) == existing["sha256"]
        )
        return

    def get(k):
        if view == "mask":
            return qwen_photo(k)
        if view == "sensor":
            return depth_view(IMAGES / k / "depth_raw.png", "measured")
        return prepare_image(image_path(k))

    pixels = torch.empty(len(keys), 400, 1536, dtype=torch.bfloat16)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for pos in range(0, len(keys), 16):
            subset = keys[pos : pos + 16]
            pix = batch(proc, list(pool.map(get, subset))).pixel_values
            assert torch.isfinite(pix).all()
            pixels[pos : pos + len(subset)].copy_(pix.reshape(len(subset), 400, 1536))
            if pos % 512 == 0:
                print("preparing", view, pos, len(keys))
    torch.save(dict(ids=keys, pixels=pixels), path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)
    dump(path.with_suffix(".json"), dict(**meta, sha256=digest(path)))
    print("ready", view, len(keys))


def get(view):
    f = file_for(view)
    meta = json.loads(f.with_suffix(".json").read_text())
    assert (
        meta["lock"] == digest(SPLIT / "lock.json")
        and meta["view"] == view
        and meta["masks"] == digest(ANNOTATIONS)
    )
    assert meta["config"] == digest(BASE_MODEL / "config.json") and meta[
        "sha256"
    ] == digest(f)
    return torch.load(f, weights_only=True, map_location="cpu", mmap=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    proc = load_processor(BASE_MODEL)
    for arg in sys.argv[1:]:
        assert arg in ("rgb", "sensor", "mask", "raw")
        prepare(arg, proc)
