"""Process real paired depth and Chinese RGB with the identical deterministic Qwen processor."""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from cohort import IMAGES, dump, digest, HERE
from extensions import EXT, VIEWS, rows, image_path, path_of, MASKED
from vision import BASE_MODEL, batch, prepare_image, model_load, load_processor
from masked_inputs import qwen_photo, check_lock

sys.path.insert(0, str(HERE.parent))
from NutriScan_VLM.rgbd_qwen35.predict import depth_view, render_chat  # noqa: E402

AUX = Path(os.environ.get("NUTRI_AUX_CACHE", EXT / "cache"))


def photo_for(key):
    if MASKED and key.startswith("dfood_"):
        return qwen_photo(key)
    return prepare_image(image_path(key))


def get_images(key, task, blank=False):
    photo = photo_for(key)
    if task != "sensor":
        return (photo,)
    return photo, depth_view(
        IMAGES / key / "depth_raw.png", "blank" if blank else "measured"
    )


def collate(proc, images):
    if len(images[0]) == 1:
        return batch(proc, [row[0] for row in images])
    result = proc(
        text=[render_chat(proc)] * len(images),
        images=[x for pair in images for x in pair],
        return_mm_token_type_ids=True,
        return_tensors="pt",
        padding=True,
    )
    assert result.image_grid_thw.tolist() == [[1, 20, 20]] * (2 * len(images))
    assert (result.input_ids.eq(proc.image_token_id).sum(1) == 200).all()
    return result


def extra_source(task):
    return "train" if task == "sensor" else "df_train"


def files(task, mode):
    stage = {"full": "pixels", "top4": "early", "merger": "late", "language": "late"}[
        mode
    ]
    return AUX / f"{task}_{stage}.pt", EXT / f"{task}_{stage}.json"


def get_cache(task, mode):
    path, record = files(task, mode)
    meta = json.loads(record.read_text())
    if MASKED:
        assert task == "joint" and meta["mask_lock"] == check_lock()
        assert digest(path) == meta["sha256"]
    assert meta["examples_sha256"] == digest(path_of(extra_source(task)))
    assert meta["base_sha256"] == digest(BASE_MODEL / "config.json")
    data = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    assert data["ids"] == [r["dish_id"] for r in rows(extra_source(task))]
    return data


def save(task, mode, ids, tensors):
    p, record = files(task, mode)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(ids=ids, values=tensors), p.with_suffix(".part"))
    p.with_suffix(".part").replace(p)
    dump(
        record,
        dict(
            n=len(ids),
            shape=list(tensors.shape),
            examples_sha256=digest(path_of(extra_source(task))),
            base_sha256=digest(BASE_MODEL / "config.json"),
            sha256=digest(p),
            **({"mask_lock": check_lock()} if MASKED else {}),
        ),
    )
    print("ready", task, mode, len(ids), flush=True)


def pixels(proc, task):
    ids = [r["dish_id"] for r in rows(extra_source(task))]

    def read_one(key):
        if task == "sensor":
            return depth_view(IMAGES / key / "depth_raw.png", "measured")
        return photo_for(key)

    result = torch.empty(len(ids), 400, 1536, dtype=torch.bfloat16)
    with ThreadPoolExecutor(6) as pool:
        for i in range(0, len(ids), 16):
            part = ids[i : i + 16]
            data = batch(proc, list(pool.map(read_one, part)))
            values = data.pixel_values.reshape(len(part), 400, 1536)
            assert torch.isfinite(values).all()
            result[i : i + len(part)].copy_(values)
            if i % 512 == 0:
                print(task, i, len(ids), flush=True)
    save(task, "full", ids, result)


@torch.no_grad()
def frozen(tower, task, mode, device):
    raw = get_cache(task, "full")
    inputs, ids = raw["values"], raw["ids"]
    modes = ("language", "top4") if mode == "both" else (mode,)
    result = {k: torch.empty(len(ids), 400, 1152, dtype=torch.bfloat16) for k in modes}
    early = {}

    def save_early(mod, args):
        early["features"] = args[0]

    hook = tower.blocks[23].register_forward_pre_hook(save_early)
    try:
        for i in range(0, len(ids), 16):
            rgb = inputs[i : i + 16].to(device)
            grid = torch.tensor([[1, 20, 20]], device=device).repeat(len(rgb), 1)
            z = tower(rgb.flatten(0, 1), grid_thw=grid, return_dict=True)
            for k in modes:
                v = early["features"] if k == "top4" else z.last_hidden_state
                assert v.dtype == torch.bfloat16 and torch.isfinite(v).all()
                result[k][i : i + len(rgb)].copy_(v.view(len(rgb), 400, -1))
    finally:
        hook.remove()
    for k in modes:
        save(task, k, ids, result[k])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", choices=VIEWS, nargs="+", default=VIEWS)
    ap.add_argument("--frozen", choices=("language", "merger", "top4", "both"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    if args.frozen:
        dev = torch.device("cuda:0")
        tower = model_load(torch.device("cpu")).model.visual.to(dev)
        for task in args.tasks:
            frozen(tower, task, args.frozen, dev)
    else:
        processor = load_processor(BASE_MODEL)
        for task in args.tasks:
            pixels(processor, task)
