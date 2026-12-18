"""Lock the RGB-D paired sample and the multimodal study's participant-safe Chinese folds."""

import hashlib
import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

import numpy as np
from PIL import Image, ImageOps
from cohort import (
    BASE,
    day,
    SEED,
    VLM,
    IMAGES,
    RUN,
    FIELDS,
    load,
    read,
    dump,
    digest,
    save_csv,
    manifest,
    SIZES,
)

MASKED = os.environ.get("NUTRI_MASK_STUDY") == "1"
EXT = RUN / ("masked_joint" if MASKED else "balanced")
SPLIT = EXT / "split"
DF = VLM / "chinese_external"
VIEWS = ("sensor", "joint")
VAL = {
    "rgb": ("val", "cafe2_val"),
    "sensor": ("paired_val", "cafe2_val"),
    "joint": ("val", "cafe2_val", "df_val"),
}
TEST = {
    "sensor": ("cafe1", "cafe2"),
    "joint": ("cafe1", "cafe2", "df_test"),
    "rgb": ("cafe1", "cafe2", "df_test"),
}
# Exploratory selection folds. DFood transfer is never ranked for single-source runs.
RANK = {"rgb": ("cafe1", "cafe2"), "sensor": ("cafe1", "cafe2"), "joint": TEST["joint"]}
rows = load
path_of = manifest


def image_path(d):
    return (DF / "images" if d.startswith("dfood_") else IMAGES) / d / "rgb.png"


def train_path(task):
    return path_of("joint_train" if task == "joint" else "train")


def check_sensor(d):
    depth = IMAGES / d / "depth_raw.png"
    if not depth.stat().st_size:
        return False
    with Image.open(depth) as dep, Image.open(image_path(d)) as rgb:
        a = np.asarray(dep)
        assert (
            dep.size == rgb.size
            and a.ndim == 2
            and a.dtype.kind in "iu"
            and a.max() > 0
        )
    return True


def check_chinese(item):
    d, ref = item
    p = image_path(d)
    assert digest(p) == ref["byte_sha256"]
    with Image.open(p) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        h = hashlib.sha256(struct.pack(">II", *rgb.size))
        h.update(rgb.tobytes())
        assert h.hexdigest() == ref["pixel_sha256"]
        return h.hexdigest()


def halves(items, key):
    counts = Counter(key(r) for r in items)
    rng = np.random.default_rng(SEED)
    for attempt in range(1, 100001):
        left = set(rng.permutation(sorted(counts))[: len(counts) // 2].tolist())
        if sum(counts[k] for k in left) == len(items) // 2:
            return (
                [r for r in items if key(r) in left],
                [r for r in items if key(r) not in left],
                attempt,
            )
    raise RuntimeError("Cannot balance membership using these groups")


def make():
    SPLIT.mkdir(exist_ok=True, parents=True)
    inv = {
        r["dish_id"]
        for r in read(VLM / "external_holdout/inventory.csv")
        if r["cafe"] == "cafe2"
    }
    original = dict(
        train=read(BASE / "manifests/author_train_candidate.csv"),
        cafe1=read(BASE / "manifests/author_test_candidate.csv"),
        cafe2=[
            r
            for r in read(VLM / "external_holdout/manifest.csv")
            if r["dish_id"] in inv
        ],
    )
    original["val"], original["cafe1"], n5_draws = halves(
        original["cafe1"], lambda r: day(r["dish_id"])
    )
    original["cafe2_val"], original["cafe2"], c2_draws = halves(
        original["cafe2"], lambda r: day(r["dish_id"])
    )
    for k, values in original.items():
        assert len(values) == SIZES[k]
    all_n5 = [r["dish_id"] for g in original.values() for r in g]
    assert len(set(all_n5)) == len(all_n5) == 3472
    with ThreadPoolExecutor(6) as pool:
        miss = {d for d, ok in zip(all_n5, pool.map(check_sensor, all_n5)) if not ok}
    assert miss == {"dish_1564159636"}
    paired = [r for r in original["val"] if r["dish_id"] not in miss]
    assert len(paired) == 323
    print("Aligned depths", len(all_n5) - len(miss), "missing", miss, flush=True)
    groups = {r["dish_id"]: r for r in read(DF / "groups_verified.csv")}
    refs = {
        int(r["source_image_number"]): r for r in read(DF / "image_fingerprints.csv")
    }
    previous = VLM / "three_domain_study/manifests"

    def cn(k):
        return [
            {f: r[f] for f in ("dish_id", *FIELDS)}
            for r in read(previous / (k + ".csv"))
        ]

    trainpool, test = cn("train_dfood"), cn("test_dfood_clean")

    def who(r):
        return groups[r["dish_id"]]["participant_group"]

    assert (
        len(trainpool),
        len(set(map(who, trainpool))),
        len(test),
        len(set(map(who, test))),
    ) == (1663, 81, 477, 10)
    valtest, test, df_draws = halves(test, who)
    cnparts = dict(df_train=trainpool, df_val=valtest, df_test=test)
    groups_out = []
    ids = set()
    seen = {k: set() for k in ("participant_group", "occasion_group", "portion_group")}
    for k, part in cnparts.items():
        partids = {r["dish_id"] for r in part}
        assert len(partids) == len(part) and not partids & ids
        ids.update(partids)
        for col, used in seen.items():
            values = {groups[d][col] for d in partids}
            assert not used & values
            used.update(values)
        groups_out.extend(
            dict(dish_id=r["dish_id"], fold=k, participant_group=who(r)) for r in part
        )
        print(k, len(part), len(set(map(who, part))), flush=True)
    items = [(d, refs[int(d.split("_")[1])]) for d in sorted(ids)]
    with ThreadPoolExecutor(6) as pool:
        pixels = set(pool.map(check_chinese, items))
    assert len(pixels) == len(ids) == 2140

    # Keep column order identical across sources. The external model sees only the photo.
    def clean(part):
        return [{f: r[f] for f in ("dish_id", *FIELDS)} for r in part]

    joint = clean(original["train"] + trainpool)
    allrows = {
        **original,
        **cnparts,
        "paired_val": paired,
        "joint_train": joint,
        "groups": groups_out,
    }
    lock = dict(
        individuals={k: len(set(map(who, part))) for k, part in cnparts.items()},
        unique_cn_pixels=len(pixels),
        sensor_missing=sorted(miss),
        seed=SEED,
        draws={"cafe1": n5_draws, "cafe2": c2_draws, "dfood": df_draws},
        files={},
    )
    for k, data in allrows.items():
        if k in SIZES:
            assert len(data) == SIZES[k]
        p = path_of(k)
        if p.exists():
            assert read(p) == data
        else:
            save_csv(p, data)
        lock["files"][k] = dict(n=len(data), sha256=digest(p))
    target = SPLIT / "lock.json"
    if target.exists():
        assert json.loads(target.read_text()) == lock
    else:
        dump(target, lock)
    print("locked", lock["individuals"], lock["files"]["joint_train"], flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-d", action="store_true",
                        help="Use the published D strategy without rerunning A-D.")
    args = parser.parse_args()
    make()
    if args.fixed_d:
        strategy = EXT / "strategy.json"
        if not strategy.exists():
            dump(strategy, dict(mode="full", criterion="fixed D"))
        elif json.loads(strategy.read_text())["mode"] != "full":
            raise ValueError("Existing strategy differs from D. Use a new NUTRI_RUN.")
