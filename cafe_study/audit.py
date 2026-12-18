"""Check split independence, image identity and label scaling with no model inference."""

import io
import base64
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps
from cohort import BASE, VLM, FIELDS, read, day, digest, dump
from extensions import EXT, rows, image_path, path_of, TEST, RANK
from criteria import read_json, scale_for, metrics, combine, matrix


def audit_images():
    partitions = (
        "train",
        "val",
        "cafe1",
        "cafe2_val",
        "cafe2",
        "df_train",
        "df_val",
        "df_test",
    )
    ds = {k: rows(k) for k in partitions}
    groups = {r["dish_id"]: r["participant_group"] for r in rows_groups()}
    assert {r["dish_id"] for r in ds["val"] + ds["cafe1"]} == {
        r["dish_id"] for r in read(BASE / "manifests/author_test_candidate.csv")
    }
    assert ds["train"] == read(BASE / "manifests/author_train_candidate.csv")
    assert ds["train"] + ds["df_train"] == rows("joint_train")
    for a, b in [("val", "cafe1"), ("cafe2_val", "cafe2")]:
        assert not {day(r["dish_id"]) for r in ds[a]} & {
            day(r["dish_id"]) for r in ds[b]
        }
    people = set()
    for s in ("df_train", "df_val", "df_test"):
        g = {groups[r["dish_id"]] for r in ds[s]}
        assert people.isdisjoint(g)
        people.update(g)
    assert len(people) == 91
    gcs = {
        r["dish_id"]: r for r in read(VLM / "external_holdout/official_rgb_objects.csv")
    }
    cn = {
        int(r["source_image_number"]): r
        for r in read(VLM / "chinese_external/image_fingerprints.csv")
    }

    def pixels(key):
        raw = image_path(key).read_bytes()
        if key.startswith("dish_"):
            ref = gcs[key]
            assert (
                len(raw) == int(ref["size"])
                and base64.b64encode(hashlib.md5(raw).digest()).decode()
                == ref["md5_base64"]
            )
        else:
            assert (
                hashlib.sha256(raw).hexdigest()
                == cn[int(key.split("_")[1])]["byte_sha256"]
            )
        with Image.open(io.BytesIO(raw)) as im:
            return hashlib.sha256(
                ImageOps.exif_transpose(im).convert("RGB").tobytes()
            ).hexdigest()

    keys = [r["dish_id"] for s in partitions for r in ds[s]]
    assert len(set(keys)) == len(keys) == 5612
    with ThreadPoolExecutor(6) as pool:
        hashes = list(pool.map(pixels, keys))
    assert len(set(hashes)) == len(keys)
    check = dict(
        counts={k: len(v) for k, v in ds.items()},
        unique_pixels=len(set(hashes)),
        n_people=len(people),
        cn_split_disjoint=True,
        validation_test_days_disjoint=True,
    )
    dump(EXT / "image_audit.json", check)
    print(check)


def rows_groups():
    return read(path_of("groups"))


def audit_regression(task):
    import torch

    p = EXT / (task + "_resnet_rank")
    cfg = read_json(p / "config.json")
    split = "train" if task == "rgb" else "joint_train"
    assert cfg["scaler"] == split and digest(path_of(split)) == cfg["training_sha256"]
    data = np.array([[float(r[f]) for f in cfg["targets"]] for r in rows(split)])
    sel = read_json(p / "test_selection.json")
    assert sel["splits"] == list(RANK[task])
    ck = torch.load(p / "best.pt", weights_only=True, map_location="cpu", mmap=True)
    assert ck["epoch"] == sel["epoch"] and digest(p / "best.pt") == sel["sha256"]
    assert ck["targets"] == cfg["targets"] and set(ck["targets"]) == set(FIELDS)
    for item in [ck, cfg]:
        np.testing.assert_allclose(data.mean(0), item["mean"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(data.std(0), item["scale"], atol=1e-10, rtol=0)
    sd = scale_for(task)
    recomputed = []
    for i, row in enumerate(read(p / "training.csv"), 1):
        preds = read(p / f"test_{i:02d}.csv")
        scores = {}
        for s in RANK[task]:
            t = rows(s)
            values = [r for r in preds if r["split"] == s]
            assert [r["dish_id"] for r in values] == [r["dish_id"] for r in t]
            scores[s] = metrics(t, matrix(values), sd)
        assert abs(combine(scores) - float(row["score"])) < 1e-10
        recomputed.append((combine(scores), i))
    assert len(recomputed) == 15 and min(recomputed)[1] == sel["epoch"]
    test = read(p / "test.csv")
    assert test == read(p / f"test_{sel['epoch']:02d}.csv")
    assert {int(r["epoch"]) for r in test} == {sel["epoch"]}
    assert [r["dish_id"] for r in test] == [
        r["dish_id"] for s in TEST[task] for r in rows(s)
    ]
    print(task, "ResNet checked", len(data), "training labels, chosen", sel["epoch"])
    return dict(
        n=len(data),
        sha256_train=cfg["training_sha256"],
        epoch=sel["epoch"],
        verified=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("images", "resnet", "all"), default="all")
    args = parser.parse_args()
    if args.only != "resnet":
        audit_images()
    if args.only != "images":
        dump(
            EXT / "resnet_rank_audit.json",
            {t: audit_regression(t) for t in ("rgb", "joint")},
        )
