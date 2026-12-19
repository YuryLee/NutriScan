"""Frozen Nutrition5k / DFood-TJ experiments. No test prediction enters selection."""

import json
import os
from functools import lru_cache
from pathlib import Path
from itertools import combinations
import numpy as np
from cohort import BASE, FIELDS, RUN, VLM, day, digest, dump, manifest, read, save_csv
from masked_inputs import ANNOTATIONS, marks
from criteria import matrix

SCRATCH = Path(os.environ.get("NUTRI_SCRATCH", RUN / "scratch"))
SPLIT = RUN / "balanced/split"
ROSTER = "c95bcf402f0bc431b308001ebafb5beb2a303d404f08c4e3b10f3fe01c8a0565"
EPOCHS = 15
TESTS = ("cafe1", "cafe2", "df_test")
SIGNS = {
    "cafe1": "Café 1",
    "cafe2": "Café 2",
    "df_test": "DFood-TJ",
    "df_raw": "DFood-TJ 原图",
}
SPECS = dict(
    q_mask=("joint", "full", True),
    q_raw=("joint", "full", False),
    q_items=("joint", "full", True),
    q_items_raw=("joint", "full", False),
    q_zero=("zero", "base", False),
    r_mask=("joint", "resnet", True),
    r_raw=("joint", "resnet", False),
    r_rgb=("rgb", "resnet", False),
    q_a=("rgb", "language", False),
    q_b=("rgb", "merger", False),
    q_c=("rgb", "top4", False),
    q_d=("rgb", "full", False),
    q_depth=("sensor", "full", False),
)


# The depth contrast has one invalid validation image. Select its paired RGB comparator separately.
def valid_splits(task):
    return (
        ("val", "df_val")
        if task == "joint"
        else (("paired_val",) if task == "sensor" else ("val",))
    )


def rows(key):
    entry = json.loads((SPLIT / "lock.json").read_text())["files"][key]
    path = manifest(key)
    assert digest(path) == entry["sha256"], key
    v = read(path)
    assert len(v) == entry["n"]
    return v


@lru_cache(maxsize=5)
def scales(task="joint"):
    # A zero-shot model has no labels of its own. Use the common joint reference.
    return matrix(rows("joint_train" if task in ("joint", "zero") else "train")).std(
        axis=0
    )


def output(name):
    return RUN / "models" / name


def weights(name):
    return SCRATCH / "weights" / name


def initialize(roster):
    assert digest(roster) == ROSTER
    ids = read(roster)
    assert len(ids) == len({r["dish_id"] for r in ids}) == 5612
    pairs = {
        ("cafe1", "train"): "train",
        ("cafe1", "val"): "val",
        ("cafe1", "test"): "cafe1",
        ("cafe2", "test"): "cafe2",
        ("dfood_tj", "train"): "df_train",
        ("dfood_tj", "val"): "df_val",
        ("dfood_tj", "test"): "df_test",
    }
    root = VLM / "three_domain_study/manifests"
    labels = {}
    for part in [
        "train_cafe1",
        "test_cafe1",
        "test_cafe2",
        "train_dfood",
        "test_dfood_clean",
    ]:
        records = read(root / (part + ".csv"))
        for r in records:
            k = r["dish_id"]
            assert k not in labels
            labels[k] = {f: r[f] for f in ("dish_id",) + FIELDS}
    assert set(labels) == {r["dish_id"] for r in ids}
    groups = {
        r["dish_id"]: r["participant_group"]
        for r in read(VLM / "chinese_external/groups_verified.csv")
    }
    by = {key: [] for key in pairs.values()}
    for r in ids:
        by[pairs[r["source"], r["split"]]].append(labels[r["dish_id"]])

    def keys(k):
        return {r["dish_id"] for r in by[k]}

    official = BASE / "data/nutrition5k_dataset/dish_ids/splits"
    training, testing = [
        set((official / ("depth_" + k + "_ids.txt")).read_text().split())
        for k in ("train", "test")
    ]
    assert (keys("train") | keys("val")) <= training and keys("cafe1") <= testing
    assert not keys("cafe2") & (training | testing)
    assert not set(map(day, keys("train"))) & set(map(day, keys("val")))
    assert keys("df_test") == {
        r["dish_id"] for r in read(root / "test_dfood_clean.csv")
    }
    assert keys("df_train") | keys("df_val") == {
        r["dish_id"] for r in read(root / "train_dfood.csv")
    }
    assert set(marks()) == keys("df_train") | keys("df_val") | keys("df_test")
    persons = [
        {groups[k] for k in keys(key)} for key in ("df_train", "df_val", "df_test")
    ]
    assert [len(g) for g in persons] == [71, 10, 10] and all(
        not a & b for a, b in combinations(persons, 2)
    )
    assert {k: len(v) for k, v in by.items()} == dict(
        train=2417,
        val=324,
        cafe1=503,
        cafe2=228,
        df_train=1449,
        df_val=214,
        df_test=477,
    )
    by["joint_train"] = by["train"] + by["df_train"]
    by["paired_val"] = [r for r in by["val"] if r["dish_id"] != "dish_1564159636"]
    assert len(by["paired_val"]) == 323
    for name, part in by.items():
        assert np.isfinite(matrix(part)).all() and (matrix(part) >= 0).all()
        save_csv(manifest(name), part)
    lock = dict(
        roster=ROSTER,
        files={k: dict(n=len(v), sha256=digest(manifest(k))) for k, v in by.items()},
        train_groups=[69, 71],
        validation_groups=[10, 10],
        marks=digest(ANNOTATIONS),
        masked={
            key: sum(bool(marks()[k]) for k in keys(key))
            for key in ("df_train", "df_val", "df_test")
        },
        rule="Mean validation MAE / train population SD, 5 targets and in-domain validation sets equal, ties earlier",
        epochs=EPOCHS,
    )
    dest = SPLIT / "lock.json"
    if dest.exists():
        assert json.loads(dest.read_text()) == lock
    dump(dest, lock)
    save_csv(SPLIT / "roster.csv", ids)
    print("Locked", digest(dest), lock["masked"], scales(), scales("rgb"))


if __name__ == "__main__":
    import sys

    initialize(Path(sys.argv[1]))
