"""Validation selection and held-out predictions. Selection cannot take test names."""

import json
import numpy as np
from cohort import FIELDS, digest, dump, save_csv, manifest
from criteria import matrix
from holdout import EPOCHS, SPECS, SPLIT, rows, output, scales, valid_splits


def track(name, split, ep, predictions, path, task=None, **extra):
    if task is None:
        task = SPECS[name][0]
    source = (
        "df_test"
        if split == "df_raw"
        else ("cafe1" if split == "blank1" else "cafe2" if split == "blank2" else split)
    )
    truth = rows(source)
    assert [r["dish_id"] for r in truth] == [r["dish_id"] for r in predictions]
    pred = matrix(predictions)
    good = np.isfinite(pred).all(axis=1)
    assert good.any()
    err = np.abs(matrix(truth)[good] - pred[good]).mean(0)
    m = dict(
        n=len(truth),
        valid=int(good.sum()),
        invalid=int((~good).sum()),
        **dict(zip(FIELDS, err)),
        score=float((err / scales(task)).mean()),
        joint_score=float((err / scales()).mean()),
    )
    obj = dict(
        name=name,
        split=split,
        epoch=ep,
        sample_sha256=digest(manifest(source)),
        lock=digest(SPLIT / "lock.json"),
        metrics=m,
        predictions=predictions,
        **extra,
    )
    dump(path, obj)
    return m


def val_path(name, s, ep):
    return output(name) / "validation" / f"{s}_{ep:02d}.json"


def test_path(name, s):
    return output(name) / "test" / f"{s}.json"


def choice(name, paired=False):
    task = SPECS[name][0]
    assert task != "zero"
    assert not paired or name in ("q_a", "q_b", "q_c", "q_d")
    splits = valid_splits("sensor" if paired else task)
    records = []
    for ep in range(1, EPOCHS + 1):
        scores = []
        row = dict(epoch=ep)
        for s in splits:
            j = json.loads(val_path(name, s, ep).read_text())
            assert (j["name"], j["split"], j["epoch"], j["lock"]) == (
                name,
                s,
                ep,
                digest(SPLIT / "lock.json"),
            )
            assert j["sample_sha256"] == digest(manifest(s))
            scores.append(j["metrics"]["score"])
            row.update({s + "_" + k: v for k, v in j["metrics"].items()})
        row["score"] = float(np.mean(scores))
        records.append(row)
    prefix = "paired_" if paired else ""
    save_csv(output(name) / (prefix + "validation.csv"), records)
    best = min(records, key=lambda x: (x["score"], x["epoch"]))
    dest = output(name) / (prefix + "selection.json")
    selection = dict(
        name=name,
        epoch=best["epoch"],
        score=best["score"],
        splits=list(splits),
        task=task,
        criterion="validation_only",
        lock=digest(SPLIT / "lock.json"),
        sd=scales(task).tolist(),
    )
    if dest.exists():
        assert json.loads(dest.read_text()) == selection
    dump(dest, selection)
    return selection


def test_splits(task):
    # DFood-TJ has no measured depth. The optional all-black second view is
    # recorded separately as a missing-depth stress test in the report.
    if task == "sensor":
        return ("cafe1", "cafe2", "blank1", "blank2", "df_test", "df_raw")
    return ("cafe1", "cafe2", "df_test", "df_raw")
