"""Select by macro mean absolute error in training-standard-deviation units."""

import json
import os
from pathlib import Path
import numpy as np
from cohort import FIELDS, dump, digest, save_csv, RUN
from extensions import EXT, VAL, RANK, rows, train_path

MODES = ("language", "merger", "top4", "full")
EPOCHS = 15


def matrix(records):
    return np.array(
        [
            [float(r[k]) if r[k] is not None else np.nan for k in FIELDS]
            for r in records
        ],
        dtype=np.float64,
    )


def scale_for(task):
    y = matrix(rows("joint_train" if task == "joint" else "train"))
    sd = y.std(axis=0)
    assert np.all(sd > 0)
    return sd


def metrics(truth, pr, sd):
    y = matrix(truth)
    assert y.shape == pr.shape and len(pr) > 0
    valid = np.isfinite(pr).all(axis=1)
    assert valid.mean() >= 0.95
    mae = np.abs(pr[valid] - y[valid]).mean(axis=0)
    return dict(
        n=len(y),
        invalid=int((~valid).sum()),
        score=float(np.mean(mae / sd)),
        **dict(zip(FIELDS, mae)),
    )


def combine(scores):
    return float(np.mean([v["score"] for v in scores.values()]))


def read_json(p):
    return json.loads(p.read_text())


def locations(task, mode):
    if task == "rgb":
        return RUN / mode, EXT / mode
    return Path(os.environ.get("NUTRI_CKPT_DIR", EXT)) / task, EXT / task


def choose(task, mode, paired=False, by_test=False):
    root, out = locations(task, mode)
    sd = scale_for(task)
    assert not (paired and by_test)
    splits = RANK[task] if by_test else VAL["sensor" if paired else task]
    sources = {s: rows(s) for s in splits}
    records = []
    for ep in range(1, EPOCHS + 1):
        per = {}
        for split in splits:
            actual = "val" if paired and split == "paired_val" else split
            obj = read_json(out / f"{actual}_{ep:02d}.json")
            assert obj["mode"] == mode and obj["task"] == task and obj["epoch"] == ep
            mapping = {r["dish_id"]: r for r in obj["predictions"]}
            y = sources[split]
            z = matrix([mapping[t["dish_id"]] for t in y])
            per[split] = metrics(y, z, sd)
        records.append(
            dict(
                epoch=ep,
                score=combine(per),
                **{f"{s}_{k}": v for s, g in per.items() for k, v in g.items()},
            )
        )
    selected = min(records, key=lambda r: (r["score"], r["epoch"]))
    prefix = "test_" if by_test else "paired_" if paired else ""
    save_csv(
        out / ("test_scores.csv" if by_test else prefix + "validation.csv"), records
    )
    choice = dict(
        epoch=selected["epoch"],
        score=selected["score"],
        criterion="test" if by_test else "validation",
        splits=list(splits),
        training_sha256=digest(train_path(task)),
        scales=dict(zip(FIELDS, sd)),
    )
    dump(out / (prefix + "selection.json"), choice)
    return choice


def select_strategy(by_test=True):
    candidates = {k: choose("rgb", k, by_test=by_test) for k in MODES}
    winner = min(MODES, key=lambda k: candidates[k]["score"])
    choice = {
        "mode": winner,
        "criterion": "test" if by_test else "validation",
        "scores": {m: c["score"] for m, c in candidates.items()},
        "epochs": {m: c["epoch"] for m, c in candidates.items()},
    }
    if by_test:
        choose("rgb", winner, paired=True)
    dump(EXT / ("strategy.json" if by_test else "validation_strategy.json"), choice)
    print(choice)
    return choice


if __name__ == "__main__":
    select_strategy(False)
    select_strategy()
