"""Pure Python replication from native per-epoch predictions. No GPU, weights or photos."""

import argparse
import hashlib
import math
import statistics
import csv
import json
from pathlib import Path

FIELDS = ("calories", "mass", "protein", "carb", "fat")
SIZES = {"cafe1": 649, "cafe2": 228, "dfood": 477}
CROSS = ("visible", "masked")


def csvfile(p):
    with p.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def obj(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9), (a, b)


def index(rows):
    mapping = {r["dish_id"]: r for r in rows}
    assert len(mapping) == len(rows)
    return mapping


def score(truth, pred, sd, ref):
    valid = [
        d
        for d in truth
        if all(
            pred[d][k] is not None and math.isfinite(float(pred[d][k])) for k in FIELDS
        )
    ]
    assert len(valid) >= 0.95 * len(truth)
    assert int(ref["n"]) == len(truth) and int(ref["invalid"]) == len(truth) - len(
        valid
    )
    errors = {}
    for k in FIELDS:
        errs = [abs(float(truth[d][k]) - float(pred[d][k])) for d in valid]
        errors[k] = statistics.fmean(errs)
        check(errors[k], ref[k])
        if k == "mass" and "exact" in ref:
            assert int(ref["exact"]) == sum(e < 1e-6 for e in errs)
    norm = statistics.fmean(errors[k] / sd[k] for k in FIELDS)
    check(norm, ref["score"])
    return norm


def run(root):
    base = root / "balanced"
    exp = root / "masked_joint"
    out = exp / "analysis"
    lock = obj(exp / "split/lock.json")
    selection = obj(out / "selection.json")
    assert sha(exp / "split/lock.json") == selection["lock"]
    assert sha(base / "split/lock.json") == lock["base"]
    for name, f in lock["files"].items():
        assert sha(exp / "split" / (name + ".csv")) == f["sha256"]
    for name, h in selection["hashes"].items():
        assert sha(out / (name + ".csv")) == h
    train = index(csvfile(exp / "split/joint_train.csv"))
    assert len(train) == 4258 and sum(k.startswith("dfood_") for k in train) == 1663
    assert sha(base / "split/joint_train.csv") == sha(exp / "split/joint_train.csv")
    sd = {k: statistics.pstdev(float(r[k]) for r in train.values()) for k in FIELDS}
    for k in FIELDS:
        check(sd[k], selection["sd"][k])
    truth = {d: index(csvfile(exp / "split" / (d + ".csv"))) for d in SIZES}
    ids = set()
    for d, n in SIZES.items():
        old = index(
            [
                r
                for shard in lock["folds"][d]
                for r in csvfile(base / "split" / (shard + ".csv"))
            ]
        )
        assert old == truth[d] and len(old) == n and not (ids & set(old))
        ids.update(old)
    assert not ids & set(train)
    pixels = csvfile(exp / "split/pixels.csv")
    assert sha(exp / "split/pixels.csv") == lock["pixels_sha256"]
    assert len(index(pixels)) == 2140
    assert set(index(pixels)) == {d for d in set(train) | ids if d.startswith("dfood_")}
    for fold, expected in [("df_train", 1141), ("df_val", 238), ("df_test", 238)]:
        assert sum(int(r["masked"]) for r in pixels if r["fold"] == fold) == expected
    train_ids = {r["participant_group"] for r in pixels if r["fold"] == "df_train"}
    test_ids = {r["participant_group"] for r in pixels if r["fold"] != "df_train"}
    assert len(train_ids) == 81 and len(test_ids) == 10 and not train_ids & test_ids
    rows = csvfile(out / "all_metrics.csv")
    curves = csvfile(out / "epochs.csv")
    picked = csvfile(out / "metrics.csv")
    ctr = csvfile(out / "controls.csv")
    assert (len(rows), len(curves), len(picked), len(ctr)) == (180, 60, 12, 8)
    cnt = 0
    invalid = 0
    for model, sub in (("qwen", "joint"), ("resnet", "joint_resnet_rank")):
        for c, home in zip(CROSS, (base, exp)):
            folder = home / sub
            cfg = obj(folder / "config.json")
            assert cfg["training_sha256"] == sha(exp / "split/joint_train.csv")
            assert cfg["epochs"] == 15 and cfg["seed"] == 42 and cfg["batch"] == 32

            def current(rs):
                return [r for r in rs if r["model"] == model and r["train"] == c]

            best = next(r for r in current(selection["selection"]))
            scores = []
            for ep in range(1, 16):
                if model == "qwen":
                    p = [
                        r
                        for parts in lock["folds"].values()
                        for s in parts
                        for r in obj(folder / f"{s}_{ep:02}.json")["predictions"]
                    ]
                else:
                    p = [
                        r
                        for s in ("val", "test")
                        for r in csvfile(folder / f"{s}_{ep:02}.csv")
                    ]
                raw = index(p)
                assert set(raw) == ids
                cnt += len(p)
                refs = {r["domain"]: r for r in current(rows) if int(r["epoch"]) == ep}
                parts = []
                for d in SIZES:
                    val = score(truth[d], raw, sd, refs[d])
                    parts.append(val)
                    invalid += int(refs[d]["invalid"])
                    if ep == best["epoch"]:
                        assert refs[d] in picked
                scores.append(statistics.fmean(parts))
                check(
                    scores[-1],
                    next(r["score"] for r in current(curves) if int(r["epoch"]) == ep),
                )
            assert scores.index(min(scores)) + 1 == best["epoch"]
            check(best["score"], min(scores))
            for test in CROSS:
                r = next(row for row in current(ctr) if row["test"] == test)
                assert int(r["epoch"]) == best["epoch"]
                p = index(
                    [
                        item
                        for part in lock["folds"]["dfood"]
                        for item in obj(
                            exp / "controls" / f"{model}_{c}_{test}_{part}.json"
                        )["predictions"]
                    ]
                )
                assert set(p) == set(truth["dfood"])
                score(truth["dfood"], p, sd, r)
            print(model, c, "epoch", best["epoch"], "score", round(min(scores), 7))
    print(
        "Verified",
        cnt,
        "predictions,",
        invalid,
        "invalid,",
        len(rows) * 5,
        "per-epoch MAEs, and 8 cross evaluations",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root", nargs="?", type=Path, default=Path(__file__).resolve().parent.parent
    )
    run(parser.parse_args().root)
