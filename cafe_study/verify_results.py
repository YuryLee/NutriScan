"""Offline, standard-library check of folds, normalized selection and each tested metric."""

import argparse
import csv
import json
import math
import hashlib
import statistics
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

FIELDS = ("calories", "mass", "protein", "carb", "fat")
MODES = ("language", "merger", "top4", "full")


def csv_rows(p):
    with p.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def near(x, y):
    assert math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-9), (x, y)


def raw_table(folder, tables, files, selected, model, split, epoch):
    """Read a single original evaluation, independently of the summary tables."""
    meta = selected[model]
    name = {
        "train_only": "rgb_resnet_rank",
        "joint_resnet": "joint_resnet_rank",
        "paired_rgb": meta.get("mode"),
        "blank": "sensor",
    }.get(model, model)
    location = folder / name
    if name.endswith("_resnet_rank"):
        filename = f"val_{epoch:02d}.csv" if "val" in split else f"test_{epoch:02d}.csv"
        lines = [r for r in csv_rows(location / filename) if r["split"] == split]
        assert all(int(r["epoch"]) == epoch for r in lines)
    else:
        tag = "blank_" if model == "blank" else ""
        source = "val" if model == "paired_rgb" and split == "paired_val" else split
        rec = json.loads((location / f"{tag}{source}_{epoch:02d}.json").read_text())
        assert rec["mode"] == meta["mode"] and rec["epoch"] == epoch
        assert rec["manifest"] == files[source]["sha256"]
        assert rec["blank"] == (model == "blank")
        if epoch == meta["epoch"]:
            assert rec["sha256"] == meta["sha256"]
        lines = rec["predictions"]
        if source != split:
            keep = {r["dish_id"] for r in tables[split]}
            lines = [r for r in lines if r["dish_id"] in keep]
        keys = ("calories_kcal", "mass_g", "protein_g", "carb_g", "fat_g")
        for r in lines:
            if r["calories"] is None:
                assert all(r[k] is None for k in FIELDS)
                continue
            raw = r["raw"].strip()
            if raw.startswith("```"):
                raw = "\n".join(raw.splitlines()[1:-1])
            obj = json.loads(raw)
            assert set(obj) == set(keys)
            for k, f in zip(keys, FIELDS):
                near(obj[k], r[f])
    assert [r["dish_id"] for r in tables[split]] == [r["dish_id"] for r in lines]
    return {r["dish_id"]: r for r in lines if r["calories"] is not None}


def verify(folder, stage=""):
    for rule in ("test", "validation"):
        check_tables(folder, stage, rule)
    if not stage:
        for m in ("joint_resnet", "joint"):
            check_displays(folder, m)


def check_displays(folder, model):
    data = folder / "display"
    p = data / (model + ".json")
    obj = json.loads(p.read_text())
    annotations = Path(__file__).resolve().parent / "readouts.csv"
    assert hashlib.sha256(annotations.read_bytes()).hexdigest() == obj["annotations"]
    all_rows = csv_rows(annotations)
    marks = {r["dish_id"] for r in all_rows if r["cx"]}
    src = folder / "split/df_test.csv"
    assert hashlib.sha256(src.read_bytes()).hexdigest() == obj["manifest"]
    truth = {r["dish_id"]: r for r in csv_rows(src)}
    assert [r["dish_id"] for r in all_rows] == list(truth)
    assert len(marks) == 199 and len(truth) == 239
    root = folder / ("joint_resnet_rank" if model == "joint_resnet" else "joint")
    state = json.loads((root / "test_selection.json").read_text())
    assert state["epoch"] == obj["epoch"]
    if model == "joint_resnet":
        ref = [t for t in csv_rows(root / "test.csv") if t["split"] == "df_test"]
        assert state["sha256"] == obj["sha256"]
    else:
        packet = json.loads((root / f"df_test_{state['epoch']:02d}.json").read_text())
        assert packet["sha256"] == obj["sha256"]
        ref = packet["predictions"]
    outputs = obj["predictions"]
    assert set(outputs) == {"control", "original", "screen"}
    preds = {}
    for name, items in {**outputs, "ref": ref}.items():
        assert [t["dish_id"] for t in items] == list(truth)
        preds[name] = {t["dish_id"]: t for t in items if t["mass"] is not None}

    def reproduced(d):
        a, b = preds["original"].get(d), preds["ref"].get(d)
        if a is None or b is None:
            return a == b
        return all(
            math.isclose(float(a[k]), float(b[k]), rel_tol=1e-6, abs_tol=1e-5)
            for k in FIELDS
        )

    assert sum(map(reproduced, truth)) == obj["reproduced"]
    assert reproduced("dfood_003280") and obj["restored_sample_agrees"]
    common = marks.intersection(*preds.values())
    metrics = csv_rows(data / (model + ".csv"))
    assert len(metrics) == 3
    for row in metrics:
        result = preds[row["variant"]]
        assert len(common) == obj["valid"] == int(row["n"])
        assert len(marks - set(result)) == int(row["invalid"])
        for key in FIELDS:
            differences = [
                abs(float(result[d][key]) - float(truth[d][key])) for d in common
            ]
            near(statistics.fmean(differences), row[key])
            if key == "mass":
                assert sum(x < 1e-6 for x in differences) == int(row["exact_mass"])
    print(
        "OK ·", model, "· display probe", len(common), "· reproduced", obj["reproduced"]
    )


def check_tables(folder, stage, rule):
    out = folder / ("summary" + stage + ("_validation" if rule == "validation" else ""))
    info = json.loads((out / "selection.json").read_text())
    assert info["criterion"] == rule
    selected = info["models"]
    files = info["locked"]["files"]
    tables = {}
    for name, v in files.items():
        p = folder / "split" / (name + ".csv")
        assert hashlib.sha256(p.read_bytes()).hexdigest() == v["sha256"]
        tables[name] = csv_rows(p)
        assert (
            len(tables[name]) == v["n"]
            and len({r["dish_id"] for r in tables[name]}) == v["n"]
        )
    assert tables["joint_train"] == tables["train"] + tables["df_train"]
    assert tables["paired_val"] == [
        r for r in tables["val"] if r["dish_id"] != "dish_1564159636"
    ]
    part = csv_rows(out / "split_ids.csv")
    assert len({r["dish_id"] for r in part}) == len(part) == 5612
    membership = {r["dish_id"]: (r["split"], r["cluster"]) for r in part}
    folds = defaultdict(set)
    for d, (k, g) in membership.items():
        folds[k].add(g)
    for a, b in (
        ("val", "cafe1"),
        ("cafe2_val", "cafe2"),
        ("df_train", "df_val"),
        ("df_train", "df_test"),
        ("df_val", "df_test"),
    ):
        assert folds[a].isdisjoint(folds[b])
    assert [len(folds[k]) for k in ("df_train", "df_val", "df_test")] == [81, 5, 5]
    scales = {}
    for task, source in (("rgb", "train"), ("joint", "joint_train")):
        scales[task] = {
            k: statistics.pstdev([float(r[k]) for r in tables[source]]) for k in FIELDS
        }
    scales["sensor"] = scales["rgb"]

    @lru_cache(None)
    def output(m, s, ep):
        return raw_table(folder, tables, files, selected, m, s, ep)

    groups = defaultdict(dict)
    vrows = csv_rows(out / "selection_scores.csv")
    for r in vrows:
        m = r["model"]
        sc = selected[m]
        sd = scales[sc["task"]]
        raw = output(m, r["split"], int(r["epoch"]))
        assert len(raw) + int(r["invalid"]) == len(tables[r["split"]])
        for f in FIELDS:
            near(sd[f], sc["scales"][f])
            diffs = (
                abs(float(raw[t["dish_id"]][f]) - float(t[f]))
                for t in tables[r["split"]]
                if t["dish_id"] in raw
            )
            near(statistics.fmean(diffs), r[f])
        value = statistics.fmean(float(r[f]) / sd[f] for f in FIELDS)
        near(value, r["score"])
        assert int(r["n"]) == len(tables[r["split"]])
        groups[m, int(r["epoch"])][r["split"]] = value
    curves = defaultdict(list)
    validation = {
        "rgb": {"val", "cafe2_val"},
        "joint": {"val", "cafe2_val", "df_val"},
        "sensor": {"paired_val", "cafe2_val"},
    }
    ranking = (
        {
            "rgb": {"cafe1", "cafe2"},
            "sensor": {"cafe1", "cafe2"},
            "joint": {"cafe1", "cafe2", "df_test"},
        }
        if rule == "test"
        else validation
    )
    for r in csv_rows(out / "curves.csv"):
        m, e = r["model"], int(r["epoch"])
        parts = groups[m, e]
        assert set(parts) == ranking[selected[m]["task"]] == set(selected[m]["splits"])
        score = statistics.fmean(parts.values())
        near(score, r["score"])
        curves[m].append((score, e))
    for m, v in curves.items():
        assert sorted(e for _, e in v) == list(range(1, 16))
        score, ep = min(v)
        near(score, selected[m]["score"])
        assert ep == selected[m]["epoch"]
    assert set(curves) == set(selected) - {"blank"}
    if info["strategy"]:
        assert info["strategy"] == min(MODES, key=lambda k: min(curves[k])[0])
    truth = {
        r["dish_id"]: r
        for s in ("cafe1", "cafe2", "df_test", "val", "cafe2_val", "df_val")
        for r in tables[s]
    }
    seen = defaultdict(set)
    err = defaultdict(dict)
    for r in csv_rows(out / "predictions.csv"):
        m, s, d = r["model"], r["split"], r["dish_id"]
        fold = "val" if s == "paired_val" else s
        assert membership[d] == (fold, r["group"]) and d not in seen[m, s]
        assert selected[m]["epoch"] == int(r["epoch"])
        seen[m, s].add(d)
        raw = output(m, s, int(r["epoch"]))
        assert bool(r["pred_calories"]) == (d in raw)
        for k in FIELDS:
            near(truth[d][k], r["true_" + k])
            if d in raw:
                near(raw[d][k], r["pred_" + k])
        if r["pred_calories"]:
            err[m, s][d] = {
                k: abs(float(r["pred_" + k]) - float(truth[d][k])) for k in FIELDS
            }
    metrics = csv_rows(out / "metrics.csv")
    remaining = set(seen)
    for r in metrics:
        key = (r["model"], r["split"])
        remaining.remove(key)
        assert (
            len(seen[key])
            == int(r["n"])
            == len(tables[key[1]])
            == len(err[key]) + int(r["invalid"])
        )
        for f in FIELDS:
            near(statistics.fmean(v[f] for v in err[key].values()), r[f])
        den = scales[selected[key[0]]["task"]]
        near(statistics.fmean(float(r[f]) / den[f] for f in FIELDS), r["score"])
        assert r["role"] == ("validation" if "val" in r["split"] else "test")
    assert not remaining
    for m, obj in selected.items():
        expected = {"cafe1", "cafe2"}
        if obj["task"] != "sensor":
            expected.add("df_test")
        if m != "blank":
            expected.update(validation[obj["task"]])
        assert {s for name, s in seen if name == m} == expected
    for row in csv_rows(out / "common.csv"):
        s = row["split"]
        ids = set.intersection(*(set(d) for (m, ss), d in err.items() if ss == s))
        assert len(ids) == int(row["n"])
        for f in FIELDS:
            near(statistics.fmean(err[row["model"], s][d][f] for d in ids), row[f])
    pairs = csv_rows(out / "paired.csv")
    for r in pairs:
        a, b = [err[r[k], r["split"]] for k in ("model", "reference")]
        keys = a.keys() & b.keys()
        assert len(keys) == int(r["n"])
        assert len({membership[d][1] for d in keys}) == int(r["groups"])
        near(
            statistics.fmean(a[d][r["metric"]] - b[d][r["metric"]] for d in keys),
            r["difference"],
        )
    print(
        f"OK · {rule} · {len(part)} images · {len(curves)} selections · {len(metrics) * 5} MAEs · {len(pairs)} pairwise differences"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without python -O to enable checks")
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "folder", type=Path, help="Run directory containing split/ and summary/"
    )
    ap.add_argument("--stage", choices=("all", "rgb", "resnet"), default="all")
    args = ap.parse_args()
    verify(args.folder, "" if args.stage == "all" else "_" + args.stage)
