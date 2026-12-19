"""Recalculate the validation choices and test results with Python 3.10+ alone."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

MAIN = {
    "r_mask": "ResNet-50 联合 · 遮挡",
    "q_zero": "Qwen 9B 零样本",
    "q_mask": "Qwen D 联合 · 遮挡",
}
JOINT = ("r_mask", "r_raw", "q_mask", "q_raw", "q_items", "q_items_raw")
SINGLE = ("r_rgb", "q_a", "q_b", "q_c", "q_d", "q_depth")
FIELDS = ("calories", "mass", "protein", "carb", "fat")
SITES = {"cafe1": "Café 1", "cafe2": "Café 2", "df_test": "DFood-TJ"}
SOURCE = {"df_raw": "df_test", "blank1": "cafe1", "blank2": "cafe2"}


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(a, b):
    if not math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError((a, b))


def measure(errors, sd):
    mae = [statistics.fmean(x) for x in zip(*errors.values(), strict=True)]
    score = statistics.fmean(x / y for x, y in zip(mae, sd, strict=True))
    return mae, score


def verify(root, partial=False):
    split = root / "balanced/split"
    lock = load(split / "lock.json")
    lock_hash = digest(split / "lock.json")
    data = {}
    for key, info in lock["files"].items():
        path = split / (key + ".csv")
        assert digest(path) == info["sha256"]
        data[key] = read(path)
        assert len(data[key]) == info["n"]
    assert lock["masked"] == {"df_train": 993, "df_val": 148, "df_test": 476}

    def ids(name):
        return [row["dish_id"] for row in data[name]]

    keys = ("train", "val", "cafe1", "cafe2", "df_train", "df_val", "df_test")
    all_ids = [i for k in keys for i in ids(k)]
    assert len(all_ids) == len(set(all_ids)) == 5612
    assert [len(ids(k)) for k in keys] == [2417, 324, 503, 228, 1449, 214, 477]
    assert ids("joint_train") == ids("train") + ids("df_train")
    assert ids("paired_val") == [i for i in ids("val") if i != "dish_1564159636"]
    scales = {
        k: [statistics.pstdev(float(row[f]) for row in data[k]) for f in FIELDS]
        for k in ["joint_train", "train"]
    }
    common = scales["joint_train"]
    heldout = {}
    nval = ntest = 0
    for name in (*JOINT, *SINGLE, "q_zero"):
        folder = root / "models" / name
        complete = folder / (
            "evaluated.json" if name.startswith("q_") else "completed.json"
        )
        if partial and not complete.exists():
            continue
        selected = load(complete)
        train_key = "train" if name in SINGLE else "joint_train"
        sd = scales[train_key]

        def check(site, ep, testing=False):
            nonlocal nval, ntest
            if testing:
                path = folder / "test" / (site + ".json")
                ntest += 1
            else:
                path = folder / "validation" / f"{site}_{ep:02d}.json"
                nval += 1
            entry = load(path)
            key = SOURCE.get(site, site)
            assert (entry["name"], entry["split"], entry["epoch"]) == (name, site, ep)
            assert (
                entry["sample_sha256"] == lock["files"][key]["sha256"]
                and entry["lock"] == lock_hash
            )
            assert entry["mask"] == (
                site == "df_test"
                if testing
                else site == "df_val" and name in ("q_mask", "r_mask", "q_items")
            )
            if name == "q_depth":
                assert entry["depth"] == (
                    "blank" if site.startswith(("df_", "blank")) else "measured"
                )
            errors = {}
            preds = entry["predictions"]
            for t, p in zip(data[key], preds, strict=True):
                assert p["dish_id"] == t["dish_id"]
                if all(p[k] is not None and math.isfinite(p[k]) for k in FIELDS):
                    errors[p["dish_id"]] = tuple(
                        abs(float(t[k]) - p[k]) for k in FIELDS
                    )
            m = entry["metrics"]
            assert (m["valid"], m["invalid"], m["n"]) == (
                len(errors),
                len(preds) - len(errors),
                len(preds),
            )
            mae, score = measure(errors, sd)
            for k, x in zip(FIELDS, mae, strict=True):
                compare(m[k], x)
            compare(m["score"], score)
            compare(m["joint_score"], measure(errors, common)[1])
            if testing:
                if name in MAIN and site in SITES:
                    heldout[name, site] = errors
                if name.startswith("q_") and ep:
                    assert entry["weight_hash"] == selected["sha256"]
            return score

        def select(splits, paired=False):
            sel = load(
                folder / ("paired_selection.json" if paired else "selection.json")
            )
            assert sel["splits"] == splits and sel["criterion"] == "validation_only"
            assert sel["lock"] == lock_hash
            for a, b in zip(sel["sd"], sd, strict=True):
                compare(a, b)
            candidates = []
            for ep in range(1, 16):
                candidates.append((statistics.fmean(check(s, ep) for s in splits), ep))
            value, winner = min(candidates)
            compare(sel["score"], value)
            assert sel["epoch"] == winner
            if name.startswith("q_"):
                for site in splits:
                    f = folder / "validation" / f"{site}_{winner:02d}.json"
                    assert load(f)["weight_hash"] == selected["sha256"]
            return winner

        if name == "q_zero":
            assert selected["selection"]["criterion"] == "zero_shot"
            epoch = 0
        else:
            cfg = load(folder / "config.json")
            assert cfg["training_sha256"] == lock["files"][train_key]["sha256"]
            assert cfg["batch"] == 32 and cfg["epochs"] == 15 and cfg["seed"] == 42
            assert cfg["mask"] == (name in ("q_mask", "r_mask", "q_items"))
            assert [int(r["epoch"]) for r in read(folder / "training.csv")] == list(
                range(1, 16)
            )
            splits = (
                ["val", "df_val"]
                if name in JOINT
                else ["paired_val"]
                if name == "q_depth"
                else ["val"]
            )
            epoch = select(splits)
            if name == "q_d":
                assert select(["paired_val"], True) == epoch
        for site in [*SITES, "df_raw"] + (
            ["blank1", "blank2"] if name == "q_depth" else []
        ):
            check(site, epoch, True)
        print(name, "epoch", epoch, "OK")
    summary = root / ("interim" if partial else "summary")
    metrics = read(summary / "matched.csv")
    scores = read(summary / "fair_macro.csv")
    for name, label in MAIN.items():
        overall = next(r for r in scores if r["model"] == label)
        total = 0
        values = []
        for site, site_name in SITES.items():
            keep = set.intersection(*(set(heldout[n, site]) for n in MAIN))
            total += len(keep)
            subset = {k: heldout[name, site][k] for k in sorted(keep)}
            mae, score = measure(subset, common)
            item = next(
                r for r in metrics if r["model"] == label and r["site"] == site_name
            )
            assert int(item["valid"]) == len(keep)
            for f, v in zip(FIELDS, mae, strict=True):
                compare(item[f], v)
            compare(item["score"], score)
            compare(overall[site if site != "df_test" else "cn"], score)
            values.append(score)
        assert int(overall["valid"]) == total == 1202
        compare(overall["score"], statistics.fmean(values))
        print(label, "N =", total, "SD-NMAE =", round(statistics.fmean(values), 6))
    if not partial:
        assert (nval, ntest) == (285, 54)
    print("Validated", nval, "validation files and", ntest, "test files.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without the -O flag.")
    p = argparse.ArgumentParser()
    p.add_argument(
        "root", nargs="?", type=Path, default=Path(__file__).resolve().parent
    )
    p.add_argument("--partial", action="store_true")
    opts = p.parse_args()
    verify(opts.root, opts.partial)
