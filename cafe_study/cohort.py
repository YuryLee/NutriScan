"""Frozen source definitions and CSV/JSON helpers for the equal-sized validation and test study."""

import csv
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("NUTRI_DATA", HERE.parent)).resolve()
RUN = Path(os.environ.get("NUTRI_RUN", HERE.parent / "cafe_runs")).resolve()
BASE = DATA / "NutriScan_baseline"
VLM = DATA / "NutriScan_VLM"
IMAGES = BASE / "data/nutrition5k_dataset/imagery/realsense_overhead"
FIELDS = ("calories", "mass", "protein", "carb", "fat")
SEED = 42
SIZES = dict(
    train=2595,
    val=324,
    cafe1=325,
    cafe2=114,
    cafe2_val=114,
    df_train=1663,
    df_val=238,
    df_test=239,
    joint_train=4258,
    paired_val=323,
)
ORDER = tuple(SIZES)


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(p, rows):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".csv.part")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(p)


def dump(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".json.part")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(p)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def day(d):
    return (
        datetime.fromtimestamp(int(d.split("_")[1]), ZoneInfo("America/Los_Angeles"))
        .date()
        .isoformat()
    )


def manifest(name):
    return RUN / "balanced" / "split" / (name + ".csv")


def load(name):
    p = manifest(name)
    stats = json.loads((p.parent / "lock.json").read_text())
    assert digest(p) == stats["files"][name]["sha256"], name
    rows = read(p)
    assert len(rows) == SIZES[name]
    return rows
