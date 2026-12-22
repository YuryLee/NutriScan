"""Lookup for online predictions and user corrections, using the holdout study table."""

import hashlib
import json
import math
from runtime_paths import RUN

from cafe_study.predict_items import norm

TABLE = RUN / "joint_items/densities.json"
SHA256 = "5db5c73ac9c72b048a91f3561d60a8a2ddbab4c2678e807a75a2819bff8207dc"
FIELDS = ("calories", "mass", "protein", "carbs", "fat")


def load_table():
    content = TABLE.read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise RuntimeError("Unexpected nutrition table")
    table = json.loads(content)
    if table["fields"] != ["calories", "mass", "protein", "carb", "fat"]:
        raise RuntimeError("Unexpected columns in nutrition table")
    return table["density"], table["unknown"]


DENSITIES, TRAIN_MEAN = load_table()


def calculate(items):
    """Merge repeated names the same way as the evaluator, then sum unrounded values."""
    if not isinstance(items, list) or not 1 <= len(items) <= 128:
        raise ValueError("Invalid food list")
    merged = {}
    for pair in items:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Invalid food entry")
        name, grams = pair
        if not isinstance(name, str):
            raise ValueError("Invalid food name")
        name = norm(name)
        if (
            not name
            or len(name) > 80
            or not name.isprintable()
            or type(grams) not in (float, int)
            or not 0 < grams <= 10000
        ):
            raise ValueError("Invalid name or mass")
        merged[name] = merged.get(name, 0) + grams
        if merged[name] > 10000:
            raise ValueError("Excessive merged mass")
    dishes = []
    for name, grams in merged.items():
        density = DENSITIES.get(name)
        values = dict(
            zip(FIELDS, (grams * x for x in (density or TRAIN_MEAN)), strict=True)
        )
        dishes.append(dict(name=name, used_train_mean=density is None, **values))
    totals = {field: math.fsum(dish[field] for dish in dishes) for field in FIELDS}
    return dict(**totals, dishes=dishes, regions="items")
