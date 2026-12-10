"""Map VLM ingredient names to Nutrition5k per-gram nutrients and total a meal.

The mapping rules and aliases use the public ingredient table. Unknown foods keep
their estimated mass and use the mass-weighted nutrient density from training meals.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent.parent / "NutriScan_baseline"
METADATA = BASELINE / "data/nutrition5k_dataset/metadata/ingredients_metadata.csv"
TRAIN = BASELINE / "manifests/author_train_candidate.csv"
NUTRIENTS = {
    "calories_kcal": ("cal/g", "calories"),
    "protein_g": ("protein(g)", "protein"),
    "carb_g": ("carb(g)", "carb"),
    "fat_g": ("fat(g)", "fat"),
}
DESCRIPTORS = set("""
a an the fresh frozen cooked steam steamed boiled bake baked roasted roast grilled
sauteed stirfried stir fried pan seared sliced diced chopped shredded minced cubed
peeled skinless boneless fillet filet cut chunky halved pieces chunks strips slice
portions portion floret florets whole plain dry raw large small medium thick thin
finely lightly seasoned marinated garnish garnished prepared cutlets breastmeat
kernel kernels leaf leaves wedge wedges quartered strips sprig sprigs diced
""".split())
COMPOUND = {"and", "with", "or", "plus", "over", "in", "on"}
IRREGULAR = {"leaves": "leaf", "beef": "beef", "fries": "fry", "potatoes": "potato",
             "tomatoes": "tomato", "mangoes": "mango", "mangos": "mango",
             "peas": "pea", "asparagus": "asparagus", "couscous": "couscous",
             "hummus": "hummus", "molasses": "molasses", "bass": "bass"}


def words(text):
    ascii_text = unicodedata.normalize("NFKD", text.casefold()).encode("ascii", "ignore").decode()
    ascii_text = ascii_text.replace("&", " and ").replace("/", " or ")
    return re.findall(r"[a-z0-9]+", ascii_text)


def singular(word):
    if word in IRREGULAR:
        return IRREGULAR[word]
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    if word.endswith("s") and len(word) > 3 and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def phrase(text):
    return tuple(singular(w) for w in words(text))


class IngredientLookup:
    def __init__(self):
        self.table = {}
        self.literal = {}
        self.keys = {}
        self.ambiguous = set()
        with METADATA.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                idx = int(row["id"])
                name = row["ingr"].strip()
                density = {field: float(row[columns[0]]) for field, columns in NUTRIENTS.items()}
                if not all(math.isfinite(x) and x >= 0 for x in density.values()):
                    raise ValueError(f"Invalid density for ID {idx}")
                self.table[idx] = {"name": name, "density": density}
                if name == "deprecated":
                    continue
                self.literal[name.casefold()] = idx
                key = phrase(name)
                if key in self.keys and self.keys[key][0] != idx:
                    self.ambiguous.add(key)
                else:
                    self.keys[key] = (idx, "normalized", name)
        for key in self.ambiguous:
            del self.keys[key]
        aliases = json.loads((ROOT / "food_aliases.json").read_text())
        for category, names in aliases.items():
            for canonical, variants in names.items():
                idx = self.literal[canonical.casefold()]
                for v in variants:
                    key = phrase(v)
                    if key in self.keys:
                        if self.keys[key][0] != idx:
                            raise ValueError(f"Ambiguous alias: {v} -> {canonical}")
                        continue
                    self.keys[key] = (idx, category.removesuffix("s") if category != "proxies" else "proxy", v)
        # Users can use the original name verbatim even if a plural-normalized ID is ambiguous.
        with TRAIN.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        total_mass = math.fsum(float(row["mass"]) for row in rows)
        self.fallback_density = {
            field: math.fsum(float(row[columns[1]]) for row in rows) / total_mass
            for field, columns in NUTRIENTS.items()
        }

    def match(self, food):
        literal = self.literal.get(food.strip().casefold())
        if literal is not None:
            return literal, "exact", self.table[literal]["name"]
        key = phrase(food)
        if key in self.keys:
            return self.keys[key]
        unmodified = tuple(w for w in key if w not in DESCRIPTORS)
        if unmodified and unmodified in self.keys:
            idx, method, matched_term = self.keys[unmodified]
            return idx, f"reduced_{method}", matched_term
        # Match an intact food phrase, including declared synonyms/proxies, only
        # when all plausible longest phrases point to the same ingredient.
        if not key or any(word in COMPOUND for word in key):
            return None, "fallback", None
        for width in range(len(key) - 1, 0, -1):
            hits = [self.keys[key[i:i + width]] for i in range(len(key) - width + 1)
                    if key[i:i + width] in self.keys]
            if hits:
                if len({h[0] for h in hits}) == 1:
                    idx, method, term = hits[0]
                    return idx, f"phrase_{method}", term
                break
        return None, "fallback", None

    def meal(self, dish, response):
        status, reason, raw_items = parse(response)
        out = {"dish_id": dish, "status": status, "invalid_reason": reason,
               "totals": None, "fallback_grams": None, "items": []}
        if raw_items is None:
            return out
        totals = defaultdict(float)
        fallback_mass = 0.0
        items = []
        for item in raw_items:
            food, grams = item["food"], float(item["grams"])
            idx, method, term = self.match(food)
            if idx is None:
                density = self.fallback_density
                name = None
                fallback_mass += grams
            else:
                density = self.table[idx]["density"]
                name = self.table[idx]["name"]
            totals["mass_g"] += grams
            contribution = {field: grams * density[field] for field in NUTRIENTS}
            for field, value in contribution.items():
                totals[field] += value
            items.append({"food": food, "grams": grams, "ingredient_id": idx,
                          "ingredient_name": name, "method": method, "matched_term": term,
                          "density": density, "contribution": contribution})
        out.update(totals={field: totals[field] for field in ("mass_g", *NUTRIENTS)},
                   fallback_grams=fallback_mass, items=items)
        return out


def no_duplicate_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return obj


def parse(answer):
    if not isinstance(answer, str):
        return "invalid", "non-string response", None
    cleaned = answer.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n?\s*```", cleaned, flags=re.I | re.S)
    status = "code_fence" if fence else "strict_json"
    try:
        obj = json.loads(fence.group(1).strip() if fence else cleaned, object_pairs_hook=no_duplicate_fields)
    except ValueError:
        return "invalid", "invalid JSON object", None
    if not isinstance(obj, dict) or set(obj) != {"items"} or not isinstance(obj["items"], list):
        return "invalid", "invalid item list", None
    for item in obj["items"]:
        if (not isinstance(item, dict) or set(item) != {"food", "grams"}
                or not isinstance(item["food"], str) or not item["food"].strip()):
            return "invalid", "invalid food field or item keys", None
        grams = item["grams"]
        if isinstance(grams, bool) or not isinstance(grams, (int, float)) or not math.isfinite(grams) or grams < 0:
            return "invalid", "invalid grams", None
    return status, None, obj["items"]


def write_outputs(engine, prediction_path, out_path, expected_manifest):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with expected_manifest.open(newline="") as handle:
        expected = [row["dish_id"] for row in csv.DictReader(handle)]
    with prediction_path.open() as handle:
        records = [json.loads(line) for line in handle]
    if len(set(expected)) != len(expected) or [r["dish_id"] for r in records] != expected:
        raise ValueError("Dish IDs or ordering differ from evaluation manifest")
    totals = []
    with out_path.open("w") as handle:
        for prediction in records:
            dish = engine.meal(prediction["dish_id"], prediction["response"])
            totals.append(dish)
            handle.write(json.dumps(dish, allow_nan=False) + "\n")
    valid = [d for d in totals if d["totals"] is not None]
    items = [item for d in valid for item in d["items"]]
    matched = [item for item in items if item["ingredient_id"] is not None]
    mass = math.fsum(i["grams"] for i in items)
    mapped_mass = math.fsum(i["grams"] for i in matched)
    summary = {
        "cases": len(totals), "scoreable": len(valid),
        "statuses": dict(Counter(d["status"] for d in totals)),
        "empty_predictions": sum(not d["items"] for d in valid),
        "zero_gram_items": sum(item["grams"] == 0 for item in items),
        "dishes_with_zero_gram_items": sum(any(item["grams"] == 0 for item in d["items"]) for d in valid),
        "items": len(items), "matched_items": len(matched),
        "methods": dict(Counter(i["method"] for i in items)),
        "predicted_grams": mass, "matched_grams": mapped_mass,
        "matched_item_fraction": len(matched) / len(items) if items else None,
        "matched_gram_fraction": mapped_mass / mass if mass else None,
        "dishes_with_fallback": sum(any(i["ingredient_id"] is None for i in d["items"]) for d in valid),
        "fallback_density_per_g": engine.fallback_density,
        "sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
            {"public_table": METADATA, "fallback_train_manifest": TRAIN, "aliases": ROOT / "food_aliases.json",
             "lookup_code": Path(__file__), "raw_predictions": prediction_path}.items()
        },
    }
    out_path.with_suffix(".coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/lookup_dishes.jsonl")
    parser.add_argument("--manifest", type=Path, default=BASELINE / "manifests/author_test_candidate.csv")
    args = parser.parse_args()
    engine = IngredientLookup()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/lookup_table.json").write_text(json.dumps(engine.table, indent=2) + "\n")
    if args.raw:
        write_outputs(engine, args.raw, args.output, args.manifest)


if __name__ == "__main__":
    main()
