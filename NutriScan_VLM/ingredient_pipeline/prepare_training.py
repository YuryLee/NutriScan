"""Build food and portion supervision for the author training split only."""

import csv
import json
from pathlib import Path

from ingredient_prompt import PROMPT


PROJECT = Path(__file__).resolve().parent
BASELINE = PROJECT.parents[1] / "NutriScan_baseline"


def main():
    manifest = BASELINE / "manifests/author_train_candidate.csv"
    metadata = BASELINE / "data/nutrition5k_dataset/metadata"
    with manifest.open(newline="") as file:
        allowed = {row["dish_id"] for row in csv.DictReader(file)}
    with (metadata / "ingredients_metadata.csv").open(
        encoding="latin-1", newline=""
    ) as file:
        names = {int(row["id"]): row["ingr"].strip() for row in csv.DictReader(file)}

    answers = {}
    trace_items = 0
    for path in sorted(metadata.glob("dish_metadata_cafe*.csv")):
        with path.open(encoding="latin-1", newline="") as file:
            for row in csv.reader(file):
                dish = row[0]
                if dish not in allowed:
                    continue
                if dish in answers or (len(row) - 6) % 7:
                    raise ValueError(f"Malformed or duplicate training record: {dish}")
                portions = {}
                for pos in range(6, len(row), 7):
                    name = names[int(row[pos].removeprefix("ingr_"))]
                    portions[name] = portions.get(name, 0.0) + float(row[pos + 2])
                items = []
                for name, mass in sorted(
                    portions.items(), key=lambda pair: (-pair[1], pair[0])
                ):
                    grams = round(mass, 1)
                    if grams == 0:
                        trace_items += 1
                        continue
                    if grams < 0:
                        raise ValueError(f"Negative portion: {dish} {name}")
                    items.append({"food": name, "grams": grams})
                answers[dish] = {"items": items}

    if set(answers) != allowed:
        raise ValueError("Training supervision does not cover the training split")
    output = PROJECT / "training_data.json"
    output.write_text(
        json.dumps({"prompt": PROMPT, "answers": answers}, ensure_ascii=False)
    )
    print(
        f"Saved {len(answers)} dishes, omitted {trace_items} portions rounding to 0.0 g"
    )


if __name__ == "__main__":
    main()
