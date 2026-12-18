"""Joint name → grams task. Keep food truth for evaluation separate from instructions."""

import csv
import json
from predict_items import norm
from collections import defaultdict
from cohort import BASE, VLM, RUN, FIELDS, dump, load, digest

EXP = RUN / "joint_items"
TASK = EXP / "train_items.json"
MD = BASE / "data/nutrition5k_dataset/metadata"
ZH = VLM / "three_domain_study/seg_weight"
PROMPT = (
    "Identify the foods and estimate their individual edible weights from this single meal photo. "
    "Use Chinese dish names for Chinese meals and English ingredient names for other meals. "
    "Merge repeated names. Return only one JSON object mapping each food name to its grams, "
    "in descending weight order. Round to 0.1 g. Do not include totals or nutrients."
)


def vocab():
    names, table = {}, {}
    with (MD / "ingredients_metadata.csv").open(encoding="latin1") as f:
        raw = csv.reader(f)
        next(raw)
        for name, idx, c, fat, carb, pro in raw:
            key = norm(name) if norm(name) != "deprecated" else f"deprecated {idx}"
            assert key and key not in table, key
            table[key] = list(map(float, [c, 1, pro, carb, fat]))
            names["en" + idx] = key
    for i, row in json.loads((ZH / "density.json").read_text()).items():
        key = norm(row["zh"])
        assert key and key not in table, key
        table[key] = [1.0 if f == "mass" else float(row[f]) for f in FIELDS]
        names["zh" + i] = key
    return names, table


def truths(keys, testing=False):
    names, _ = vocab()
    sums = defaultdict(lambda: defaultdict(float))
    for site in [1, 2] if testing else [1]:
        for r in csv.reader(
            (MD / f"dish_metadata_cafe{site}.csv").open(encoding="latin1")
        ):
            if r[0] not in keys:
                continue
            assert r[0] not in sums
            for k, g in zip(r[6::7], r[8::7]):
                sums[r[0]][names["en" + str(int(k[5:]))]] += float(g)
    if testing:
        import io
        import openpyxl
        import zipfile

        with zipfile.ZipFile(VLM / "chinese_external/source/DFoodTJ-F-Nutr.zip") as z:
            sheet = openpyxl.load_workbook(
                io.BytesIO(z.read("DFoodTJ-F-Nutr/truth/truth_raw.xlsx")),
                read_only=True,
                data_only=True,
            )
            rows = iter(sheet.worksheets[0].values)
            fields = next(rows)
            for vals in rows:
                r = dict(zip(fields, vals))
                if r["Image ID"] is not None:
                    key = "dfood_%06d" % int(r["Image ID"])
                if key in keys and r["Food ID"] is not None:
                    sums[key][names["zh" + str(int(r["Food ID"]))]] += float(
                        r["Weight (g)"]
                    )
            sheet.close()
    else:
        df = json.loads((ZH / "train_items.json").read_text())
        assert set(df) == {k for k in keys if k.startswith("dfood_")}
        for k, items in df.items():
            for i, g in items.items():
                sums[k][names["zh" + i]] += float(g)
    assert set(sums) == set(keys), set(keys) - set(sums)
    return {
        k: {
            n: g
            for n, g in sorted(sums[k].items(), key=lambda t: (-t[1], t[0]))
            if g > 0
        }
        for k in keys
    }


def prepare():
    rows = load("joint_train")
    labels = truths([r["dish_id"] for r in rows])
    answers = {
        k: {
            n: (int(round(g, 1)) if round(g, 1).is_integer() else round(g, 1))
            for n, g in lst.items()
            if round(g, 1) > 0
        }
        for k, lst in labels.items()
    }
    assert len(answers) == 4258 and all(answers.values())
    _, table = vocab()
    avg = [
        sum(float(r[f]) for r in rows) / sum(float(r["mass"]) for r in rows)
        for f in FIELDS
    ]
    dump(TASK, dict(prompt=PROMPT, answers=answers))
    dump(
        EXP / "densities.json",
        dict(
            fields=FIELDS,
            density=table,
            unknown=avg,
            sha256=[
                digest(p)
                for p in (
                    MD / "ingredients_metadata.csv",
                    ZH / "density.json",
                    ZH / "train_items.json",
                    MD / "dish_metadata_cafe1.csv",
                )
            ],
        ),
    )
    print(
        len(answers),
        len(table),
        avg,
        list(answers.items())[0],
        list(answers.items())[-1],
    )


def cache_rgb():
    import extra_views as views

    assert not views.MASKED
    cache = EXP / "cache"
    p = cache / "joint_pixels.pt"
    expected = RUN / "balanced/joint_pixels.json"
    previous = json.loads(expected.read_text())
    if not p.is_file():
        old = views.EXT, views.AUX
        try:
            views.EXT = views.AUX = cache
            views.pixels(views.load_processor(views.BASE_MODEL), "joint")
        finally:
            views.EXT, views.AUX = old
    assert json.loads(p.with_suffix(".json").read_text()) == previous
    assert digest(p) == previous["sha256"]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Build or verify the unmasked DFood-TJ training pixels.",
    )
    args = parser.parse_args()
    prepare()
    if args.cache:
        cache_rgb()
