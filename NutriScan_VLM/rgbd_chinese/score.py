"""Score three input conditions on identical DFood-TJ meals and resample whole participants."""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import PROMPT
from rgbd_qwen35.score import bootstrap_by_day, write_csv
from scripts.evaluate import FIELDS, TARGETS, indexed, parse_response


def participant_groups(zip_path):
    """Return opaque local group labels; individual IDs are never written into summaries."""
    with ZipFile(zip_path) as archive:
        workbook = archive.read("DFoodTJ-F-Nutr/truth/truth_raw.xlsx")
    with ZipFile(io.BytesIO(workbook)) as sheets:
        strings = ["".join(n.text or "" for n in element.iterfind(".//{*}t"))
                   for element in ET.fromstring(sheets.read("xl/sharedStrings.xml"))]
        assert strings[:2] == ["Image ID", "Patient ID"]
        rows = ET.fromstring(sheets.read("xl/worksheets/sheet1.xml")).find("{*}sheetData")
    groups, labels = {}, {}
    for row in list(rows)[1:]:
        values = {}
        for cell in row:
            column = cell.get("r").rstrip("0123456789")
            value = cell.findtext("{*}v")
            if column in ("A", "B") and value is not None:
                values[column] = strings[int(value)] if cell.get("t") == "s" else value
        if "A" not in values:
            continue
        number = int(values["A"])
        dish = f"dfood_{number:06d}"
        if dish in groups or not values.get("B"):
            raise ValueError("Invalid image or participant field in Nutrition workbook")
        patient = values["B"]
        groups[dish] = labels.setdefault(patient, f"p{len(labels) + 1}")
    if len(groups) != 3280:
        raise ValueError("Expected 3,280 DFood-TJ image identifiers")
    return groups


def bootstrap_participants(differences, groups):
    # The shared routine resamples cluster IDs and weights the result by image count.
    return bootstrap_by_day(np.asarray(differences), groups)


def read_condition(root, mode, ids):
    logits = {}
    for path in sorted(root.glob(f"{mode}_*.json")):
        for r in json.loads(path.read_text()):
            if r["dish_id"] in logits:
                raise ValueError(f"Repeated dish in {path}")
            logits[r["dish_id"]] = parse_response(r["response"])[1]
    if set(logits) != ids:
        raise ValueError(f"Incomplete {mode} run in {root}")
    return logits


def read_single(paths, ids, settings):
    outputs = {}
    for path in paths:
        cfg = json.loads(path.with_suffix(".config.json").read_text())
        for k in ("config_sha256", "weight_index_sha256", "adapter_sha256", "image_size",
                  "do_sample", "num_beams", "precision", "attention", "max_new_tokens", "batch_size"):
            assert cfg[k] == settings[k], (path, k)
        assert cfg["prompt"] == PROMPT and cfg["vision_tokens"] == 100
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                dish = row["dish_id"]
                if dish in ids:
                    assert dish not in outputs
                    outputs[dish] = parse_response(row["response"])[1]
    assert set(outputs) == ids
    return outputs


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--vlm", type=Path, required=True, help="Data and historical RGB runs root")
    cmd.add_argument("--runs", type=Path, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    args = cmd.parse_args()
    study = args.vlm / "three_domain_study"
    manifests = study / "manifests"
    cohorts = {}
    for view, expected in (("raw", 656), ("clean", 477)):
        with (manifests / f"test_dfood_{view}.csv").open(newline="") as stream:
            cohorts[view] = indexed(csv.DictReader(stream))
        assert len(cohorts[view]) == expected
    assert cohorts["clean"].keys() <= cohorts["raw"].keys()
    img_ids = set(cohorts["raw"])
    single_sources = {
        "zero": [args.vlm / "chinese_external/direct9b_zero/raw.jsonl", study / "joint_direct/extra_zeroshot.jsonl"],
        "joint": [study / "joint_direct/predictions.jsonl"],
    }
    cfgs = {}
    outputs = {}
    for name, sources in single_sources.items():
        root = args.runs / name
        cfg = json.loads((root / "run.json").read_text())
        assert cfg["manifest_sha256"] == sha256((manifests / "test_dfood_raw.csv").read_bytes()).hexdigest()
        assert (cfg["adapter_sha256"] is None) == (name == "zero")
        cfgs[name] = cfg
        outputs[name] = {"rgb": read_single(sources, img_ids, cfg),
                         **{m: read_condition(root, m, img_ids) for m in ("blank", "relative")}}
    assert all(cfgs["zero"][key] == cfgs["joint"][key] for key in cfgs["zero"] if key != "adapter_sha256")
    cluster = participant_groups(args.vlm / "chinese_external/source/DFoodTJ-F-Nutr.zip")
    scores, contrasts, meal_rows = [], [], []
    for view, truth in cohorts.items():
        assert all(float(row[t]) == float(cohorts["raw"][d][t]) for d,row in truth.items() for t in TARGETS)
        conditions = [v for methods in outputs.values() for v in methods.values()]
        six = [d for d in truth if all(arm[d] is not None for arm in conditions)]
        for name, methods in outputs.items():
            three = [d for d in truth if all(arm[d] is not None for arm in methods.values())]
            for scope, kept in (("six_common", six), ("within_model", three)):
                y = np.array([[float(truth[d][t]) for t in TARGETS] for d in kept])
                groups = [cluster[d] for d in kept]
                errors = {}
                for mode, pred in methods.items():
                    forecasts = np.array([[pred[d][k] for k in FIELDS] for d in kept])
                    errors[mode] = np.abs(forecasts - y)
                    scores.append(dict(cohort=view, scope=scope, model=name, mode=mode, attempted=len(truth),
                                       valid=sum(pred[d] is not None for d in truth), scored=len(kept),
                                       participants=len(set(groups)),
                                       **dict(zip([f + "_mae" for f in FIELDS], errors[mode].mean(axis=0)))))
                for ref in ("rgb", "blank"):
                    delta = errors["relative"] - errors[ref]
                    lo, hi = bootstrap_participants(delta, groups)
                    for k, effect, a, b in zip(FIELDS, delta.mean(axis=0), lo, hi):
                        contrasts.append(dict(cohort=view, scope=scope, model=name, contrast=f"relative_minus_{ref}",
                                              field=k, scored=len(kept), participants=len(set(groups)),
                                              delta_mae=effect, lower95=a, upper95=b))
            for d in truth:
                for mode, pred in methods.items():
                    meal_rows.append(dict(cohort=view, dish_id=d, model=name, mode=mode, six_common=d in six,
                                          **dict(zip(("true_" + f for f in FIELDS), (truth[d][t] for t in TARGETS))),
                                          **{"pred_" + f: pred[d][f] if pred[d] else "" for f in FIELDS}))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "metrics.csv", scores)
    write_csv(args.out / "paired_effects.csv", contrasts)
    write_csv(args.runs / "per_meal.csv", meal_rows)


if __name__ == "__main__":
    main()
