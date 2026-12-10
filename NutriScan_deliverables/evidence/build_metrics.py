"""Rebuild the paired report tables with Python's standard library."""
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
VLM = ROOT / "NutriScan_VLM"
sys.path.insert(0, str(VLM))
from scripts.evaluate import FIELDS, TARGETS, read_truth, read_vlm

DIRECT = ("resnet50", "direct3b_zero", "direct3b", "direct9b_zero", "direct9b")
EIGHT = ("resnet50", "direct3b", "direct9b_zero", "direct9b", "grams9b_zero",
         "grams9b", "itemkcal9b", "foodlmm")
ALIASES = dict(zip(
    ("released_resnet50", "direct_3b_zero", "direct_3b_lora", "direct_9b_lora",
     "gram_9b_zero_shot", "ingredient_9b_lora", "item_9b_lora", "foodlmm_template"),
    ("resnet50", "direct3b_zero", "direct3b", "direct9b", "grams9b_zero",
     "grams9b", "itemkcal9b", "foodlmm"),
))


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def read_csv_predictions(path, fields, aliases, condition=lambda row: True):
    truths, predictions = {}, defaultdict(dict)
    for row in records(path):
        model = aliases.get(row["model"])
        if model is None or not condition(row):
            continue
        dish = row["dish_id"]
        truth = tuple(float(row["true_" + field]) for field in fields)
        assert truths.setdefault(dish, truth) == truth
        pred = tuple(float(row["pred_" + field]) if row["pred_" + field] else None
                     for field in fields)
        assert all(value is None or math.isfinite(value) for value in pred)
        assert dish not in predictions[model]
        predictions[model][dish] = pred
    assert all(lookup.keys() == truths.keys() for lookup in predictions.values())
    return truths, predictions


def restrict(cohort, selected):
    truths, predictions = cohort
    lookup = {dish: truths[dish] for dish in selected}
    models = {model: {dish: values[dish] for dish in selected}
              for model, values in predictions.items()}
    return lookup, models


def summarize(name, scope, subset, truths, predictions, models):
    for model in models:
        values = predictions[model]
        failures = sum(pred[0] is None for pred in values.values())
        ids = sorted(dish for dish in subset if values[dish][0] is not None)
        row = {"cohort": name, "scope": scope, "model": model, "attempted": len(truths),
               "valid_kcal": len(truths)-failures, "invalid_kcal": failures,
               "invalid_kcal_pct": 100*failures/len(truths), "scored_kcal": len(ids)}
        for index, field in enumerate(FIELDS):
            available = [dish for dish in ids if values[dish][index] is not None]
            row[field + "_n"] = len(available)
            row[field + "_mae"] = (
                statistics.mean(abs(values[dish][index] - truths[dish][index]) for dish in available)
                if available else None)
        yield row


manifest = ROOT / "NutriScan_baseline/manifests/author_test_candidate.csv"
official = read_truth(manifest)
main_truth, main_pred = read_csv_predictions(
    VLM / "published_inference/comparison/per_meal.csv", FIELDS, ALIASES)
assert main_truth.keys() == official.keys()
assert all(main_truth[d] == tuple(official[d][key] for key in FIELDS) for d in official)
configs = [json.loads((VLM / f"direct_qwen35/results/direct_{mode}_raw.config.json").read_text())
           for mode in ("zeroshot", "lora")]
assert configs[0]["adapter"] is None and configs[1]["adapter_sha256"]
different = sorted(key for key in configs[0] if configs[0][key] != configs[1][key])
assert set(different) == {"adapter", "adapter_sha256", "replicas", "device_types"}
raws = {
    "direct3b_zero": VLM / "results/zero_shot_predictions.jsonl",
    "direct3b": VLM / "results/lora_predictions.jsonl",
    "direct9b_zero": VLM / "direct_qwen35/results/direct_zeroshot_raw.jsonl",
    "direct9b": VLM / "direct_qwen35/results/direct_lora_raw.jsonl",
}
formats = {}
invalid = {}
for model, path in raws.items():
    original = read_vlm(path, official)
    formats[model] = dict(Counter(status for status, _ in original.values()))
    invalid[model] = {dish: status for dish, (status, values) in original.items() if values is None}
    parsed = {dish: tuple(values[key] for key in FIELDS) if values else (None,)*5
              for dish, (_, values) in original.items()}
    if model in main_pred:
        assert main_pred[model] == parsed
    main_pred[model] = parsed
same = {model: model for model in EIGHT}
external = read_csv_predictions(VLM / "external_holdout/per_meal.csv",
    TARGETS, same, lambda row: row["cafe"] == "cafe2")
dfood = read_csv_predictions(VLM / "chinese_external/per_portion.csv", TARGETS, same)
groups = {r["dish_id"]: int(r["source_image_number"])
          for r in records(VLM / "chinese_external/groups.csv")}
assert groups.keys() == dfood[0].keys()
dfood_tail = restrict(dfood, sorted(k for k, n in groups.items() if 2625 <= n <= 3280))
cohorts = {"nutrition5k_reference": (main_truth, main_pred), "nutrition5k_cafe2": external,
           "dfood_all_cleaned": dfood, "dfood_author_test_cleaned": dfood_tail}
assert [len(c[0]) for c in cohorts.values()] == [649, 228, 2176, 477]
rows, coverage = [], {}
for name, (truth, preds) in cohorts.items():
    all_ids = set(truth)
    scopes = {"available": tuple(preds), "common8": EIGHT}
    if name == "nutrition5k_reference":
        scopes.update({"common5_direct": DIRECT, "common3_original": DIRECT[:3]})
    coverage[name] = {}
    for scope, models in scopes.items():
        chosen = all_ids if scope == "available" else {
            dish for dish in all_ids if all(preds[model][dish][0] is not None for model in models)}
        coverage[name][scope] = len(chosen)
        rows.extend(summarize(name, scope, chosen, truth, preds, models))
assert [coverage[c]["common8"] for c in list(cohorts)[1:]] == [226,2155,471]
assert coverage["nutrition5k_reference"]["common5_direct"] == 646
with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as fp:
    writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
changes = []
for name, scope, method, z, ft in (
        ("nutrition5k_reference", "common5_direct", "direct3b", "direct3b_zero", "direct3b"),
        ("nutrition5k_reference", "common5_direct", "direct9b", "direct9b_zero", "direct9b"),
        *((cohort, "common8", method, zero, lora) for cohort in cohorts
          for method, zero, lora in (("direct9b", "direct9b_zero", "direct9b"),
                                     ("grams9b", "grams9b_zero", "grams9b")))):
    paired = {row["model"]: row for row in rows if row["cohort"] == name and row["scope"] == scope}
    for field in FIELDS:
        before, after = paired[z][field+"_mae"], paired[ft][field+"_mae"]
        changes.append({"cohort": name, "scope": scope, "scored_n": paired[z][field+"_n"],
                        "method": method, "quantity": field, "zero_mae": before,
                        "lora_mae": after, "relative_reduction_pct": 100*(before-after)/before})
with (OUT / "improvement.csv").open("w", newline="", encoding="utf-8-sig") as fp:
    writer = csv.DictWriter(fp, fieldnames=list(changes[0]))
    writer.writeheader()
    writer.writerows(changes)
audit = {
    "field_order": list(FIELDS), "reference_raw_sources": {m: str(p.relative_to(ROOT)) for m,p in raws.items()},
    "9b_config_fields_that_differ": different, "reference_manifest_sha256": configs[0]["manifest_sha256"],
    "9b_prompt": configs[0]["prompt"], "reference_vlm_parser_formats": formats,
    "reference_vlm_invalid_ids": invalid,
    "resnet_any_negative_output_meals_kept": sum(any(v < 0 for v in t) for t in main_pred["resnet50"].values()),
    "coverage": coverage, "validity_for_direct_methods": "Single JSON object plus at most one Markdown code fence; exact five unique fields and numeric finite values. Strict raw-format counts tracked separately.",
    "external_scope": "common8 uses shared valid calories. Per-item kcal emits energy only; missing outcomes stay blank; scored counts are per field.",
    "source_counts": {"DFood-TJ original nutrient images": 3280, "author order training":2624,
        "author order test":656, "cleaned unique portions across full external set":2176,
        "representatives within author test source numbers 2625–3280":477, "common8 among these":471},
    "cohort_interpretation": "Nutrition5k reference is the course baseline repository's reconstructed author split (not the official dataset test). Cafe2 is new group-disjoint task data for the known course training set. DFood author classification refers to original ordered source images, not a patient-disjoint design. Subsets are not additive. FoodLMM Nutrition5k reference overlaps its public training list (559/649).",
    "metric": "MAE=mean(abs(prediction-truth)), raw kcal or grams; no imputation for invalid output.",
    "relative_reduction_pct": "100*(MAE_zero-MAE_LoRA)/MAE_zero on identical meals (negative means increased error).",
    "normalized_mae_if_reported": "100*MAE/mean(ground-truth) on identical rows for positive mean; differs from mean individual percentage error.",
}
(OUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2)+"\n")
