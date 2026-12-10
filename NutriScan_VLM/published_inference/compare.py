"""Score saved predictions against the same dish annotations; no model generation."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
VLM = HERE.parent
BASE = VLM.parent / "NutriScan_baseline"
OUT = HERE / "comparison"
FIELDS = {"calories_kcal": "calories", "mass_g": "mass", "protein_g": "protein", "carb_g": "carb", "fat_g": "fat"}
SOURCE = {
    "dietai_qwen": "dietai24/evaluation_resolved/predictions.jsonl",
    "llava7b_plain": "caloriellava/evaluation_resolved/predictions.jsonl",
    "llava13b_plain": "caloriellava/rgb13/predictions.jsonl",
    "llava13b_volume": "caloriellava/volume13/predictions.jsonl",
    "foodlmm_chat": "foodlmm/results/predictions.jsonl",
    "foodlmm_template": "foodlmm/fixed_results/predictions.jsonl",
    "mistral_ollama_vanilla_meal": "nutrivisrag/results/vanilla_meal.jsonl",
    "mistral_ollama_rag_meal": "nutrivisrag/results/rag_meal.jsonl",
    "72b_one": "twostep/results/one_step.jsonl",
    "72b_two": "twostep/results/two_step.jsonl",
}
MODES = ("vanilla_meal", "vanilla_item", "rag_meal", "rag_item")
for backbone in ("qwen35", "mistral_bf16"):
    for mode in MODES:
        SOURCE[backbone + "_" + mode] = f"nutrivisrag/results/{backbone}/{mode}.jsonl"


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def snapshot(provisional=False):
    truth = {r["dish_id"]: {k: float(r[v]) for k, v in FIELDS.items()}
             for r in csv_rows(BASE / "manifests/author_test_candidate.csv")}
    assert len(truth) == 649
    author_train, author_test = [set(json.loads((HERE / f"foodlmm/author_{phase}_ids.json").read_text()))
                                for phase in ("train", "test")]
    clean = set(truth) & author_test
    assert len(clean) == 90 and len(set(truth) & author_train) == 559 and not author_train & clean
    predictions = defaultdict(dict)
    for task in ("direct_qwen35", "item_kcal_qwen35"):
        for r in csv_rows(VLM / task / "results/scored_predictions.csv"):
            model = r["model"]
            if task == "item_kcal_qwen35" and model not in {"item_9b_lora", "item_9b_zero_shot", "gram_9b_zero_shot"}:
                continue
            d = r["dish_id"]
            p = {}
            for k in FIELDS:
                if r.get("true_" + k):
                    assert math.isclose(float(r["true_" + k]), truth[d][k], abs_tol=0.0001)
                if r.get("pred_" + k) and math.isfinite(v := float(r["pred_" + k])):
                    p[k] = v
            assert d not in predictions[model]
            predictions[model][d] = p
    for r in csv_rows(VLM / "ingredient_qwen35/results/experiment_predictions.csv"):
        model = {"zero_shot": "direct_3b_zero", "ingredient_3b_zero_shot": "ingredient_3b_zero",
                 "ingredient_9b_zero_shot": "gram_9b_zero_shot"}.get(r["model"])
        if model:
            predictions[model][r["dish_id"]] = {k: float(r["pred_"+k]) for k in FIELDS
                if r.get("pred_"+k) and math.isfinite(float(r["pred_"+k]))}
    sources = dict(SOURCE)
    sources["nomic_knn"] = "nutrivisrag/results/retrieval_only.jsonl"
    for mode in MODES:
        f = f"nutrivisrag/results/{mode}.jsonl"
        if (HERE / f).exists():
            sources["mistral_ollama_" + mode] = f
    for model, rel in sources.items():
        path = HERE / rel
        if provisional and not path.is_file():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        result = {}
        for r in rows:
            d = r["dish_id"]
            assert d in truth and d not in result, (rel, d)
            p = r.get("prediction", r.get("predictions")) or {}
            result[d] = {k: float(v) for k, v in p.items() if k in FIELDS and v is not None and math.isfinite(float(v))}
        assert result.keys() == truth.keys(), (rel, len(result))
        predictions[model] = result
    return truth, clean, predictions


def score_group(truth, predictions, ids, name):
    rows = []
    for model, values in predictions.items():
        row = {"group": name, "model": model, "group_n": len(ids)}
        for k in FIELDS:
            data = [(values[d][k], truth[d][k]) for d in ids if k in values.get(d, {})]
            errors = [p - t for p, t in data]
            row[k + "_n"] = len(data)
            row[k + "_mae"] = fmean(map(abs, errors)) if errors else None
            if k == "calories_kcal":
                row["kcal_signed_bias"] = fmean(errors) if errors else None
                row["kcal_median_abs_error"] = median(map(abs, errors)) if errors else None
                row["kcal_wape_pct"] = 100*sum(map(abs,errors))/sum(t for p,t in data) if errors else None
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--provisional", action="store_true", help="Score only finished methods")
    args = ap.parse_args()
    truth, clean, predictions = snapshot(args.provisional)
    OUT.mkdir(exist_ok=True)
    all_ids = list(truth)
    clean_ids = [d for d in all_ids if d in clean]
    paired = [d for d in all_ids if all("calories_kcal" in values.get(d, {}) for values in predictions.values())]
    groups = [("all649", all_ids), ("foodlmm_test90", clean_ids), ("paired_all", paired),
              ("paired_foodlmm_test90", [d for d in paired if d in clean])]
    summary = [r for name, ids in groups for r in score_group(truth, predictions, ids, name)]
    strict = {}
    for name, filename in {
        "mistral_ollama_rag_meal_strict": "nutrivisrag/results/ollama_official90/rag_meal.jsonl",
        "qwen35_rag_item_strict": "nutrivisrag/results/qwen35_official90/rag_item.jsonl",
        "qwen35_rag_meal_strict": "nutrivisrag/results/qwen35_official90/rag_meal.jsonl",
        "nomic_knn_strict": "nutrivisrag/results/retrieval_only_official90.jsonl",
    }.items():
        path = HERE / filename
        if path.is_file():
            entries = [json.loads(line) for line in path.read_text().splitlines()]
            pp = {r["dish_id"]: r["prediction"] or {} for r in entries}
            assert len(entries) == 90 and pp.keys() == clean
            strict[name] = pp
    summary.extend(score_group(truth, strict, clean_ids, "official_reference_pool_90"))
    write_table(OUT / "metrics.csv", summary)
    pairs = []
    conditions = [("foodlmm_chat","foodlmm_template"), ("72b_one", "72b_two"), ("llava13b_plain","llava13b_volume"), ("direct_9b_lora","ingredient_9b_lora"),
                  ("direct_9b_lora","item_9b_lora"), ("direct_9b_lora","foodlmm_template"),
                  ("direct_9b_lora","qwen35_rag_item")]
    for bb in ("qwen35","mistral_bf16","mistral_ollama"):
        for mode in ("meal","item"):
            conditions.append((bb + "_vanilla_" + mode, bb + "_rag_" + mode))
    for a,b in conditions:
        if a not in predictions or b not in predictions:
            continue
        for title, selection in groups[:2]:
            for metric in FIELDS:
                delta = []
                for d in selection:
                    p1,p2 = predictions[a][d].get(metric),predictions[b][d].get(metric)
                    if p1 is not None and p2 is not None:
                        y = truth[d][metric]
                        delta.append((abs(p1-y),abs(p2-y)))
                if delta:
                    pairs.append({"group":title,"first":a,"second":b,"metric":metric,"paired_n":len(delta),
                                  "first_mae":fmean(i for i,j in delta),"second_mae":fmean(j for i,j in delta),
                                  "second_minus_first_mae":fmean(j-i for i,j in delta),
                                  "second_closer":sum(j<i for i,j in delta),"ties":sum(j==i for i,j in delta)})
    write_table(OUT / "paired_contrasts.csv", pairs)
    rows = []
    for d in all_ids:
        available = {**predictions, **strict} if d in clean else predictions
        for model, by_id in available.items():
            row = {"dish_id": d, "model": model, "foodlmm_author_split": "test" if d in clean else "train"}
            for k in FIELDS:
                row["true_" + k] = truth[d][k]
                row["pred_" + k] = by_id[d].get(k)
            rows.append(row)
    write_table(OUT / "per_meal.csv", rows)
    (OUT / "subsets.json").write_text(json.dumps(dict(groups), indent=2))
    for r in summary:
        if r["group"] == "all649":
            print(r["model"], r["calories_kcal_n"], round(r["calories_kcal_mae"] or 0, 2))


if __name__ == "__main__":
    main()
