"""Independently sum each BF16 answer and score both item conditions on the same meals."""
import csv
import json
import math
from collections import Counter
from statistics import fmean, median

from inputs import BASE, FIELDS, RESULTS


def extract(raw):
    body = raw.strip()
    if body.startswith("```") and body.endswith("```"):
        body = body.partition("\n")[2][:-3].strip()
    try:
        items = json.loads(body)["items"]
        if not isinstance(items, list):
            return None, None
        if any(not isinstance(x["food"], str) or not x["food"].strip() for x in items):
            return None, None
        for item in items:
            for field in FIELDS:
                value = item[field]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    return None, None
        return len(items), {field: math.fsum(x[field] for x in items) for field in FIELDS}
    except (KeyError, TypeError, ValueError):
        return None, None


def read_rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def score(truth, predictions, eligible):
    keep = [dish for dish in truth if dish in eligible and dish in predictions]
    errors = {
        k: fmean(abs(predictions[d][k] - float(truth[d][column])) for d in keep)
        for k, column in FIELDS.items()
    } if keep else {}
    return {"eligible": len(eligible), "valid": len(keep), "mae": errors}


def main():
    result = RESULTS / "mistral_bf16"
    with (BASE / "manifests/author_test_candidate.csv").open() as handle:
        truth = {r["dish_id"]: r for r in csv.DictReader(handle)}
    official = BASE / "data/nutrition5k_dataset/dish_ids/splits/depth_test_ids.txt"
    domains = {"all649": set(truth), "foodlmm_test90": set(truth) & set(official.read_text().splitlines())}
    assert len(domains["all649"]) == 649 and len(domains["foodlmm_test90"]) == 90
    predictions, report = {}, {}
    for mode in ("vanilla_item", "rag_item"):
        path = result / f"{mode}.jsonl"
        if not path.exists():
            continue
        rows = read_rows(path)
        assert [r["dish_id"] for r in rows] == list(truth)
        initial_path = result / f"{mode}_initial.jsonl"
        if not initial_path.exists():
            initial_path = result / f"{mode}.initial.jsonl"
        initial = {r["dish_id"]: r for r in read_rows(initial_path)}
        assert list(initial) == list(truth)
        values, unresolved, counts, fixes, changed_prefixes = {}, [], [], [], []
        for row in rows:
            dish = row["dish_id"]
            assert row == json.loads((result / ("." + mode) / (dish + ".json")).read_text())
            n_items, value = extract(row["response"])
            assert value == row["prediction"], dish
            old = initial[dish]
            if "initial_response" in row:
                assert extract(row["initial_response"])[1] is None
                assert old["prediction"] is None and old["finish_reason"] == "length"
                assert old["response"] == row["initial_response"] and row["retry_token_limit"] == 2400
                fixes.append(dish)
                if not row["response"].startswith(old["response"]):
                    changed_prefixes.append(dish)
            else:
                assert old == row
            if value is None:
                unresolved.append(dish)
            else:
                values[dish] = value
                counts.append(n_items)
        predictions[mode] = values
        report[mode] = {
            "fields": list(FIELDS),
            "first_pass_valid": sum(r["prediction"] is not None for r in initial.values()),
            "first_pass_truncated": sum(r["finish_reason"] == "length" for r in initial.values()),
            "first_pass_invalid_finish_reasons": dict(Counter(
                r["finish_reason"] for r in initial.values() if r["prediction"] is None
            )),
            "n_retries": len(fixes),
            "successful_retries": sum(dish in values for dish in fixes),
            "retry_ids": fixes,
            "redecoded_answers_with_changed_prefix": changed_prefixes,
            "unresolved_after_inference": unresolved,
            "predicted_items": sum(counts),
            "median_items": median(counts) if counts else None,
            "max_items": max(counts, default=None),
            "scores": {name: score(truth, values, ids) for name, ids in domains.items()},
        }
    assert predictions
    if len(predictions) == 2:
        paired = set(predictions["vanilla_item"]) & set(predictions["rag_item"])
        report["paired"] = {}
        for name, eligible in domains.items():
            both = paired & eligible
            scores = {mode: score(truth, values, both)["mae"] for mode, values in predictions.items()}
            report["paired"][name] = {"eligible": len(eligible), "valid": len(both), "mae": scores}
    (result / "item_audit.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(json.dumps({k: v.get("scores", v) for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()
