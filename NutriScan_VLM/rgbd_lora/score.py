"""Calculate matched nutrition MAE for adapters trained and tested with each depth condition."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbd_qwen35.score import bootstrap_by_day
from scripts.evaluate import FIELDS, TARGETS, indexed, parse_response


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifests", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    pred, metadata = {}, {}
    configs = []
    for mode in ("blank", "measured"):
        root = args.runs / mode
        config = json.loads((root / "config.json").read_text())
        train = json.loads((root / "trained.json").read_text())
        with (root / "steps.jsonl").open() as stream:
            steps = [json.loads(line) for line in stream]
        assert config["mode"] == mode and config["empty_depth"] == ["dish_1564159636"]
        assert config["train_examples"] == train["exposures"] == steps[-1]["seen"] == 2595
        assert len(steps) == train["steps"] == steps[-1]["step"] == 163
        assert all(r["step"] == n for n, r in enumerate(steps, 1))
        assert sum(s["tokens"] for s in steps) == train["supervised_tokens"]
        assert np.isfinite([s["loss"] for s in steps]).all()
        assert train["final_adapter_sha256"] == digest(root / "adapter/adapter_model.safetensors")
        raw = indexed(row for f in sorted(root.glob("pred_*.json")) for row in json.loads(f.read_text()))
        pred[mode] = {d: parse_response(r["response"])[1] for d,r in raw.items()}
        assert len(raw) == config["test_examples"] == 876
        configs.append(config)
        metadata[mode] = {"final_adapter_sha256":train["final_adapter_sha256"], "supervised_tokens":train["supervised_tokens"],
                          "mean_assistant_cross_entropy":train["mean_loss"], "ended_with_eos":sum(x["ended_with_eos"] for x in raw.values())}
    assert {k for k in configs[0] if configs[0][k] != configs[1][k]} == {"mode"}
    assert metadata["blank"]["final_adapter_sha256"] != metadata["measured"]["final_adapter_sha256"]
    assert metadata["blank"]["supervised_tokens"] == metadata["measured"]["supervised_tokens"]
    report = {"initial_adapter_sha256": configs[0]["initial_adapter_sha256"], "train_order_sha256": configs[0]["order_sha256"],
              "train_count": configs[0]["train_examples"], "epochs": configs[0]["epochs"], "arms": metadata,
              "target_units": {"calories_kcal": "kcal", "mass_g": "g", "protein_g": "g", "carb_g":"g", "fat_g":"g"},
              "test":{}}
    all_ids = set()
    per_meal = []
    for index, (cohort, n) in enumerate((("cafe1", 648), ("cafe2", 228))):
        path = args.manifests / f"test_{cohort}.csv"
        assert digest(path) == configs[0]["test_manifest_sha256"][index]
        with path.open(newline="") as f:
            truth = indexed(csv.DictReader(f))
        original = len(truth)
        truth = {d:r for d,r in truth.items() if d not in configs[0]["empty_depth"]}
        assert len(truth) == n and all_ids.isdisjoint(truth)
        all_ids.update(truth)
        common = [d for d in truth if all(arm[d] is not None for arm in pred.values())]
        days = [datetime.fromtimestamp(int(d[5:]), ZoneInfo("America/Los_Angeles")).date() for d in common]
        y = np.array([[float(truth[d][t]) for t in TARGETS] for d in common])
        errors, means, valid = {}, {}, {}
        for mode, arm in pred.items():
            forecast = np.array([[arm[d][key] for key in FIELDS] for d in common])
            errors[mode] = np.abs(forecast - y)
            means[mode] = dict(zip(FIELDS, errors[mode].mean(axis=0)))
            valid[mode] = sum(arm[d] is not None for d in truth)
            common_set = set(common)
            for dish, labels in truth.items():
                row = dict(cohort=cohort, dish_id=dish, mode=mode, paired=dish in common_set)
                row.update({"true_" + k: labels[t] for k, t in zip(FIELDS, TARGETS)})
                row.update({"pred_" + k: arm[dish][k] if arm[dish] else "" for k in FIELDS})
                per_meal.append(row)
        delta = errors["measured"] - errors["blank"]
        lo, hi = bootstrap_by_day(delta, days)
        report["test"][cohort] = dict(original=original, paired_available=n, valid=valid, scored=len(common),
                                      capture_days=len(set(days)), mae=means,
                                      measured_minus_blank={key: dict(delta=float(v), lower95=float(l), upper95=float(h))
                                                            for key,v,l,h in zip(FIELDS,delta.mean(axis=0),lo,hi)})
    assert set(pred["blank"]) == set(pred["measured"]) == all_ids
    with (args.runs / "per_meal.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_meal[0]))
        writer.writeheader()
        writer.writerows(per_meal)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["test"], indent=2), flush=True)


if __name__ == "__main__":
    main()
