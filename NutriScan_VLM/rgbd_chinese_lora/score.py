"""Evaluate DFood-TJ adapters using paired meals and participant-clustered confidence intervals."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbd_chinese.score import bootstrap_participants, participant_groups
from scripts.evaluate import FIELDS, TARGETS, indexed, parse_response


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifests", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True, help="Original DFoodTJ-F-Nutr.zip")
    p.add_argument("--depth-config", type=Path, required=True, help="depth_config.json from make_depth.py")
    p.add_argument("--fingerprints", type=Path, required=True, help="Author-image source fingerprints")

    args = p.parse_args()
    pred, metadata = {}, {}
    configs = []
    for mode in ("blank", "relative"):
        root = args.runs / mode
        config = json.loads((root / "config.json").read_text())
        train = json.loads((root / "trained.json").read_text())
        with (root / "steps.jsonl").open() as stream:
            steps = [json.loads(line) for line in stream]
        assert config["mode"] == mode
        assert config["train_examples"] == train["exposures"] == steps[-1]["seen"] == 1663
        assert len(steps) == train["steps"] == steps[-1]["step"] == 104
        assert all(r["step"] == n for n, r in enumerate(steps, 1))
        assert sum(s["tokens"] for s in steps) == train["supervised_tokens"]
        assert np.isfinite([s["loss"] for s in steps]).all()
        assert train["final_adapter_sha256"] == digest(root / "adapter/adapter_model.safetensors")
        raw = indexed(row for f in sorted(root.glob("pred_*.json")) for row in json.loads(f.read_text()))
        pred[mode] = {d: parse_response(r["response"])[1] for d,r in raw.items()}
        assert len(raw) == config["test_examples"] == 656
        configs.append(config)
        metadata[mode] = {"final_adapter_sha256":train["final_adapter_sha256"], "supervised_tokens":train["supervised_tokens"],
                          "mean_assistant_cross_entropy":train["mean_loss"], "ended_with_eos":sum(x["ended_with_eos"] for x in raw.values())}
    assert {k for k in configs[0] if configs[0][k] != configs[1][k]} == {"mode"}
    assert metadata["blank"]["final_adapter_sha256"] != metadata["relative"]["final_adapter_sha256"]
    assert metadata["blank"]["supervised_tokens"] == metadata["relative"]["supervised_tokens"]
    report = {"initial_adapter_sha256": configs[0]["initial_adapter_sha256"], "train_order_sha256": configs[0]["order_sha256"],
              "train_count": configs[0]["train_examples"], "epochs": configs[0]["epochs"], "arms": metadata,
              "target_units": {"calories_kcal": "kcal", "mass_g": "g", "protein_g": "g", "carb_g":"g", "fat_g":"g"},
              "test":{}}
    depth_cfg = json.loads(args.depth_config.read_text())
    assert set(depth_cfg["manifests_sha256"]) == {configs[0]["train_manifest_sha256"], configs[0]["test_manifest_sha256"][0]}
    report["relative_depth"] = dict(model=depth_cfg["model"], weights_sha256=depth_cfg["files_sha256"]["model.safetensors"],
                                    rgb_side=depth_cfg["input_rgb_side"], per_image_percentiles=depth_cfg["output_percentiles"])
    groups = participant_groups(args.source)
    with (args.manifests / "train_dfood.csv").open(newline="") as f:
        train_ids = set(indexed(csv.DictReader(f)))
    with (args.manifests / "test_dfood_raw.csv").open(newline="") as f:
        raw_ids = set(indexed(csv.DictReader(f)))
    joint_manifest = args.manifests / "train_joint.csv"
    with joint_manifest.open(newline="") as f:
        joint_ids = set(indexed(csv.DictReader(f)))
    assert len(joint_ids) == 4258 and train_ids <= joint_ids and joint_ids.isdisjoint(raw_ids)
    with args.fingerprints.open(newline="") as f:
        pixels = {f"dfood_{int(r['source_image_number']):06d}":r["pixel_sha256"] for r in csv.DictReader(f)}
    tr_people = {groups[d] for d in train_ids}
    te_people = {groups[d] for d in raw_ids}
    assert tr_people.isdisjoint(te_people) and (len(tr_people), len(te_people)) == (81,10)
    assert train_ids.isdisjoint(raw_ids) and len(train_ids) == 1663
    assert {pixels[d] for d in train_ids}.isdisjoint({pixels[d] for d in raw_ids})
    report["split_audit"] = dict(train_participants=len(tr_people), test_participants=len(te_people),
                                 shared_participants=0, shared_dish_ids=0, shared_source_pixel_hashes=0,
                                 initial_joint_train_count=len(joint_ids), initial_joint_test_overlap=0,
                                 initial_joint_train_manifest_sha256=digest(joint_manifest))
    all_ids = set()
    per_meal = []
    for index, (cohort, n) in enumerate((("dfood_raw", 656), ("dfood_clean", 477))):
        path = args.manifests / f"test_{cohort}.csv"
        assert digest(path) == configs[0]["test_manifest_sha256"][index]
        with path.open(newline="") as f:
            truth = indexed(csv.DictReader(f))
        original = len(truth)
        assert len(truth) == n and set(truth) <= raw_ids
        all_ids.update(truth)
        common = [d for d in truth if all(arm[d] is not None for arm in pred.values())]
        clusters = [groups[d] for d in common]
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
        delta = errors["relative"] - errors["blank"]
        lo, hi = bootstrap_participants(delta, clusters)
        report["test"][cohort] = dict(original=original, paired_available=n, valid=valid, scored=len(common),
                                      scored_participants=len(set(clusters)), mae=means,
                                      relative_minus_blank={key: dict(delta=float(v), lower95=float(l), upper95=float(h))
                                                            for key,v,l,h in zip(FIELDS,delta.mean(axis=0),lo,hi)})
    assert set(pred["blank"]) == set(pred["relative"]) == all_ids
    with (args.runs / "per_meal.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_meal[0]))
        writer.writeheader()
        writer.writerows(per_meal)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["test"], indent=2), flush=True)


if __name__ == "__main__":
    main()
