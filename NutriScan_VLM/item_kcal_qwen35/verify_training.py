"""Audit kcal supervision, comparable run settings and the saved LoRA tensors."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from safetensors import safe_open
import torch

from kcal_prompt import PROMPT

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=HERE / "results/lora_training")
    log = parser.parse_args().log_dir
    config = read(log / "config.json")
    audit = read(HERE / "results/training_labels.json")
    labels = HERE / "training_data.json"
    assert (
        config["instruction_data_sha256"]
        == audit["training_data_sha256"]
        == hashlib.sha256(labels.read_bytes()).hexdigest()
    )
    assert config["prompt"] == read(labels)["prompt"] == PROMPT
    controls = (
        "base_config_sha256",
        "training_manifest_sha256",
        "training_dishes",
        "seed",
        "total_steps",
        "batch_size",
        "epochs",
        "lora_r",
        "lora_alpha",
        "lora_target",
        "trainable_parameters",
        "optimizer",
        "lr",
        "precision",
        "vision_tokens",
        "enable_thinking",
        "decay",
        "schedule",
        "supervised_tokens",
    )
    for experiment in ("ingredient_qwen35", "direct_qwen35"):
        previous = read(HERE.parent / experiment / "results/lora_training/config.json")
        for key in controls:
            assert config[key] == previous[key], (experiment, key)

    completion = read(log / "completed.json")
    epochs = [read(log / f"epoch_{i}.json") for i in (1, 2)]
    counts = [epoch["dishes_seen"] for epoch in epochs]
    assert counts == [2595, 2595] and sum(counts) == completion["dish_exposures"]
    updates = [
        json.loads(line) for line in (log / "steps.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in updates] == list(range(1, 327))
    assert completion["steps"] == config["total_steps"] == len(updates)
    assert all(
        math.isfinite(row[key]) and row[key] > 0
        for row in updates
        for key in ("loss", "grad_norm")
    )
    weights = Path(completion["adapter"]) / "adapter_model.safetensors"
    total_elements = 0
    torch.set_num_threads(2)
    with safe_open(weights, framework="pt", device="cpu") as tensors:
        keys = tensors.keys()
        for key in keys:
            value = tensors.get_tensor(key)
            assert "language_model" in key and "lora_" in key
            assert torch.isfinite(value).all() and value.count_nonzero() > 0, key
            total_elements += value.numel()
    assert total_elements == config["trainable_parameters"]
    report = {
        "adapter_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "bytes": weights.stat().st_size,
        "finite_nonzero_matrices": len(keys),
        "elements": total_elements,
        "steps_checked": len(updates),
        "dishes_each_epoch": counts,
        "mean_assistant_loss_each_epoch": [
            e["mean_assistant_cross_entropy"] for e in epochs
        ],
        "matching_controls_vs_both_prior_9b_runs": list(controls),
        "training_data_sha256": config["instruction_data_sha256"],
    }
    (log / "verified.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
