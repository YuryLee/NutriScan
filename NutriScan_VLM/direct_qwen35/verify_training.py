"""Check the saved direct adapter, training coverage and matched controls."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from safetensors import safe_open
import torch

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=HERE / "results/lora_training")
    args = parser.parse_args()
    log = args.log_dir
    config = read(log / "config.json")
    previous = read(HERE.parent / "results/lora_training/config.json")
    ingredient = read(
        HERE.parent / "ingredient_qwen35/results/lora_training/config.json"
    )
    matched_direct_3b = {
        k: config[k] == previous[k]
        for k in (
            "seed",
            "prompt",
            "training_manifest_sha256",
            "training_target_decimals",
            "epochs",
            "total_steps",
        )
    }
    matched_direct_3b["batch_size"] = config["batch_size"] == previous["global_batch"]
    # The older direct regression run records its five target fields explicitly.
    matched_direct_3b["direct_targets"] = config[
        "instruction_data_sha256"
    ] is None and (
        previous["fields"]
        == ["calories_kcal", "mass_g", "protein_g", "carb_g", "fat_g"]
    )
    matched_ingredient_9b = {
        k: config[k] == ingredient[k]
        for k in (
            "base_config_sha256",
            "seed",
            "training_manifest_sha256",
            "batch_size",
            "epochs",
            "optimizer",
            "lr",
            "lora_target",
            "lora_r",
            "lora_alpha",
            "trainable_parameters",
            "precision",
            "vision_tokens",
            "enable_thinking",
        )
    }
    assert all(matched_direct_3b.values()) and all(matched_ingredient_9b.values())
    completed = read(log / "completed.json")
    steps = [json.loads(s) for s in (log / "steps.jsonl").read_text().splitlines()]
    assert [s["step"] for s in steps] == list(range(1, completed["steps"] + 1))
    assert all(
        math.isfinite(s[k]) and s[k] > 0 for s in steps for k in ("loss", "grad_norm")
    )
    epochs = [read(log / f"epoch_{epoch}.json") for epoch in (1, 2)]
    assert all(x["dishes_seen"] == config["training_dishes"] == 2595 for x in epochs)
    assert completed["dish_exposures"] == sum(x["dishes_seen"] for x in epochs)
    assert epochs[-1]["last_step"] == config["total_steps"] == 326
    path = Path(completed["adapter"]) / "adapter_model.safetensors"
    torch.set_num_threads(2)
    with safe_open(path, framework="pt", device="cpu") as weights:
        names = weights.keys()
        numel = 0
        for name in names:
            weight = weights.get_tensor(name)
            assert "language_model" in name and "lora_" in name
            assert torch.isfinite(weight).all() and weight.count_nonzero() > 0, name
            numel += weight.numel()
    assert numel == config["trainable_parameters"]
    report = dict(
        adapter_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        bytes=path.stat().st_size,
        finite_nonzero_matrices=len(names),
        elements=numel,
        steps_checked=len(steps),
        dishes_each_epoch=[x["dishes_seen"] for x in epochs],
        mean_assistant_loss_each_epoch=[
            x["mean_assistant_cross_entropy"] for x in epochs
        ],
        matched_direct_3b=matched_direct_3b,
        matched_ingredient_9b=matched_ingredient_9b,
    )
    (log / "verified.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
