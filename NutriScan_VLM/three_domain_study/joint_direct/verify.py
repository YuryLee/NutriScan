"""Independently verify coverage of training, final LoRA weights, and test predictions."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from safetensors import safe_open

ROOT = Path(__file__).resolve().parent
MAN = ROOT.parent / "manifests"
TRAINING = ROOT / "training"
rows = lambda path: list(csv.DictReader(path.open(newline="")))
read = lambda path: json.loads(path.read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()

train = rows(MAN / "train_joint.csv")
test = rows(MAN / "test_extended.csv")
ids = lambda data: [r["dish_id"] for r in data]
assert len(train) == len(set(ids(train))) == 4258
assert len(test) == len(set(ids(test))) == 1533
assert set(ids(train)).isdisjoint(ids(test))
training = read(TRAINING / "config.json")
assert training["training_manifest_sha256"] == sha(MAN / "train_joint.csv")
assert training["base_config_sha256"] == sha(
    ROOT.parents[1] / "ingredient_qwen35/base_model/config.json"
)
assert Counter(r["domain"] for r in train) == training["domain_counts"]
assert training["trainable_parameters"] == 43278336
assert [read(TRAINING / f"epoch_{n}.json")["seen"] for n in (1, 2)] == [4258] * 2
steps = [json.loads(l) for l in (TRAINING / "steps.jsonl").open()]
assert [s["step"] for s in steps] == list(range(1, 535))
assert [sum(s["global_batch"] for s in steps if s["epoch"] == e) for e in [1, 2]] == [
    4258,
    4258,
]
assert all(
    math.isfinite(s["loss"]) and math.isfinite(s["grad_norm"]) and s["grad_norm"] > 0
    for s in steps
)
w = ROOT / "adapter/adapter_model.safetensors"
with safe_open(str(w), framework="np") as weights:
    assert all("language_model" in k and ".lora_" in k for k in weights.keys())
    total = sum(math.prod(weights.get_slice(k).get_shape()) for k in weights.keys())
    assert total == 43278336
    assert all(weights.get_tensor(k).any() for k in weights.keys() if ".lora_B." in k)
    tensors = len(weights.keys())
complete = read(TRAINING / "completed.json")
assert complete["steps"] == len(steps) and complete["exposures"] == 8516
inference = read(ROOT / "predictions.config.json")
assert inference["prompt"] == training["prompt"]
assert inference["manifest_sha256"] == sha(MAN / "test_extended.csv")
assert inference["adapter_sha256"] == complete["adapter_sha256"] == sha(w)
assert inference["max_new_tokens"] == 192 and inference["do_sample"] is False
prediction = rows(ROOT / "predictions.csv")
assert ids(prediction) == ids(test)
fields = ("calories", "mass", "protein", "carb", "fat")
expected = read(ROOT / "metrics.json")
for domain, group in expected.items():
    available = [r for r in prediction if r["domain"] == domain]
    assert len(available) == group["attempted"]
    paired = [r for r in available if r["status"] in ("strict_json", "code_fence")]
    assert len(paired) == group["valid"]
    for key, metric in zip(
        fields, ("calories_kcal", "mass_g", "protein_g", "carb_g", "fat_g")
    ):
        value = sum(
            abs(float(r["pred_" + key]) - float(r["true_" + key])) for r in paired
        ) / len(paired)
        assert math.isclose(value, group["mae"][metric], abs_tol=1e-12)
evidence = {
    "adapter_sha256": sha(w),
    "train_count": len(train),
    "dishes_seen_per_epoch": [4258, 4258],
    "optimizer_steps": len(steps),
    "trainable_scalars": total,
    "adapter_tensors": tensors,
    "test_count": len(test),
    "validated_domains": list(expected),
    "training_manifest_sha256": training["training_manifest_sha256"],
    "evaluation_manifest_sha256": inference["manifest_sha256"],
}
(ROOT / "verified.json").write_text(json.dumps(evidence, indent=2) + "\n")
print(json.dumps(evidence))
