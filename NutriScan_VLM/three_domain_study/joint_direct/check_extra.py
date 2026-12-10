"""Check the two independent supplements cover only the original 179 extra images."""

import csv, hashlib, json
from pathlib import Path
from collections import Counter
import sys

HERE = Path(__file__).resolve().parent
VLM = HERE.parents[1]
sys.path.insert(0, str(VLM / "scripts"))
from evaluate import parse_response

manifest = HERE.parent / "manifests/test_dfood_extra.csv"
with manifest.open(newline="") as f:
    ids = [r["dish_id"] for r in csv.DictReader(f)]
assert len(ids) == len(set(ids)) == 179
report = {}
for fname, historical, adapter in [
    ("extra_zeroshot", VLM / "chinese_external/direct9b_zero/raw.config.json", None),
    (
        "extra_nutrition_lora",
        VLM / "chinese_external/direct9b/direct_lora_raw.config.json",
        VLM / "direct_qwen35/adapters/nutrition_lora",
    ),
]:
    config = json.loads((HERE / (fname + ".config.json")).read_text())
    earlier = json.loads(historical.read_text())
    for field in (
        "config_sha256",
        "weight_index_sha256",
        "adapter_sha256",
        "prompt",
        "rendered_chat",
        "processed_height_width",
        "image_grid_thw",
        "vision_tokens",
        "max_new_tokens",
        "do_sample",
        "num_beams",
        "precision",
    ):
        assert earlier[field] == config[field], (fname, field)
    assert (
        config["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    )
    assert config["adapter"] == (None if adapter is None else str(adapter))
    raw = HERE / (fname + ".jsonl")
    answers = [json.loads(line) for line in raw.open()]
    assert [r["dish_id"] for r in answers] == ids
    report[fname] = dict(
        count=len(ids),
        formats=Counter(parse_response(r["response"])[0] for r in answers),
        raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
    )
target = HERE / "extra_verified.json"
if target.exists():
    assert json.loads(target.read_text()) == report
else:
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(target)
print(json.dumps(report))
