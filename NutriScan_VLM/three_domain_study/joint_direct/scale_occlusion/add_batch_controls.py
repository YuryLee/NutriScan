"""Keep the same 21 experimental cases, padding each batch to the main evaluation width."""

import csv
from pathlib import Path
from prepare import HERE, RGB

extra = HERE / "batch24"
extra.mkdir(exist_ok=True)
with (HERE / "conditions.csv").open(newline="") as f:
    original = list(csv.DictReader(f))
rows = []
for cond in ("original", "screen", "background"):
    samples = [r for r in original if r["condition"] == cond]
    assert len(samples) == 21
    rows.extend(samples)
    for sample in samples[:3]:
        original_name = sample["dish_id"]
        alias = original_name + "__pad"
        dest = RGB / alias
        if not dest.exists():
            dest.symlink_to((RGB / original_name).resolve(), target_is_directory=True)
        rows.append(dict(sample, dish_id=alias))
with (extra / "conditions.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
