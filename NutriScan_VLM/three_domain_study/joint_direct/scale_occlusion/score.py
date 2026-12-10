"""Validate exact interventions and score pairwise raw outputs in each image condition."""

from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys
from PIL import Image, ImageChops, ImageOps
from prepare import RGB, COLOUR

HERE = Path(__file__).resolve().parent
JOINT = HERE.parent
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
from evaluate import parse_response, FIELDS, TARGETS


def csvrows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    output = HERE / "batch24" if sys.argv[1:] == ["batch24"] else HERE
    coords = {r["dish_id"]: r for r in csvrows(HERE / "mask_coordinates.csv")}
    originals = {r["dish_id"]: r for r in csvrows(JOINT / "predictions.csv")}
    base_raw = {
        r["dish_id"]: r["response"]
        for line in (JOINT / "predictions.jsonl").open()
        for r in [json.loads(line)]
    }
    test = csvrows(output / "conditions.csv")
    answers = [json.loads(line) for line in (output / "predictions.jsonl").open()]
    assert len(coords) == 21 and len(answers) == len(test)
    assert [r["dish_id"] for r in answers] == [r["dish_id"] for r in test]
    prev = json.loads((JOINT / "predictions.config.json").read_text())
    now = json.loads((output / "predictions.config.json").read_text())
    for key in (
        "adapter_sha256",
        "prompt",
        "rendered_chat",
        "do_sample",
        "num_beams",
        "max_new_tokens",
        "precision",
        "processor_protocol_sha256",
        "prepare_image_source_sha256",
        "processed_height_width",
        "vision_tokens",
    ):
        assert prev[key] == now[key], key
    seen = {}
    for sample, answer in zip(test, answers):
        if sample["dish_id"].endswith("__pad"):
            continue
        dish, cond = sample["source_id"], sample["condition"]
        original = originals[dish]
        status, values = parse_response(answer["response"])
        record = {"dish_id": dish, "condition": cond, "parse_status": status}
        for key, field in zip(TARGETS, FIELDS):
            record["true_" + key] = float(original["true_" + key])
            record["pred_" + key] = values[field] if values is not None else None
        record["equals_cached_raw"] = (
            answer["response"] == base_raw[dish] if cond == "original" else None
        )
        seen.setdefault(dish, {})[cond] = record
    for dish, r in coords.items():
        img = ImageOps.exif_transpose(
            Image.open(RGB / (dish + "__original") / "rgb.png")
        ).convert("RGB")
        area = []
        for cond, tag in [("screen", "screen"), ("background", "control")]:
            box = tuple(int(r[tag + "_" + key]) for key in ["x1", "y1", "x2", "y2"])
            intended = img.copy()
            intended.paste(COLOUR, box)
            actual = Image.open(RGB / (dish + "__" + cond) / "rgb.png").convert("RGB")
            assert (
                actual.size == img.size
                and ImageChops.difference(actual, intended).getbbox() is None
            )
            area.append((box[2] - box[0]) * (box[3] - box[1]))
        assert area[0] == area[1]
    rows = [
        seen[dish][cond]
        for dish in sorted(coords)
        for cond in ["original", "screen", "background"]
    ]
    with (output / "paired_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    stats = {}
    for cond in ["original", "screen", "background"]:
        valid = [
            r for r in rows if r["condition"] == cond and r["pred_mass"] is not None
        ]
        stats[cond] = dict(
            attempted=len(coords),
            valid=len(valid),
            formats=Counter(r["parse_status"] for r in valid),
            mae={
                field: mean(abs(r["pred_" + key] - r["true_" + key]) for r in valid)
                for key, field in zip(TARGETS, FIELDS)
            },
            median_mass_abs_error=median(
                abs(r["pred_mass"] - r["true_mass"]) for r in valid
            ),
            mass_exact=sum(r["pred_mass"] == r["true_mass"] for r in valid),
        )
    stats["original_vs_cached"] = {
        "identical_raw": sum(seen[d]["original"]["equals_cached_raw"] for d in seen),
        "identical_five_values": sum(
            all(
                seen[d]["original"]["pred_" + k] == float(originals[d]["pred_" + k])
                for k in TARGETS
            )
            for d in seen
        ),
        "identical_mass": sum(
            seen[d]["original"]["pred_mass"] == float(originals[d]["pred_mass"])
            for d in seen
        ),
    }
    stats["validation"] = {
        "checked_same_color_area": len(coords),
        "images_identical_to_exact_design": 2 * len(coords),
        "display_fully_covered_by_visual_review": len(coords),
        "food_overlap_by_visual_review": 0,
    }
    with (output / "metrics.json").open("w") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
