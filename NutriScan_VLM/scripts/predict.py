"""Generate raw, deterministic meal estimates with Qwen2.5-VL, with or without LoRA."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch
import transformers
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from protocol import IMAGE_SIZE, PROMPT, prepare_image  # noqa: E402

BASELINE = ROOT.parent / "NutriScan_baseline"
DEFAULT_MODEL = Path(os.environ.get("NUTRISCAN_QWEN3B", ROOT / "models" / "Qwen2.5-VL-3B-Instruct"))


def load_ids(manifest):
    with manifest.open(newline="") as handle:
        ids = [row["dish_id"] for row in csv.DictReader(handle)]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(
            "Evaluation manifest must contain a nonempty list of unique dishes"
        )
    return ids


def save_metadata(path, metadata):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(path)


def run(args):
    dish_ids = load_ids(args.manifest)
    if args.limit is not None:
        dish_ids = dish_ids[: args.limit]
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    processor = AutoProcessor.from_pretrained(
        args.model, local_files_only=True, use_fast=True
    )
    processor.tokenizer.padding_side = "left"
    model = (
        Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, args.adapter, is_trainable=False
        ).merge_and_unload()
        model.eval()
    message = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": PROMPT}],
        }
    ]
    template = processor.apply_chat_template(
        message, tokenize=False, add_generation_prompt=True
    )
    max_new_tokens = 192
    metadata = {
        "model": str(args.model.resolve()),
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "prompt": PROMPT,
        "rendered_chat": template,
        "input_side": IMAGE_SIZE,
        "vision_tokens": 144,
        "processor_class": type(processor.image_processor).__name__,
        "generation": {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "num_beams": 1,
        },
        "dtype": "bfloat16",
        "attention": "sdpa",
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cuda_device": torch.cuda.get_device_name(device),
        "batch_size": args.batch_size,
        "dish_count": len(dish_ids),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
    }
    output = (
        args.output
        if args.output
        else ROOT
        / "results"
        / ("lora_predictions.jsonl" if args.adapter else "zero_shot_predictions.jsonl")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.jsonl")
    metadata_path = output.with_suffix(".config.json")
    if output.exists():
        raise FileExistsError(f"Completed output already exists: {output}")
    processed = 0
    if partial.exists():
        prior = json.loads(metadata_path.read_text())
        if metadata != prior:
            raise ValueError("Partial output used a different inference configuration")
        with partial.open() as handle:
            for i, line in enumerate(handle):
                if i >= len(dish_ids):
                    raise ValueError(
                        "Partial output is longer than the evaluation manifest"
                    )
                result = json.loads(line)
                if result["dish_id"] != dish_ids[i] or not isinstance(
                    result["response"], str
                ):
                    raise ValueError(
                        "Partial output has inconsistent dish order or a missing response"
                    )
                processed += 1
    else:
        save_metadata(metadata_path, metadata)
    print(
        f"Evaluating {len(dish_ids)} dishes, resuming from {processed}, device={device}.",
        flush=True,
    )
    start = time.monotonic()
    with torch.inference_mode(), partial.open("a") as handle:
        for offset in range(processed, len(dish_ids), args.batch_size):
            batch = dish_ids[offset : offset + args.batch_size]
            images = [
                prepare_image(args.image_root / dish_id / "rgb.png")
                for dish_id in batch
            ]
            inputs = processor(
                text=[template] * len(batch),
                images=images,
                padding=True,
                return_tensors="pt",
            )
            image_token_id = model.config.image_token_id
            if not ((inputs.input_ids == image_token_id).sum(dim=1) == 144).all():
                raise ValueError(
                    f"Expected 144 image tokens per input: {inputs.image_grid_thw}"
                )
            inputs = inputs.to(device)
            generated = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                pad_token_id=processor.tokenizer.pad_token_id,
                use_cache=True,
            )
            # Keep only freshly generated text, excluding the padded user turns.
            generated = generated[:, inputs["input_ids"].shape[1] :]
            decoded = processor.batch_decode(
                generated,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for dish_id, response in zip(batch, decoded, strict=True):
                handle.write(
                    json.dumps(
                        {"dish_id": dish_id, "response": response}, ensure_ascii=False
                    )
                    + "\n"
                )
            handle.flush()
            print(
                f"{offset + len(batch)}/{len(dish_ids)} ({time.monotonic() - start:.1f}s)",
                flush=True,
            )
        os.fsync(handle.fileno())
    partial.replace(output)
    print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=BASELINE / "manifests/author_test_candidate.csv",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=BASELINE / "data/nutrition5k_dataset/imagery/realsense_overhead",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch size and limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
