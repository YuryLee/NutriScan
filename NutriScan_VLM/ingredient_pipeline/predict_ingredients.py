"""Use one overhead RGB photo to identify foods and estimate their served masses."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch
import transformers
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from protocol import IMAGE_SIZE, prepare_image  # noqa: E402
from scripts.predict import BASELINE, DEFAULT_MODEL, load_ids, save_metadata  # noqa: E402

from ingredient_prompt import PROMPT  # noqa: E402


def run(args):
    ids = load_ids(args.manifest)
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Completed run already exists: {output}")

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
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )
    if args.adapter is not None:
        from peft import PeftModel

        model = (
            PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
            .merge_and_unload()
            .eval()
        )
    conversation = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": PROMPT}],
        }
    ]
    template = processor.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True
    )
    metadata = {
        "model": str(args.model.resolve()),
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "prompt": PROMPT,
        "rendered_chat": template,
        "image_size": IMAGE_SIZE,
        "vision_tokens": 144,
        "processor": type(processor.image_processor).__name__,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(device),
        "attention": "sdpa",
        "precision": "bfloat16",
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "do_sample": False,
        "num_beams": 1,
        "test_count": len(ids),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
    }
    partial = output.with_suffix(".partial.jsonl")
    config = output.with_suffix(".config.json")
    complete = 0
    if partial.exists():
        if json.loads(config.read_text()) != metadata:
            raise ValueError("Incomplete run has a different configuration")
        with partial.open() as fp:
            for idx, line in enumerate(fp):
                row = json.loads(line)
                if row["dish_id"] != ids[idx] or not isinstance(row["response"], str):
                    raise ValueError("Incomplete run disagrees with test manifest")
                complete += 1
    else:
        save_metadata(config, metadata)

    start = time.monotonic()
    with torch.inference_mode(), partial.open("a") as fp:
        for offset in range(complete, len(ids), args.batch_size):
            batch = ids[offset : offset + args.batch_size]
            images = [
                prepare_image(args.image_root / dish / "rgb.png") for dish in batch
            ]
            inputs = processor(
                text=[template] * len(batch),
                images=images,
                padding=True,
                return_tensors="pt",
            )
            if not (
                (inputs.input_ids == model.config.image_token_id).sum(dim=1) == 144
            ).all():
                raise ValueError("Unexpected image token count")
            inputs = inputs.to(device)
            generated = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
            suffix = generated[:, inputs.input_ids.shape[1] :]
            replies = processor.batch_decode(
                suffix, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            eos_ids = model.generation_config.eos_token_id
            stops = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)
            for dish, text, token_ids in zip(
                batch, replies, suffix.tolist(), strict=True
            ):
                eos_position = next(
                    (i for i, token in enumerate(token_ids) if token in stops), None
                )
                row = {
                    "dish_id": dish,
                    "response": text,
                    "ended_with_eos": eos_position is not None,
                    "response_tokens": len(token_ids)
                    if eos_position is None
                    else eos_position + 1,
                }
                fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            fp.flush()
            print(
                f"{offset + len(batch)}/{len(ids)} ({time.monotonic() - start:.1f}s)",
                flush=True,
            )
        os.fsync(fp.fileno())
    partial.replace(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--image-root",
        type=Path,
        default=BASELINE / "data/nutrition5k_dataset/imagery/realsense_overhead",
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=BASELINE / "manifests/author_test_candidate.csv",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "results/ingredients_zeroshot_raw.jsonl",
    )
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--max-new-tokens", type=int, default=768)
    args = p.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        p.error("batch size and maximum new tokens must be positive")
    run(args)


if __name__ == "__main__":
    main()
