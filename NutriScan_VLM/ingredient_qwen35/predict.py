"""Generate itemized food and portion estimates, optionally using a trained LoRA adapter."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import torch
import torch.multiprocessing as mp
import transformers
from transformers import Qwen3_5ForConditionalGeneration

import q35_protocol
from q35_protocol import PROJECT, load_processor, prepare_image
from scripts.predict import BASELINE, load_ids, save_metadata

ROOT = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def batch_path(output, number):
    return output.parent / ("." + output.stem + "_batches") / f"{number:04d}.jsonl"


def read_batch(path, expected):
    with path.open() as handle:
        records = [json.loads(line) for line in handle]
    if [r["dish_id"] for r in records] != expected or not all(
        isinstance(r["response"], str) and isinstance(r["ended_with_eos"], bool)
        for r in records
    ):
        raise ValueError(f"Incomplete or out-of-order batch: {path}")
    return records


def build_inputs(processor, prefix, paths):
    images = [prepare_image(path) for path in paths]
    inputs = processor(
        text=[prefix] * len(images),
        images=images,
        padding=True,
        return_tensors="pt",
        return_mm_token_type_ids=True,
    )
    expected = (
        inputs.image_grid_thw.prod(dim=1) // processor.image_processor.merge_size**2
    )
    actual = (inputs.input_ids == processor.image_token_id).sum(dim=1)
    if not torch.equal(actual, expected) or not torch.equal(
        actual, inputs.mm_token_type_ids.eq(1).sum(dim=1)
    ):
        raise ValueError("Processed visual grid and image tokens differ")
    return inputs


def ready_batches_first(pending, image_root):
    """Allow an incremental image extraction to finish while complete batches run."""
    remaining = list(pending)
    while remaining:
        for i, (_, dishes) in enumerate(remaining):
            if all((image_root / dish / "rgb.png").is_file() for dish in dishes):
                yield remaining.pop(i)
                break
        else:
            time.sleep(2)


def worker(rank, args, batches):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    processor = load_processor(args.model)
    processor.tokenizer.padding_side = "left"
    prefix = args.rendered_chat
    assigned = [
        (n, batch) for n, batch in enumerate(batches) if n % args.replicas == rank
    ]
    pending = [
        (n, batch) for n, batch in assigned if not batch_path(args.output, n).exists()
    ]
    if not pending:
        return
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": rank},
    ).eval()
    if args.adapter:
        from peft import PeftModel

        model = (
            PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
            .merge_and_unload()
            .eval()
        )
    end = model.generation_config.eos_token_id
    eos = {end} if isinstance(end, int) else set(end or [])
    # The text model config and chat tokenizer use different terminators.
    eos.add(processor.tokenizer.eos_token_id)
    pad = processor.tokenizer.pad_token_id
    started = time.monotonic()
    if args.ready_batches_first:
        pending = ready_batches_first(pending, args.image_root)
    with torch.inference_mode():
        for number, batch in pending:
            inputs = build_inputs(
                processor,
                prefix,
                [args.image_root / dish / "rgb.png" for dish in batch],
            ).to(device)
            outputs = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                eos_token_id=sorted(eos),
                pad_token_id=pad,
            )
            generated = outputs[:, inputs.input_ids.size(1) :].tolist()
            path = batch_path(args.output, number)
            temporary = path.with_suffix(".tmp")
            with temporary.open("w") as stream:
                for dish, ids in zip(batch, generated, strict=True):
                    stop = next(
                        (i for i, token in enumerate(ids) if token in eos), None
                    )
                    tokens = ids[:stop] if stop is not None else ids
                    answer = processor.tokenizer.decode(
                        tokens,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    row = {
                        "dish_id": dish,
                        "response": answer,
                        "ended_with_eos": stop is not None,
                        "response_tokens": len(tokens) + int(stop is not None),
                    }
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            temporary.replace(path)
            print(
                f"GPU {rank} finished batch {number + 1}/{len(batches)} ({time.monotonic() - started:.1f} s)",
                flush=True,
            )


def main(
    *,
    protocol=q35_protocol,
    output_root=ROOT,
    output_stem="ingredients",
    default_adapter=None,
    default_max_new_tokens=768,
    description=__doc__,
):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", type=Path, default=ROOT / "base_model")
    parser.add_argument("--adapter", type=Path, default=default_adapter)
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
    parser.add_argument(
        "--ready-batches-first",
        action="store_true",
        help="During incremental image extraction, generate complete original batches as they become available",
    )
    parser.add_argument(
        "--replicas",
        type=int,
        default=1,
        help="Number of visible GPUs for data-parallel generation",
    )
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=default_max_new_tokens)
    parser.add_argument(
        "--limit", type=int, help="Generate only the first N rows for a smoke test"
    )
    args = parser.parse_args()
    if (
        min(args.replicas, args.batch_size, args.max_new_tokens, args.limit or 1) < 1
        or args.limit == 0
    ):
        parser.error(
            "Replica count, batch size, token budget, and limit must be positive"
        )
    if args.replicas > torch.cuda.device_count():
        parser.error("Requested more GPUs than visible devices")
    if args.limit and not args.output:
        parser.error("Set a separate --output path for a partial evaluation")
    if not args.output:
        variant = "lora" if args.adapter else "zeroshot"
        args.output = output_root / "results" / f"{output_stem}_{variant}_raw.jsonl"
    ids = load_ids(args.manifest)[: args.limit]
    batches = [
        ids[i : i + args.batch_size] for i in range(0, len(ids), args.batch_size)
    ]
    batch_path(args.output, 0).parent.mkdir(parents=True, exist_ok=True)
    processor = load_processor(args.model)
    args.rendered_chat = protocol.render_prompt(processor)
    example = build_inputs(
        processor, args.rendered_chat, [args.image_root / ids[0] / "rgb.png"]
    )
    patch_grid = example.image_grid_thw[0].tolist()
    patch_size = processor.image_processor.patch_size
    metadata = {
        "model": str(args.model.resolve()),
        "config_sha256": sha256(args.model / "config.json"),
        "weight_index_sha256": sha256(args.model / "model.safetensors.index.json"),
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "adapter_sha256": sha256(args.adapter / "adapter_model.safetensors")
        if args.adapter
        else None,
        "prompt": protocol.PROMPT,
        "rendered_chat": args.rendered_chat,
        "enable_thinking": False,
        "image_size": protocol.IMAGE_SIZE,
        "processed_height_width": [x * patch_size for x in patch_grid[1:]],
        "image_grid_thw": patch_grid,
        "vision_tokens": int(example.mm_token_type_ids.eq(1).sum()),
        "processor": type(processor.image_processor).__name__,
        "processor_protocol_sha256": sha256(Path(protocol.__file__)),
        "prepare_image_source_sha256": sha256(PROJECT / "protocol.py"),
        "attention": "sdpa",
        "precision": "bfloat16",
        "do_sample": False,
        "num_beams": 1,
        "stop_tokens": "model generation EOS plus tokenizer chat EOS",
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "flash_linear_attention": package_version("flash-linear-attention"),
        "replicas": args.replicas,
        "device_types": [torch.cuda.get_device_name(i) for i in range(args.replicas)],
        "test_count": len(ids),
        "manifest_sha256": sha256(args.manifest),
    }
    config_path = args.output.with_suffix(".config.json")
    if config_path.exists():
        if json.loads(config_path.read_text()) != metadata:
            raise ValueError("Partial run configuration does not match this run")
    else:
        save_metadata(config_path, metadata)
    if args.output.exists():
        read_batch(args.output, ids)
        print(f"Using complete {args.output}", flush=True)
        return
    del processor, example
    if args.replicas == 1:
        worker(0, args, batches)
    else:
        mp.spawn(worker, args=(args, batches), nprocs=args.replicas, join=True)
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("w") as handle:
        for n, batch in enumerate(batches):
            for row in read_batch(batch_path(args.output, n), batch):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(args.output)
    print(f"Wrote {len(ids)} ordered predictions to {args.output}", flush=True)


if __name__ == "__main__":
    main()
