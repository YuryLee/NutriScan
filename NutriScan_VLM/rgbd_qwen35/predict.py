"""Run Qwen3.5 base or a Nutrition5k LoRA on RGB + measured depth and RGB + blank depth."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

VLM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLM))
from protocol import IMAGE_SIZE, PROMPT, prepare_image

DEPTH_HELP = (
    "The first image is the overhead RGB photograph. The second is its aligned sensor "
    "depth map. Brighter pixels are nearer to the camera (white: 20 cm, dark gray: "
    "50 cm, linear scale clipped at these distances); black means no measurement. "
)
MODES = ("measured", "blank")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def depth_view(path, mode):
    with Image.open(path) as depth:
        raw = np.asarray(depth)
        if raw.dtype.kind not in "ui" or depth.mode not in ("I", "I;16", "I;16L", "I;16B"):
            raise ValueError(f"Expected an integer metric depth image: {path}")
        if mode == "measured":
            # Nutrition5k's 16-bit PNG uses 10,000 steps per metre.
            level = 1 + np.rint(np.clip((5000.0 - raw) / 3000, 0, 1) * 254)
            gray = Image.fromarray(np.where(raw > 0, level, 0).astype(np.uint8))
        else:
            gray = Image.new("L", depth.size, 0)
        return ImageOps.pad(gray.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE),
                            method=Image.Resampling.NEAREST, color=(0, 0, 0))


def render_chat(processor):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                     {"type": "text", "text": DEPTH_HELP + PROMPT}]},
    ]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    model_mode = parser.add_mutually_exclusive_group(required=True)
    model_mode.add_argument("--adapter", type=Path, help="Use the specified trained LoRA")
    model_mode.add_argument("--zero-shot", action="store_true", help="Use only the base model weights")
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--limit", type=int, help="First N dish IDs, for smoke testing")
    args = parser.parse_args()
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Positive batch size and limit required")
    manifests = [args.manifests / f"test_cafe{i}.csv" for i in (1, 2)]
    dishes = []
    for path, expected in zip(manifests, (649, 228)):
        with path.open(newline="") as f:
            ids = [r["dish_id"] for r in csv.DictReader(f)]
        if len(ids) != expected:
            raise ValueError(f"Expected {expected} rows in {path}")
        dishes.extend(ids)
    assert len(dishes) == len(set(dishes))
    # One release object has the MD5 of an empty byte string. Its RGB exists but no
    # sensor measurement can be decoded. Missing local downloads still raise.
    empty = [d for d in dishes if (args.images / d / "depth_raw.png").stat().st_size == 0]
    if empty != ["dish_1564159636"]:
        raise ValueError(f"Depth availability differs from the verified official release: {empty}")
    dishes = [d for d in dishes if d not in empty][:args.limit]
    args.out.mkdir(exist_ok=True, parents=True)
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=True)
    proc.tokenizer.padding_side = "left"
    prefix = render_chat(proc)
    assert prefix.count("<|image_pad|>") == 2
    config = dict(
        model_config_sha256=digest(args.model / "config.json"),
        weight_index_sha256=digest(args.model / "model.safetensors.index.json"),
        adapter_sha256=digest(args.adapter / "adapter_model.safetensors") if args.adapter else None,
        manifest_sha256=[digest(f) for f in manifests], prefix=prefix,
        empty_depth_dishes=empty,
        script_sha256=digest(Path(__file__)), image_size=IMAGE_SIZE,
        modes=MODES, limit=args.limit, batch_size=args.batch_size, max_new_tokens=192,
        precision="bfloat16", attention="sdpa", decode="greedy",
    )
    config = json.loads(json.dumps(config))
    settings = args.out / "run.json"
    if settings.exists() and json.loads(settings.read_text()) != config:
        raise ValueError("Run directory has different settings; choose another --out")
    if rank == 0 and not settings.exists():
        tmp = settings.with_suffix(".tmp")
        tmp.write_text(json.dumps(config, indent=2) + "\n")
        tmp.replace(settings)
    batches = [(i // args.batch_size, dishes[i:i + args.batch_size])
               for i in range(0, len(dishes), args.batch_size)]
    work = [(number, ids) for number, ids in batches
            if number % world == rank and not (args.out / f"batch_{number:04}.json").exists()]
    if not work:
        return
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa",
        device_map={"": rank}).eval()
    if args.adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False).merge_and_unload().eval()
    configured = model.generation_config.eos_token_id
    eos = set(configured if isinstance(configured, list) else [configured])
    eos.add(proc.tokenizer.eos_token_id)
    started = time.monotonic()
    with torch.inference_mode():
        for number, ids in work:
            missing = [dish for dish in ids if not (args.images / dish / "depth_raw.png").is_file()]
            if missing:
                raise FileNotFoundError(f"Download measured depth before inference, e.g. {missing[:3]}")
            rgbs = [prepare_image(args.images / dish / "rgb.png") for dish in ids]
            results = []
            reference_tokens = None
            for mode in MODES:
                pictures = []
                for dish, rgb in zip(ids, rgbs):
                    path = args.images / dish / "depth_raw.png"
                    with Image.open(args.images / dish / "rgb.png") as color, Image.open(path) as depth:
                        if color.size != depth.size:
                            raise ValueError(f"Unaligned dimensions for {dish}: {color.size}, {depth.size}")
                    pictures.extend([rgb, depth_view(path, mode)])
                inputs = proc(text=[prefix] * len(ids), images=pictures, padding=True,
                              return_mm_token_type_ids=True, return_tensors="pt")
                token_counts = (inputs.input_ids == proc.image_token_id).sum(dim=1)
                assert (token_counts == 200).all() and (inputs.image_grid_thw == torch.tensor([1,20,20])).all()
                if reference_tokens is None:
                    reference_tokens = inputs.input_ids.clone()
                else:
                    assert torch.equal(inputs.input_ids, reference_tokens)
                inputs = inputs.to(model.device)
                out = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=192,
                                     use_cache=True, eos_token_id=sorted(eos),
                                     pad_token_id=proc.tokenizer.pad_token_id)
                for dish, tokens in zip(ids, out[:, inputs.input_ids.shape[1]:].tolist()):
                    stop = next((i for i, token in enumerate(tokens) if token in eos), None)
                    text = proc.tokenizer.decode(tokens[:stop], skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)
                    results.append(dict(dish_id=dish, mode=mode, response=text, ended_with_eos=stop is not None))
            path = args.out / f"batch_{number:04}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(results, ensure_ascii=False) + "\n")
            tmp.replace(path)
            print(f"GPU {rank} batch {number}: {len(ids)} paired meals; {time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
