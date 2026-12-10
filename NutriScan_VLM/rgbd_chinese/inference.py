"""Estimate DFood-TJ meal nutrition with the same Qwen prompt for blank and inferred depth."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

from PIL import Image, ImageOps
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

VLM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLM))
from protocol import IMAGE_SIZE, PROMPT, prepare_image

DEPTH_HELP = (
    "The first image is an RGB meal photograph. The second image is a relative depth "
    "estimate inferred from that same photograph. Bright pixels are nearer and dark "
    "pixels farther away; the scale is normalized separately for each photograph. "
    "No absolute distance is provided. "
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def depth_view(path, mode):
    if mode == "blank":
        return Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=(0, 0, 0))
    if mode != "relative":
        raise ValueError(f"Unknown second-image condition: {mode}")
    with Image.open(path) as image:
        if image.mode != "L":
            raise ValueError(f"Expected 8-bit grayscale relative depth: {path}")
        return ImageOps.pad(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE),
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
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--zero-shot", action="store_true")
    group.add_argument("--adapter", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    if args.batch_size < 1:
        parser.error("Expected positive batch size")
    with args.manifest.open(newline="") as f:
        records = list(csv.DictReader(f))
    ids = [r["dish_id"] for r in records]
    if ids != [f"dfood_{n:06d}" for n in range(2625, 3281)]:
        raise ValueError("Expected the complete ordered 656-image DFood-TJ evaluation region")
    args.out.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=True)
    processor.tokenizer.padding_side = "left"
    prefix = render_chat(processor)
    settings = dict(config_sha256=digest(args.model / "config.json"),
                    weight_index_sha256=digest(args.model / "model.safetensors.index.json"),
                    adapter_sha256=digest(args.adapter / "adapter_model.safetensors") if args.adapter else None,
                    manifest_sha256=digest(args.manifest), prefix=prefix, prompt=PROMPT,
                    script_sha256=digest(Path(__file__)), image_size=IMAGE_SIZE, max_new_tokens=192,
                    precision="bfloat16", attention="sdpa", do_sample=False, num_beams=1,
                    batch_size=args.batch_size, depth_source="monocular relative depth from the same RGB")
    cfg = args.out / "run.json"
    if cfg.exists() and json.loads(cfg.read_text()) != settings:
        raise ValueError("Settings differ from the existing run")
    cfg.write_text(json.dumps(settings, indent=2) + "\n")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa",
        device_map={"": 0}).eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False).merge_and_unload().eval()
    end = model.generation_config.eos_token_id
    eos = set(end if isinstance(end, list) else [end]) | {processor.tokenizer.eos_token_id}
    started = time.monotonic()
    with torch.inference_mode():
        for mode in ("blank", "relative"):
            for start in range(0, len(records), args.batch_size):
                batch = records[start:start + args.batch_size]
                path = args.out / f"{mode}_{start:04}.json"
                if path.exists():
                    saved = json.loads(path.read_text())
                    assert [r["dish_id"] for r in saved] == [r["dish_id"] for r in batch]
                    continue
                views = []
                for row in batch:
                    image_path = Path(row["image_path"])
                    depth_path = args.depth / (row["dish_id"] + ".png")
                    if mode == "relative":
                        with Image.open(image_path) as original, Image.open(depth_path) as relative:
                            if ImageOps.exif_transpose(original).size != relative.size:
                                raise ValueError(f"Unaligned image and relative depth for {row['dish_id']}")
                    views.extend([prepare_image(image_path), depth_view(depth_path, mode)])
                inputs = processor(text=[prefix] * len(batch), images=views, return_tensors="pt",
                                   padding=True, return_mm_token_type_ids=True)
                assert (inputs.input_ids == processor.image_token_id).sum(dim=1).eq(200).all()
                assert torch.all(inputs.image_grid_thw == torch.tensor([1,20,20]))
                inputs = inputs.to(model.device)
                out = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=192,
                                     use_cache=True, eos_token_id=sorted(eos),
                                     pad_token_id=processor.tokenizer.pad_token_id)
                answers = []
                for row, tokens in zip(batch, out[:, inputs.input_ids.shape[1]:].tolist()):
                    stop = next((i for i, token in enumerate(tokens) if token in eos), None)
                    answer = processor.tokenizer.decode(tokens[:stop], skip_special_tokens=True,
                                                        clean_up_tokenization_spaces=False)
                    answers.append(dict(dish_id=row["dish_id"], response=answer, ended_with_eos=stop is not None))
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(answers) + "\n")
                tmp.replace(path)
                print(f"{mode}: {start + len(batch)}/{len(records)} ({time.monotonic()-started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
