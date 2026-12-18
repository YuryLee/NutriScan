"""Run the saved food-to-grams checkpoint without access to the evaluation dataset.

The --items option converts a user-corrected food list using the exact same table.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import unicodedata
from collections import Counter
from pathlib import Path


def decode(row):
    if not row["ended"]:
        return None, "truncated"
    try:
        obj = json.loads(row["raw"], object_pairs_hook=list)
        if not row["raw"].strip().startswith("{") or not obj:
            return None, "not_object"
        parsed = Counter()
        for key, val in obj:
            name = norm(key)
            if (
                not name
                or type(val) not in (int, float)
                or not math.isfinite(val)
                or val < 0
            ):
                return None, "bad_item"
            if val > 0:
                parsed[name] += val
        if not parsed:
            return None, "empty"
        return dict(parsed), "ok"
    except (ValueError, TypeError, AttributeError, OverflowError):
        return None, "parse_error"


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for part in iter(lambda: stream.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest()


def summarize(row, density):
    items, status = decode(row)
    if items is None:
        return dict(status=status, raw_response=row["raw"])
    assert density["fields"] == ["calories", "mass", "protein", "carb", "fat"]
    labels = ["calories_kcal", "mass_g", "protein_g", "carb_g", "fat_g"]
    tot = [0.0] * len(labels)
    foods = []
    for name, g in items.items():
        info = density["density"].get(name)
        m = [g * d for d in (info if info is not None else density["unknown"])]
        tot = [a + b for a, b in zip(tot, m)]
        foods.append(
            dict(
                food=name,
                used_train_mean=info is None,
                **{f: round(z, 5) for f, z in zip(labels, m)},
            )
        )
    return dict(
        status="ok", foods=foods, total={f: round(z, 5) for f, z in zip(labels, tot)}
    )


def infer(path, model, folder):
    import torch
    import peft
    from PIL import Image, ImageOps
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    cfg = read(folder / "config.json")
    best = read(folder / "selected.json")
    ckpt = folder / f"epoch_{best['epoch']:02d}.pt"
    if sha(model / "config.json") != cfg["base_sha256"] or sha(ckpt) != best["sha256"]:
        raise ValueError(
            "Base configuration or tuned weights differ from the selected run"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Inference requires a CUDA GPU with BF16 support")
    dev = torch.device("cuda:0")
    proc = AutoProcessor.from_pretrained(model, local_files_only=True, use_fast=True)
    proc.tokenizer.padding_side = "left"
    net = Qwen3_5ForConditionalGeneration.from_pretrained(
        model,
        local_files_only=True,
        device_map={"": dev},
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
    )
    wrapped = peft.get_peft_model(
        net,
        peft.LoraConfig(
            r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=0.0,
            bias="none",
            target_modules=cfg["target"],
            task_type="CAUSAL_LM",
        ),
    )
    net.model.visual.float().requires_grad_(True)
    wanted = {k: v for k, v in net.named_parameters() if v.requires_grad}
    ck = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    assert wanted.keys() == ck.keys()
    with torch.no_grad():
        for name, p in wanted.items():
            p.copy_(ck[name])
    del ck
    wrapped.eval()
    with Image.open(path) as im:
        image = ImageOps.pad(
            ImageOps.exif_transpose(im).convert("RGB"),
            (336, 336),
            method=Image.Resampling.BILINEAR,
            color=(0, 0, 0),
        )
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a helpful assistant."}],
        },
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": cfg["prompt"]}],
        },
    ]
    query = proc.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ins = proc(
        text=[query],
        images=[image],
        return_tensors="pt",
        padding=True,
        return_mm_token_type_ids=True,
    ).to(dev)
    assert ins.image_grid_thw.tolist() == [[1, 20, 20]]
    eos = net.generation_config.eos_token_id
    stops = set([eos] if isinstance(eos, int) else eos or [])
    stops.add(proc.tokenizer.eos_token_id)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        t = net.generate(
            **ins,
            do_sample=False,
            num_beams=1,
            max_new_tokens=384,
            use_cache=True,
            eos_token_id=sorted(stops),
            pad_token_id=proc.tokenizer.pad_token_id,
        )[0, ins.input_ids.shape[1] :].tolist()
    end = next((j for j, k in enumerate(t) if k in stops), len(t))
    return dict(
        raw=proc.tokenizer.decode(
            t[:end], skip_special_tokens=True, clean_up_tokenization_spaces=False
        ),
        ended=end < len(t),
    )


def main():
    base = Path(os.environ.get("NUTRI_DATA", Path.cwd()))
    root = (
        Path(os.environ.get("NUTRI_RUN", base / "NutriScan_cafe_runs")) / "joint_items"
    )
    if (Path(__file__).parent / "densities.json").is_file():
        root = Path(__file__).parent
    p = argparse.ArgumentParser(description=__doc__)
    a = p.add_mutually_exclusive_group(required=True)
    a.add_argument("--image", type=Path)
    a.add_argument("--items", help='Example: {"杂粮饭":236}')
    p.add_argument("--run", type=Path, default=root)
    p.add_argument(
        "--model",
        type=Path,
        default=base / "NutriScan_VLM/ingredient_qwen35/base_model",
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    obs = (
        infer(args.image, args.model, args.run)
        if args.image
        else dict(raw=args.items, ended=True)
    )
    result = summarize(obs, read(args.run / "densities.json"))
    body = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    if args.out:
        args.out.write_text(body + "\n", encoding="utf-8")
    print(body)
    if result["status"] != "ok":
        sys.exit(2)


if __name__ == "__main__":
    main()
