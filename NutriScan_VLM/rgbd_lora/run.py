"""Continue the same Nutrition5k adapter on measured vs. constant second-image depth."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import peft
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

VLM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLM))
from protocol import prepare_image
from rgbd_qwen35.predict import depth_view, digest, render_chat
from scripts.train_lora import compute_lr, load_examples

SEED = 42
BATCH = 16
LR = 5e-5


def write_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_ids(path):
    with path.open(newline="") as f:
        return [row["dish_id"] for row in csv.DictReader(f)]


def run(args):
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    args.out.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=True)
    prefix = render_chat(proc)
    train_ids, answers, _ = load_examples(args.train, proc.tokenizer)
    test_paths = [args.manifests / f"test_cafe{i}.csv" for i in (1, 2)]
    cafe1, cafe2 = map(read_ids, test_paths)
    assert len(train_ids) == len(set(train_ids)) == 2595
    assert len(set(cafe1)) == len(cafe1) == 649 and len(set(cafe2)) == len(cafe2) == 228
    assert not set(cafe1).intersection(cafe2) and set(train_ids).isdisjoint(cafe1 + cafe2)
    test_ids = cafe1 + cafe2
    empty = [dish for dish in train_ids + test_ids
             if (args.images / dish / "depth_raw.png").stat().st_size == 0]
    if empty != ["dish_1564159636"]:
        raise ValueError(f"Unexpected empty depth list: {empty}")
    test_ids = [d for d in test_ids if d not in empty]
    order = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(SEED)).tolist()
    steps = math.ceil(len(order) / BATCH)
    settings = dict(mode=args.mode, seed=SEED, epochs=1, steps=steps, batch=BATCH, microbatch=args.microbatch,
                    learning_rate=LR, schedule="5% warmup then cosine", weight_decay=0.01, grad_clip=1.0,
                    base_config_sha256=digest(args.model / "config.json"),
                    base_weight_index_sha256=digest(args.model / "model.safetensors.index.json"),
                    initial_adapter_sha256=digest(args.adapter / "adapter_model.safetensors"),
                    train_manifest_sha256=digest(args.train), test_manifest_sha256=[digest(p) for p in test_paths],
                    order_sha256=hashlib.sha256("\n".join(train_ids[i] for i in order).encode()).hexdigest(),
                    train_examples=len(train_ids), test_examples=len(test_ids), empty_depth=empty,
                    prompt=prefix, visual_tokens=200, bf16=True, attention="sdpa", torch=str(torch.__version__),
                    transformers=transformers.__version__, peft=peft.__version__, gpu=torch.cuda.get_device_name(),
                    assistant_target="five JSON numbers at one decimal + im_end; token-averaged cross entropy",
                    prediction_batch=args.prediction_batch, max_new_tokens=192)
    assert prefix.count("<|image_pad|>") == 2
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != settings:
        raise ValueError("Run settings differ; choose a separate output directory")
    write_json(config_path, settings)
    device = torch.device("cuda:0")
    initial = args.adapter
    completed = args.out / "trained.json"
    if completed.exists():
        initial = args.out / "adapter"
        assert digest(initial / "adapter_model.safetensors") == json.loads(completed.read_text())["final_adapter_sha256"]
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa")
    model = peft.PeftModel.from_pretrained(model, initial, is_trainable=not completed.exists())
    kernels = {m.chunk_gated_delta_rule.__module__ for m in model.modules() if hasattr(m, "chunk_gated_delta_rule")}
    assert kernels and all(s.startswith("fla.") for s in kernels)
    print(f"{args.mode} training={not completed.exists()} examples={len(train_ids)} steps={steps}", flush=True)

    def get_views(dish):
        directory = args.images / dish
        return prepare_image(directory / "rgb.png"), depth_view(directory / "depth_raw.png", args.mode)

    with ThreadPoolExecutor(max_workers=5) as pool:
        def batch_inputs(ids):
            views = [v for pair in pool.map(get_views, ids) for v in pair]
            inputs = proc(text=[prefix] * len(ids), images=views, return_tensors="pt", padding=True,
                          return_mm_token_type_ids=True)
            assert torch.all((inputs.input_ids == proc.image_token_id).sum(dim=1) == 200)
            assert torch.all(inputs.image_grid_thw == torch.tensor([1, 20, 20]))
            return inputs

        if not completed.exists():
            model.config.text_config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()
            params = [p for p in model.parameters() if p.requires_grad]
            names = [n for n,p in model.named_parameters() if p.requires_grad]
            assert sum(p.numel() for p in params) == 43278336
            assert all("language_model" in n and "lora_" in n for n in names)
            opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, fused=True)
            t0 = time.monotonic()
            seen = []
            total_tokens = 0
            total_loss = 0.0
            steps_path = args.out / "steps.jsonl"
            with steps_path.open("w") as log:
                for begin in range(0, len(order), BATCH):
                    step = begin // BATCH + 1
                    indices = order[begin:begin + BATCH]
                    seen.extend(indices)
                    token_count = sum(len(answers[i]) for i in indices)
                    running_loss = torch.zeros((), device=device)
                    opt.zero_grad(set_to_none=True)
                    lr = compute_lr(step, steps, LR)
                    opt.param_groups[0]["lr"] = lr
                    for micro in range(0, len(indices), args.microbatch):
                        part = indices[micro:micro + args.microbatch]
                        inputs = batch_inputs([train_ids[i] for i in part])
                        text_ids = inputs.input_ids
                        prefix_len = text_ids.shape[1]
                        max_answer = max(len(answers[i]) for i in part)
                        labels = torch.full((len(part), max_answer), -100, dtype=torch.long)
                        for k, i in enumerate(part):
                            labels[k, :len(answers[i])] = torch.tensor(answers[i])
                        valid = labels != -100
                        inputs["input_ids"] = torch.cat([text_ids, labels.masked_fill(~valid, proc.tokenizer.pad_token_id)], dim=1)
                        inputs["attention_mask"] = torch.cat([inputs.attention_mask, valid.long()], dim=1)
                        inputs["mm_token_type_ids"] = F.pad(inputs.mm_token_type_ids, (0, max_answer))
                        inputs = inputs.to(device)
                        keep = torch.arange(prefix_len - 1, prefix_len - 1 + max_answer, device=device)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = model(**inputs, use_cache=False, logits_to_keep=keep).logits
                            loss = F.cross_entropy(logits.flatten(0, 1).float(), labels.to(device).flatten(), reduction="sum")
                        (loss / token_count).backward()
                        running_loss += loss.detach()
                        del loss, logits, inputs
                    grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
                    if step == 1 and grad == 0:
                        raise RuntimeError("Zero initial gradient")
                    opt.step()
                    loss_sum = running_loss.item()
                    total_tokens += token_count
                    total_loss += loss_sum
                    rec = dict(step=step, seen=len(seen), tokens=token_count, loss=loss_sum/token_count,
                               grad=grad, lr=lr, seconds=round(time.monotonic()-t0,1))
                    log.write(json.dumps(rec, allow_nan=False) + "\n")
                    log.flush()
                    if step == 1 or step % 20 == 0 or step == steps:
                        print(args.mode, rec, flush=True)
            assert seen == order and len(set(seen)) == 2595
            model.save_pretrained(args.out / "adapter", safe_serialization=True)
            final_sha = digest(args.out / "adapter/adapter_model.safetensors")
            assert final_sha != settings["initial_adapter_sha256"]
            write_json(completed, dict(steps=steps, exposures=len(seen), supervised_tokens=total_tokens,
                                       mean_loss=total_loss/total_tokens, seconds=round(time.monotonic()-t0,1),
                                       final_adapter_sha256=final_sha))
            del opt
            model.gradient_checkpointing_disable()
            torch.cuda.empty_cache()
        model.config.text_config.use_cache = True
        model.eval()
        end = model.generation_config.eos_token_id
        eos = ({end} if isinstance(end,int) else set(end)) | {proc.tokenizer.eos_token_id}
        proc.tokenizer.padding_side = "left"
        with torch.inference_mode():
            for offset in range(0, len(test_ids), args.prediction_batch):
                ids = test_ids[offset:offset + args.prediction_batch]
                path = args.out / f"pred_{offset:04}.json"
                if path.exists():
                    assert [r["dish_id"] for r in json.loads(path.read_text())] == ids
                    continue
                inputs = batch_inputs(ids).to(device)
                out = model.generate(**inputs, do_sample=False, max_new_tokens=192, use_cache=True,
                                     num_beams=1, eos_token_id=sorted(eos), pad_token_id=proc.tokenizer.pad_token_id)
                records = []
                for dish, tokens in zip(ids, out[:, inputs.input_ids.shape[1]:].tolist()):
                    stop = next((i for i, t in enumerate(tokens) if t in eos), None)
                    answer = proc.tokenizer.decode(tokens[:stop], skip_special_tokens=True,
                                                  clean_up_tokenization_spaces=False)
                    records.append(dict(dish_id=dish, response=answer, ended_with_eos=stop is not None))
                write_json(path, records)
                if offset % (args.prediction_batch * 5) == 0:
                    print(f"{args.mode} predicted {offset+len(ids)}/{len(test_ids)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "adapter", "train", "manifests", "images", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--mode", choices=("measured", "blank"), required=True)
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--prediction-batch", type=int, default=24)
    args = p.parse_args()
    if args.microbatch < 1 or BATCH % args.microbatch or args.prediction_batch < 1:
        p.error("Invalid batch size")
    run(args)
