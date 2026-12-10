"""Fine-tune Qwen2.5-VL on the reconstructed Nutrition5k author training split."""

import argparse
import csv
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

import peft
from peft import LoraConfig, get_peft_model
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import torch.nn.functional as F
import transformers
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from protocol import FIELDS, IMAGE_SIZE, PROMPT, prepare_image  # noqa: E402

BASELINE = PROJECT.parent / "NutriScan_baseline"
DEFAULT_MANIFEST = BASELINE / "manifests/author_train_candidate.csv"
DEFAULT_IMAGES = BASELINE / "data/nutrition5k_dataset/imagery/realsense_overhead"
DEFAULT_MODEL = Path(os.environ.get("NUTRISCAN_QWEN3B", PROJECT / "models" / "Qwen2.5-VL-3B-Instruct"))
NUTRIENTS = ("calories", "mass", "protein", "carb", "fat")
LORA_TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(up_proj|down_proj|gate_proj))"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--instruction-data",
        type=Path,
        help="JSON with a prompt and per-dish structured training answers",
    )
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument(
        "--output", type=Path, default=PROJECT / "adapters/nutrition_lora"
    )
    parser.add_argument(
        "--log-dir", type=Path, default=PROJECT / "results/lora_training"
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--per-device-batch", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_examples(path, tokenizer, instruction_path=None):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len({row["dish_id"] for row in rows}):
        raise ValueError("Duplicate dish IDs in the training manifest")
    answers = []
    custom = json.loads(instruction_path.read_text()) if instruction_path else None
    if custom and set(custom["answers"]) != {row["dish_id"] for row in rows}:
        raise ValueError("Instruction answers must match the training manifest exactly")
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert eos == tokenizer.eos_token_id
    for row in rows:
        if custom:
            target = json.dumps(custom["answers"][row["dish_id"]], ensure_ascii=False)
        else:
            values = [float(row[key]) for key in NUTRIENTS]
            if not all(math.isfinite(value) and value >= 0 for value in values):
                raise ValueError(f"Invalid target for {row['dish_id']}")
            target = json.dumps(dict(zip(FIELDS, [round(v, 1) for v in values])))
        ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [eos]
        answers.append(ids)
    return (
        [row["dish_id"] for row in rows],
        answers,
        custom["prompt"] if custom else PROMPT,
    )


class MealBatches:
    def __init__(self, processor, manifest, image_root, instruction_path=None):
        self.processor = processor
        self.image_root = image_root
        self.dishes, self.answers, self.prompt = load_examples(
            manifest, processor.tokenizer, instruction_path
        )
        self.pool = ThreadPoolExecutor(max_workers=4)
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": self.prompt}],
            }
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        example = processor(text=[text], images=[self.image(0)], return_tensors="pt")
        self.prefix = example["input_ids"][0]
        self.types = example.get("mm_token_type_ids")
        self.grid = example["image_grid_thw"][0]
        self.pad = processor.tokenizer.pad_token_id
        assert self.prefix.ndim == 1 and IMAGE_SIZE == 336
        assert (
            int(
                (
                    self.prefix
                    == processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
                ).sum()
            )
            == 144
        )

    def image(self, index):
        return prepare_image(self.image_root / self.dishes[index] / "rgb.png")

    def batch(self, indices, device):
        images = list(self.pool.map(self.image, indices))
        batch = dict(self.processor.image_processor(images=images, return_tensors="pt"))
        if not torch.all(batch["image_grid_thw"] == self.grid):
            raise ValueError("Inconsistent image patch grid")
        responses = [torch.tensor(self.answers[i], dtype=torch.long) for i in indices]
        positions = len(self.prefix)
        max_length = positions + max(len(ids) for ids in responses)
        input_ids = torch.full((len(images), max_length), self.pad, dtype=torch.long)
        input_ids[:, :positions] = self.prefix
        mask = torch.zeros_like(input_ids)
        labels = torch.full(
            (len(images), max_length - positions), -100, dtype=torch.long
        )
        for i, answer in enumerate(responses):
            stop = positions + len(answer)
            input_ids[i, positions:stop] = answer
            mask[i, :stop] = 1
            labels[i, : len(answer)] = answer
        batch.update(input_ids=input_ids, attention_mask=mask)
        if self.types is not None:
            types = torch.zeros(input_ids.shape, dtype=self.types.dtype)
            types[:, :positions] = self.types
            batch["mm_token_type_ids"] = types
        batch = {key: value.to(device) for key, value in batch.items()}
        # Position prefix_len - 1 predicts the first answer token. EOS is supervised.
        batch["logits_to_keep"] = torch.arange(
            positions - 1, max_length - 1, device=device
        )
        return batch, labels.to(device)


def compute_lr(step, total_steps, base_lr):
    warmup = max(1, math.ceil(total_steps * 0.05))
    if step <= warmup:
        return base_lr * step / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    processor = AutoProcessor.from_pretrained(
        args.base_model, local_files_only=True, use_fast=True
    )
    data = MealBatches(processor, args.manifest, args.image_root, args.instruction_data)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.base_model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=LORA_TARGETS,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    ).to(device)
    tunable, total_parameters = model.get_nb_trainable_parameters()
    trainables = [p for p in model.parameters() if p.requires_grad]
    assert tunable > 0 and all(
        "lora_" in name for name, p in model.named_parameters() if p.requires_grad
    )
    forward = (
        DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)
        if world > 1
        else model
    )
    opt = torch.optim.AdamW(
        trainables, lr=args.learning_rate, weight_decay=0.01, fused=True
    )
    global_batch = args.per_device_batch * world
    num_batches = math.ceil(len(data.dishes) / global_batch)
    if 0 < len(data.dishes) % global_batch < world:
        raise ValueError("Final minibatch is too small for every distributed rank")
    total_steps = num_batches * args.epochs
    if rank == 0:
        args.log_dir.mkdir(parents=True, exist_ok=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        metadata = args.base_model / ".cache/huggingface/download/config.json.metadata"
        revision = None
        if metadata.is_file():
            revision = metadata.read_text().splitlines()[0]
        elif args.base_model.parent.name == "snapshots":
            revision = args.base_model.name
        config = {
            "base_model": str(args.base_model),
            "image_size": IMAGE_SIZE,
            "prompt": data.prompt,
            "fields": list(
                json.loads(args.instruction_data.read_text())["answers"][data.dishes[0]]
            )
            if args.instruction_data
            else FIELDS,
            "instruction_data_sha256": hashlib.sha256(
                args.instruction_data.read_bytes()
            ).hexdigest()
            if args.instruction_data
            else None,
            "base_model_revision": revision,
            "base_config_sha256": hashlib.sha256(
                (args.base_model / "config.json").read_bytes()
            ).hexdigest(),
            "training_manifest": str(args.manifest),
            "training_manifest_sha256": hashlib.sha256(
                args.manifest.read_bytes()
            ).hexdigest(),
            "unique_training_dishes": len(data.dishes),
            "training_target_decimals": 1,
            "supervised_tokens": "assistant JSON + im_end",
            "lora_rank": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.0,
            "lora_target_modules": LORA_TARGETS,
            "trainable_parameters": tunable,
            "total_parameters": total_parameters,
            "seed": args.seed,
            "per_device_batch": args.per_device_batch,
            "world_size": world,
            "global_batch": global_batch,
            "epochs": args.epochs,
            "steps_per_epoch": num_batches,
            "total_steps": total_steps,
            "learning_rate": args.learning_rate,
            "optimizer": "AdamW",
            "weight_decay": 0.01,
            "schedule": "5% warmup then cosine to zero",
            "mixed_precision": "bfloat16",
            "max_grad_norm": 1.0,
            "device_per_rank": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "attention": "sdpa",
            "prompt_tokens_including_image": len(data.prefix),
            "train_only_final_epoch": True,
        }
        (args.log_dir / "config.json").write_text(json.dumps(config, indent=2))
        (args.log_dir / "steps.jsonl").write_text("")
        print(json.dumps(config), flush=True)
    torch.manual_seed(args.seed + rank)
    started = time.monotonic()
    step = 0
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(
            len(data.dishes),
            generator=torch.Generator().manual_seed(args.seed + epoch - 1),
        ).tolist()
        epoch_sum, epoch_tokens = 0.0, 0
        forward.train()
        for offset in range(0, len(order), global_batch):
            indices = order[offset : offset + global_batch][rank::world]
            batch, labels = data.batch(indices, device)
            counts = (labels != -100).sum()
            if world > 1:
                dist.all_reduce(counts)
            step += 1
            lr = compute_lr(step, total_steps, args.learning_rate)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = forward(**batch, use_cache=False).logits
                loss_sum = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]).float(),
                    labels.reshape(-1),
                    reduction="sum",
                )
            (loss_sum * world / counts).backward()
            norm = torch.nn.utils.clip_grad_norm_(
                trainables, 1.0, error_if_nonfinite=True
            )
            opt.step()
            summed = loss_sum.detach()
            if world > 1:
                dist.all_reduce(summed)
            if rank == 0:
                epoch_sum += summed.item()
                epoch_tokens += counts.item()
                record = {
                    "epoch": epoch,
                    "step": step,
                    "examples": min(offset + global_batch, len(order)),
                    "loss": summed.item() / counts.item(),
                    "epoch_avg_loss": epoch_sum / epoch_tokens,
                    "learning_rate": lr,
                    "grad_norm": norm.item(),
                    "elapsed_seconds": round(time.monotonic() - started, 2),
                }
                with (args.log_dir / "steps.jsonl").open("a") as log:
                    log.write(json.dumps(record) + "\n")
                if step == 1 or step % 10 == 0 or offset + global_batch >= len(order):
                    print(json.dumps(record), flush=True)
        if rank == 0:
            out = (
                args.output
                if epoch == args.epochs
                else args.log_dir / f"adapter_epoch_{epoch}"
            )
            model.save_pretrained(out, safe_serialization=True)
        if world > 1:
            dist.barrier()
    if rank == 0:
        (args.log_dir / "completed.json").write_text(
            json.dumps(
                {
                    "final_step": step,
                    "epochs": args.epochs,
                    "dish_exposures": args.epochs * len(data.dishes),
                    "adapter": str(args.output),
                    "elapsed_seconds": time.monotonic() - started,
                    "peak_gpu_memory_gib_rank0": torch.cuda.max_memory_allocated(device)
                    / 2**30,
                },
                indent=2,
            )
        )
    data.pool.shutdown()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
