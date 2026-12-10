"""Fine-tune a Qwen3.5-9B language adapter on photographed food names and portions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import csv
import hashlib
import json
import math
from pathlib import Path
import os
import sys
import time

import peft
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
import transformers
from transformers import Qwen3_5ForConditionalGeneration

from q35_protocol import IMAGE_SIZE, PROMPT, load_processor, render_prompt

HERE = Path(__file__).resolve().parent
VLM = HERE.parent
sys.path.insert(0, str(VLM / "scripts"))
from train_lora import FIELDS, NUTRIENTS, MealBatches, compute_lr, load_examples  # noqa: E402

BASELINE = VLM.parent / "NutriScan_baseline"
TRAIN = BASELINE / "manifests/author_train_candidate.csv"
DATA = VLM / "ingredient_pipeline/training_data.json"
IMAGES = BASELINE / "data/nutrition5k_dataset/imagery/realsense_overhead"

# The decoder alternates gated-delta attention (24 layers) and full attention (8).
# Include the input/output projections of both mechanisms and the MLPs.
TARGETS = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)|"
    r"mlp\.(?:up_proj|down_proj|gate_proj))"
)


class Qwen35Batches(MealBatches):
    """Keep the existing per-dish labels, image preparation and assistant-only loss."""

    def __init__(self, processor, prompt, instruction_data):
        self.processor = processor
        self.image_root = IMAGES
        self.dishes, self.answers, self.prompt = load_examples(
            TRAIN, processor.tokenizer, instruction_data
        )
        if len(self.dishes) != 2595 or self.prompt != prompt:
            raise ValueError("Unexpected training manifest or prompt")
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.template = render_prompt(processor, prompt)
        image = self.image(0)
        example = processor(
            text=[self.template],
            images=[image],
            return_tensors="pt",
            return_mm_token_type_ids=True,
        )
        self.prefix = example.input_ids[0]
        self.types = example.mm_token_type_ids
        self.grid = example.image_grid_thw[0]
        self.pad = processor.tokenizer.pad_token_id
        image_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.image_tokens = int((self.prefix == image_id).sum())
        merge = processor.image_processor.merge_size
        assert self.image_tokens == int(self.grid.prod()) // merge**2
        assert int((self.types != 0).sum()) == self.image_tokens

        if instruction_data is None:
            with TRAIN.open(newline="") as handle:
                first = next(csv.DictReader(handle))
            assert first["dish_id"] == self.dishes[0]
            answer = {
                key: round(float(first[col]), 1) for key, col in zip(FIELDS, NUTRIENTS)
            }
        else:
            answer = json.loads(instruction_data.read_text())["answers"][self.dishes[0]]
        joint = processor(
            text=[
                self.template + json.dumps(answer, ensure_ascii=False) + "<|im_end|>"
            ],
            images=[image],
            return_tensors="pt",
        ).input_ids[0]
        assert torch.equal(
            joint, torch.cat((self.prefix, torch.tensor(self.answers[0])))
        )
        assert all(a[-1] == processor.tokenizer.eos_token_id for a in self.answers)


def write_json(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main(
    *, prompt=PROMPT, instruction_data=DATA, experiment=HERE, adapter="ingredients_lora"
):
    parser = argparse.ArgumentParser(
        description="Fine-tune a Qwen3.5 language adapter on one meal photo per training dish."
    )
    parser.add_argument("--model", type=Path, default=HERE / "base_model")
    parser.add_argument(
        "--output", type=Path, default=experiment / "adapters" / adapter
    )
    parser.add_argument(
        "--log-dir", type=Path, default=experiment / "results/lora_training"
    )
    parser.add_argument("--microbatch-size", type=int, default=4)
    args = parser.parse_args()
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    if 16 % world or (16 // world) % args.microbatch_size:
        raise ValueError(
            "Microbatch and world size must divide the effective batch of 16"
        )
    processor = load_processor(args.model)
    data = Qwen35Batches(processor, prompt, instruction_data)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
    )
    model.config.text_config.use_cache = False
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=TARGETS,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    trainables = [p for p in model.parameters() if p.requires_grad]
    train_names = [k for k, p in model.named_parameters() if p.requires_grad]
    assert trainables and all(
        "language_model" in k and "lora_" in k for k in train_names
    )
    kernels = {
        m.chunk_gated_delta_rule.__module__
        for m in model.modules()
        if hasattr(m, "chunk_gated_delta_rule")
    }
    if not all(s.startswith("fla.") for s in kernels) or not kernels:
        raise RuntimeError(
            f"Training requires the FLA chunked gated-delta kernel; found {kernels}"
        )
    epochs = 2
    batch_size = 16
    n = len(data.dishes)
    total_steps = epochs * math.ceil(n / batch_size)
    opt = torch.optim.AdamW(trainables, lr=1e-4, weight_decay=0.01, fused=True)
    if rank == 0:
        args.log_dir.mkdir(parents=True, exist_ok=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if (args.log_dir / "completed.json").exists():
            raise FileExistsError("Choose a fresh directory for a new training run")
        t, p = model.get_nb_trainable_parameters()
        config = dict(
            model="Qwen/Qwen3.5-9B",
            base_model=str(args.model.resolve()),
            base_config_sha256=hashlib.sha256(
                (args.model / "config.json").read_bytes()
            ).hexdigest(),
            training_manifest_sha256=hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
            instruction_data_sha256=(
                hashlib.sha256(instruction_data.read_bytes()).hexdigest()
                if instruction_data is not None
                else None
            ),
            training_dishes=n,
            epochs=epochs,
            batch_size=batch_size,
            total_steps=total_steps,
            seed=42,
            world_size=world,
            per_device_microbatch=args.microbatch_size,
            normal_gradient_accumulation=(16 // world) // args.microbatch_size,
            prompt=data.prompt,
            rendered_chat=data.template,
            enable_thinking=False,
            input_side=IMAGE_SIZE,
            patch_grid=data.grid.tolist(),
            vision_tokens=data.image_tokens,
            prefix_tokens=len(data.prefix),
            training_target_decimals=1,
            supervised_tokens="assistant JSON and im_end",
            max_response_tokens=max(map(len, data.answers)),
            processor_class=type(processor.image_processor).__name__,
            lora_r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            lora_target=TARGETS,
            trainable_parameters=t,
            total_parameters=p,
            optimizer="AdamW",
            lr=1e-4,
            decay=0.01,
            schedule="5% linear warmup then cosine",
            gradient_clip=1.0,
            precision="bfloat16",
            base_attention="sdpa",
            delta_attention=sorted(kernels),
            torch=torch.__version__,
            transformers=transformers.__version__,
            peft=peft.__version__,
            gpu=torch.cuda.get_device_name(device),
            gradient_checkpointing="nonreentrant",
        )
        write_json(args.log_dir / "config.json", config)
        (args.log_dir / "steps.jsonl").write_text("")
        print(json.dumps(config), flush=True)
    forward = (
        DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)
        if world > 1
        else model
    )
    torch.manual_seed(42 + rank)
    start = time.monotonic()
    step = 0
    for epoch in range(1, epochs + 1):
        order = torch.randperm(
            n, generator=torch.Generator().manual_seed(42 + epoch - 1)
        ).tolist()
        epoch_loss = 0.0
        epoch_tokens = 0
        seen = 0
        forward.train()
        for offset in range(0, n, batch_size):
            global_indices = order[offset : offset + batch_size]
            indices = global_indices[rank::world]
            token_count = sum(len(data.answers[i]) for i in global_indices)
            total_loss = torch.zeros((), device=device, dtype=torch.float32)
            step += 1
            lr = compute_lr(step, total_steps, 1e-4)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            # Sort within each rank's effective batch to reduce padding in long ingredient lists.
            indices.sort(key=lambda i: len(data.answers[i]))
            for begin in range(0, len(indices), args.microbatch_size):
                micro = indices[begin : begin + args.microbatch_size]
                batch, labels = data.batch(micro, device)
                seen += len(micro)
                last = begin + len(micro) == len(indices)
                sync = nullcontext() if world == 1 or last else forward.no_sync()
                with sync:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits = forward(**batch, use_cache=False).logits
                        loss = F.cross_entropy(
                            logits.flatten(0, 1).float(),
                            labels.flatten(),
                            reduction="sum",
                        )
                    (loss * world / token_count).backward()
                total_loss += loss.detach()
                del logits, loss, batch, labels
            grad = torch.nn.utils.clip_grad_norm_(
                trainables, 1.0, error_if_nonfinite=True
            )
            if step == 1 and grad.item() == 0:
                raise RuntimeError(
                    "The first assistant-only loss produced zero adapter gradients"
                )
            opt.step()
            if world > 1:
                dist.all_reduce(total_loss)
            if rank == 0:
                loss_value = total_loss.item()
                epoch_loss += loss_value
                epoch_tokens += token_count
                record = dict(
                    epoch=epoch,
                    step=step,
                    examples=offset + len(global_indices),
                    loss=loss_value / token_count,
                    epoch_avg_loss=epoch_loss / epoch_tokens,
                    lr=lr,
                    grad_norm=grad.item(),
                    seconds=round(time.monotonic() - start, 2),
                    peak_gpu_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                )
                with (args.log_dir / "steps.jsonl").open("a") as file:
                    file.write(json.dumps(record, allow_nan=False) + "\n")
                if step == 1 or step % 10 == 0 or offset + len(global_indices) == n:
                    print(json.dumps(record), flush=True)
        coverage = torch.tensor(seen, device=device)
        if world > 1:
            dist.all_reduce(coverage)
        assert coverage.item() == n
        if rank == 0:
            dest = args.output if epoch == epochs else args.log_dir / "adapter_epoch_1"
            model.save_pretrained(dest, safe_serialization=True)
            write_json(
                args.log_dir / f"epoch_{epoch}.json",
                dict(
                    dishes_seen=coverage.item(),
                    last_step=step,
                    mean_assistant_cross_entropy=epoch_loss / epoch_tokens,
                ),
            )
        if world > 1:
            dist.barrier()
    if rank == 0:
        write_json(
            args.log_dir / "completed.json",
            dict(
                steps=step,
                dish_exposures=n * epochs,
                epochs=epochs,
                adapter=str(args.output.resolve()),
                elapsed_seconds=time.monotonic() - start,
                peak_rank0_gpu_gib=torch.cuda.max_memory_allocated(device) / 2**30,
            ),
        )
    data.pool.shutdown()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
