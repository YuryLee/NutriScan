"""Train a fresh direct five-target Qwen3.5-9B adapter on two source cohorts."""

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
import torch
import torch.distributed as dist
import torch.nn.functional as F
import transformers
from torch.nn.parallel import DistributedDataParallel
from transformers import Qwen3_5ForConditionalGeneration

HERE = Path(__file__).resolve().parent
VLM = HERE.parents[1]
TRAIN = HERE.parent / "manifests/train_joint.csv"
TEST = HERE.parent / "manifests/test_all.csv"
BASE = VLM / "ingredient_qwen35/base_model"
LOG = HERE / "training"
ADAPTER = HERE / "adapter"
sys.path[:0] = [str(VLM / "ingredient_qwen35"), str(VLM), str(VLM / "scripts")]
from protocol import FIELDS, IMAGE_SIZE, PROMPT, prepare_image
from train_ingredients import TARGETS, write_json
from train_lora import NUTRIENTS, MealBatches, compute_lr, load_examples
from q35_protocol import load_processor, render_prompt


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class JointBatches(MealBatches):
    """Use each frozen manifest path for the shared Nutrition5k image/answer pipeline."""

    def __init__(self, processor):
        self.processor = processor
        self.dishes, self.answers, self.prompt = load_examples(
            TRAIN, processor.tokenizer
        )
        with TRAIN.open(newline="") as file:
            rows = list(csv.DictReader(file))
        with TEST.open(newline="") as file:
            heldout = list(csv.DictReader(file))
        assert self.dishes == [r["dish_id"] for r in rows]
        assert set(self.dishes).isdisjoint(r["dish_id"] for r in heldout)
        self.domains = {
            domain: sum(r["domain"] == domain for r in rows)
            for domain in sorted({r["domain"] for r in rows})
        }
        if (
            self.domains.get("cafe1") != 2595
            or self.domains.get("dfood", 0) <= 0
            or len(self.domains) != 2
        ):
            raise ValueError(f"Unexpected joint training domains: {self.domains}")
        self.paths = [Path(r["image_path"]) for r in rows]
        if not all(p.is_absolute() and p.is_file() for p in self.paths):
            raise FileNotFoundError("Missing joint training image")
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.template = render_prompt(processor, PROMPT)
        image = self.image(0)
        example = processor(
            text=[self.template],
            images=[image],
            return_mm_token_type_ids=True,
            return_tensors="pt",
        )
        self.prefix = example.input_ids[0]
        self.types = example.mm_token_type_ids
        self.grid = example.image_grid_thw[0]
        self.pad = processor.tokenizer.pad_token_id
        image_tokens = int((self.prefix == processor.image_token_id).sum())
        assert image_tokens == int(self.types.eq(1).sum()) == 100
        answer = dict(zip(FIELDS, [round(float(rows[0][col]), 1) for col in NUTRIENTS]))
        joined = processor(
            text=[self.template + json.dumps(answer) + "<|im_end|>"],
            images=[image],
            return_tensors="pt",
        )
        assert torch.equal(
            joined.input_ids[0], torch.cat([self.prefix, torch.tensor(self.answers[0])])
        )
        assert self.prompt == PROMPT and all(
            a[-1] == processor.tokenizer.eos_token_id for a in self.answers
        )

    def image(self, index):
        return prepare_image(self.paths[index])


def split_batches(order, world):
    """Move a few examples one step later if the last DDP batch would leave a rank idle."""
    batches = [order[start : start + 16] for start in range(0, len(order), 16)]
    if len(batches[-1]) < world:
        required = world - len(batches[-1])
        batches[-1] = batches[-2][-required:] + batches[-1]
        batches[-2] = batches[-2][:-required]
    assert [x for batch in batches for x in batch] == order
    assert all(world <= len(batch) <= 16 for batch in batches)
    return batches


def main():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 4:
        raise ValueError("Run with 4 CUDA ranks (global batch 16).")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    dist.init_process_group("nccl", device_id=device)
    if (LOG / "completed.json").exists() or (LOG / "steps.jsonl").exists():
        raise FileExistsError("The training directory already contains a run")
    processor = load_processor(BASE)
    data = JointBatches(processor)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        BASE,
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
    params = [p for p in model.parameters() if p.requires_grad]
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names and all("language_model" in n and "lora_" in n for n in names)
    kernels = {
        m.chunk_gated_delta_rule.__module__
        for m in model.modules()
        if hasattr(m, "chunk_gated_delta_rule")
    }
    assert kernels and all(x.startswith("fla.") for x in kernels)
    n = len(data.dishes)
    epochs = 2
    steps = epochs * math.ceil(n / 16)
    nparams, total = model.get_nb_trainable_parameters()
    assert nparams == 43278336
    if rank == 0:
        LOG.mkdir(exist_ok=True)
        config = dict(
            model="Qwen/Qwen3.5-9B",
            base_dir=str(BASE),
            base_config_sha256=sha256(BASE / "config.json"),
            initialization="fresh LoRA on public Qwen3.5-9B weights",
            training_manifest=str(TRAIN),
            training_manifest_sha256=sha256(TRAIN),
            evaluation_manifest_sha256=sha256(TEST),
            domain_counts=data.domains,
            epochs=epochs,
            steps=steps,
            global_batch_size=16,
            world_size=world,
            seed=42,
            batch_tail_rule="When fewer than four samples remain, move exactly enough from the preceding batch so each rank has at least one. No repeated or dropped examples.",
            input_side=IMAGE_SIZE,
            processed_side=320,
            vision_tokens=100,
            prompt=PROMPT,
            rendered_chat=data.template,
            enable_thinking=False,
            lora_rank=16,
            lora_alpha=32,
            lora_dropout=0,
            target_modules=TARGETS,
            trainable_parameters=nparams,
            total_parameters=total,
            optimizer="AdamW",
            maximum_learning_rate=1e-4,
            weight_decay=0.01,
            schedule="5% linear warmup then cosine",
            loss="assistant JSON and EOS only, token-normalized",
            clip=1.0,
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            peft=peft.__version__,
            dtype="bfloat16",
            kernels=sorted(kernels),
            gpu=torch.cuda.get_device_name(device),
        )
        write_json(LOG / "config.json", config)
        print(json.dumps(config), flush=True)
    ddp = DistributedDataParallel(
        model, device_ids=[local_rank], broadcast_buffers=False
    )
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01, fused=True)
    torch.manual_seed(42 + rank)
    started = time.monotonic()
    step = 0
    for epoch in range(1, epochs + 1):
        order = torch.randperm(
            n, generator=torch.Generator().manual_seed(41 + epoch)
        ).tolist()
        seen = 0
        epoch_loss = 0.0
        epoch_tokens = 0
        ddp.train()
        for indices in split_batches(order, world):
            step += 1
            chunk = indices[rank::world]
            chunk.sort(key=lambda i: len(data.answers[i]))
            inputs, labels = data.batch(chunk, device)
            count = sum(len(data.answers[i]) for i in indices)
            lr = compute_lr(step, steps, 1e-4)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = ddp(**inputs, use_cache=False).logits
                loss = F.cross_entropy(
                    logits.flatten(0, 1).float(), labels.flatten(), reduction="sum"
                )
            (loss * world / count).backward()
            grad = torch.nn.utils.clip_grad_norm_(
                params, 1.0, error_if_nonfinite=True
            ).item()
            if step == 1 and grad == 0:
                raise RuntimeError("Zero initial gradient")
            optimizer.step()
            agg = loss.detach()
            dist.all_reduce(agg)
            seen += len(chunk)
            if rank == 0:
                epoch_loss += agg.item()
                epoch_tokens += count
                record = dict(
                    epoch=epoch,
                    step=step,
                    global_batch=len(indices),
                    loss=agg.item() / count,
                    grad_norm=grad,
                    lr=lr,
                    elapsed=round(time.monotonic() - started, 1),
                )
                with (LOG / "steps.jsonl").open("a") as f:
                    f.write(json.dumps(record, allow_nan=False) + "\n")
                if step == 1 or step % 25 == 0:
                    print(json.dumps(record), flush=True)
            del logits, loss, agg, inputs, labels
        coverage = torch.tensor(seen, device=device)
        dist.all_reduce(coverage)
        assert coverage.item() == n
        if rank == 0:
            report = dict(
                epoch=epoch,
                seen=n,
                mean_cross_entropy=epoch_loss / epoch_tokens,
                step=step,
            )
            write_json(LOG / f"epoch_{epoch}.json", report)
            print(json.dumps(report), flush=True)
            if epoch == epochs:
                model.save_pretrained(ADAPTER, safe_serialization=True)
                write_json(
                    LOG / "completed.json",
                    dict(
                        epochs=epochs,
                        steps=step,
                        exposures=epochs * n,
                        elapsed=time.monotonic() - started,
                        adapter_sha256=sha256(ADAPTER / "adapter_model.safetensors"),
                    ),
                )
        dist.barrier()
    data.pool.shutdown()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
