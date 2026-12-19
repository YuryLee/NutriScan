"""Café 1 Qwen3.5-9B, matched training schedule and nested visual ablations."""

import argparse
import datetime
import json
import math
import os
import time

import peft
import torch
import torch.distributed as dist
import torch.nn.functional as F

from cohort import SEED, RUN, manifest, digest, dump, save_csv
from extensions import EXT, train_path
from criteria import read_json, locations
from vision import (
    BASE_MODEL,
    CACHE,
    model_load,
    load_processor,
    PROMPT,
)
from extra_views import collate, get_images, get_cache
from items_protocol import EXP, TASK, PROMPT as ITEM_PROMPT
from vision import batch
from train_ingredients import TARGETS
from train_lora import load_examples

EPOCHS = 15
BATCH = 32
MODES = ("language", "merger", "top4", "full")
LRS = {"language": 1.0e-4, "merger": 1.0e-5, "top4": 2.0e-6, "full": 2.0e-6}


def setup(mode, device):
    assert mode in MODES
    raw = model_load(device)
    kernels = {
        m.chunk_gated_delta_rule.__module__
        for m in raw.modules()
        if hasattr(m, "chunk_gated_delta_rule")
    }
    assert kernels and all(k.startswith("fla.") for k in kernels), kernels
    torch.manual_seed(SEED)
    wrapped = peft.get_peft_model(
        raw,
        peft.LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            target_modules=TARGETS,
            task_type="CAUSAL_LM",
        ),
    )
    vision = raw.model.visual
    groups = {"language": [p for p in raw.parameters() if p.requires_grad]}
    assert sum(p.numel() for p in groups["language"]) == 43278336
    if mode != "language":
        vision.merger.float().requires_grad_(True)
        groups["merger"] = list(vision.merger.parameters())
    if mode == "top4":
        groups["top4"] = list(
            vision.blocks[-4:].float().requires_grad_(True).parameters()
        )
    elif mode == "full":
        # The merger keeps its own learning rate. Include patch and position embeddings.
        vision.float().requires_grad_(True)
        groups["full"] = [
            p for n, p in vision.named_parameters() if not n.startswith("merger.")
        ]
        assert len(vision.blocks) == 27
        assert sum(p.numel() for p in groups["full"]) == 415891440
        assert set(vision.parameters()) == set(groups["full"] + groups["merger"])
    trainables = {k: p for k, p in raw.named_parameters() if p.requires_grad}
    assert all(p.dtype == torch.float32 for p in trainables.values())
    assert sum(len(v) for v in groups.values()) == len(trainables)
    return wrapped, raw, groups, trainables


def load_weights(params, p):
    state = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    assert params.keys() == state.keys()
    with torch.no_grad():
        for name, tensor in params.items():
            tensor.copy_(state[name])


class Batches:
    def __init__(self, mode, raw, proc, device, task="rgb", items=False, study=None):
        self.device, self.mode, self.raw = device, mode, raw
        self.items = items
        self.task = task
        self.views = 2 if task == "sensor" else 1
        self.use_pixels = mode == "full" or study is not None
        if study:
            from holdout_cache import get
            from holdout import rows

            data = get("rgb")
            meta = dict(grid=[1, 20, 20])
            expected = len(rows("joint_train" if task == "joint" else "train"))
        else:
            meta = json.loads(
                (
                    CACHE / ("pixels.json" if mode == "full" else "ready.json")
                ).read_text()
            )
            assert meta["train_sha256"] == digest(manifest("train")) and meta[
                "base_sha256"
            ] == digest(BASE_MODEL / "config.json")
            p = CACHE / {"top4": "early.pt", "full": "pixels.pt"}.get(mode, "late.pt")
            data = torch.load(p, mmap=True, map_location="cpu", weights_only=True)
            expected = 4258 if task == "joint" else 2595
        self.keys, self.answers, prompt = load_examples(
            train_path(task), proc.tokenizer, TASK if items else None
        )
        assert (
            prompt == (ITEM_PROMPT if items else PROMPT) and len(self.keys) == expected
        )
        self.n_rgb = len(data["ids"])
        assert self.keys[: self.n_rgb] == data["ids"]
        if task != "rgb":
            if study:
                extra = get(
                    "sensor" if task == "sensor" else ("mask" if study.mask else "raw")
                )
                extra["values"] = extra["pixels"]
            elif items:
                cache = EXP / "cache/joint_pixels.pt"
                assert read_json(cache.with_suffix(".json")) == read_json(
                    EXT / "joint_pixels.json"
                )
                extra = torch.load(
                    cache, mmap=True, map_location="cpu", weights_only=True
                )
            else:
                extra = get_cache(task, mode)
            assert extra["ids"] == (
                self.keys[self.n_rgb :] if task == "joint" else self.keys
            )
            self.extra = extra["values"]
        self.collate = (
            (lambda p, xs: batch(p, [x[0] for x in xs], ITEM_PROMPT))
            if items
            else collate
        )
        ins = self.collate(proc, [get_images(self.keys[0], task)])
        if self.use_pixels:
            self.primary = data["pixels"]
            self.grid = ins.image_grid_thw[:1].to(device)
            assert self.grid.tolist() == [meta["grid"]]
            assert torch.equal(self.primary[0], ins.pixel_values[:400].bfloat16())
        else:
            self.primary = data["features"]
            self.vpos = [v.to(device) for v in data["positions"]]
        prefix = ins.input_ids[0]
        self.n = len(prefix)
        idx = prefix.eq(proc.image_token_id).nonzero().flatten()
        self.slots = idx.to(device)
        assert len(idx) == 100 * self.views
        self.lengths = list(map(len, self.answers))
        self.width = max(self.lengths)
        tokens = torch.full(
            (len(self.keys), self.n + self.width),
            proc.tokenizer.pad_token_id,
            dtype=torch.long,
        )
        tokens[:, : self.n] = prefix
        labels = torch.full((len(self.keys), self.width), -100, dtype=torch.long)
        for i, ans in enumerate(self.answers):
            assert ans[-1] == proc.tokenizer.eos_token_id
            labels[i, : len(ans)] = tokens[i, self.n : self.n + len(ans)] = (
                torch.tensor(ans)
            )
        types = F.pad(ins.mm_token_type_ids, (0, self.width))
        positions, _ = raw.model.get_rope_index(
            tokens[:1], image_grid_thw=ins.image_grid_thw, mm_token_type_ids=types
        )
        self.position = positions.to(device)
        self.tokens = tokens.to(device)
        self.compact_embeddings = None
        if study and os.environ.get("NUTRI_COMPACT_EMBEDDINGS") == "1":
            # Input embeddings are frozen and untied. Copy exactly the rows that
            # occur in this training set. Keep the full output vocabulary.
            embed = raw.get_input_embeddings()
            assert not embed.weight.requires_grad
            assert (
                raw.get_output_embeddings().weight.data_ptr() != embed.weight.data_ptr()
            )
            ids, remap = torch.unique(tokens, return_inverse=True)
            with torch.no_grad():
                self.compact_embeddings = embed(ids.to(device)).contiguous()
                self.remapped = remap.to(device)
                assert torch.equal(
                    F.embedding(self.remapped[0], self.compact_embeddings),
                    embed(self.tokens[0]),
                )
                embed.cpu()
                torch.cuda.empty_cache()
        self.labels = labels.to(device)
        self.proc = proc
        # Right padding is strictly after all scored tokens in the causal model.
        self.keep = torch.arange(self.n - 1, self.n + self.width - 1, device=device)

    def visual(self, indices):
        tower = self.raw.model.visual
        b = len(indices) * self.views
        if self.task == "sensor":
            v = torch.stack(
                [self.primary[indices], self.extra[indices]], dim=1
            ).flatten(0, 1)
        elif self.task == "joint":
            v = torch.stack(
                [
                    self.primary[i] if i < self.n_rgb else self.extra[i - self.n_rgb]
                    for i in indices
                ]
            )
        else:
            v = self.primary[indices]
        h = v.flatten(0, 1).to(self.device)
        if self.use_pixels:
            out = tower(h, grid_thw=self.grid.repeat(b, 1), return_dict=True)
            return out.pooler_output.view(len(indices), 100 * self.views, -1)
        if self.mode == "top4":
            cu = torch.arange(b + 1, dtype=torch.int32, device=self.device) * 400
            pos = tuple(v.repeat(b, 1) for v in self.vpos)
            for blk in tower.blocks[-4:]:
                h = blk(h, cu_seqlens=cu, position_embeddings=pos)
        return tower.merger(h).view(len(indices), 100 * self.views, -1)

    def forward(self, indices):
        b = len(indices)
        width = max(self.lengths[i] for i in indices) if self.items else self.width
        if self.compact_embeddings is None:
            embeds = self.raw.get_input_embeddings()(
                self.tokens[indices, : self.n + width]
            )
        else:
            embeds = F.embedding(
                self.remapped[indices, : self.n + width], self.compact_embeddings
            )
        images = self.visual(indices)
        # Preserve the boundary tokens between the RGB and depth image spans.
        z = embeds.index_copy(1, self.slots, images.to(embeds.dtype))
        y = self.labels[indices, :width]
        out = self.raw(
            inputs_embeds=z,
            position_ids=self.position[:, :, : self.n + width].expand(-1, b, -1),
            logits_to_keep=self.keep[:width],
            use_cache=False,
            return_dict=True,
        )
        return F.cross_entropy(
            out.logits.flatten(0, 1).float(), y.flatten(), reduction="sum"
        )

    @torch.no_grad()
    def check(self):
        # Check the direct photo path and the cached path before any optimization.
        self.raw.eval()
        check_ids = [0, self.n_rgb if self.task == "joint" else 1]
        x = self.collate(
            self.proc, [get_images(self.keys[i], self.task) for i in check_ids]
        ).to(self.device)
        actual = self.raw.model.visual(
            x.pixel_values.bfloat16(), grid_thw=x.image_grid_thw, return_dict=True
        )
        embeds = actual.pooler_output.view(2, 100 * self.views, -1)
        approx = self.visual(check_ids)
        diff = embeds.float() - approx.float()
        ratio = diff.norm() / embeds.float().norm()
        assert ratio.item() < 0.025, ratio.item()
        assert torch.equal(self.tokens[check_ids, : self.n], x.input_ids)
        typ = F.pad(x.mm_token_type_ids, (0, self.width))
        pos, _ = self.raw.model.get_rope_index(
            self.tokens[check_ids],
            image_grid_thw=x.image_grid_thw,
            mm_token_type_ids=typ,
        )
        assert torch.equal(pos, self.position.expand(-1, 2, -1))
        self.raw.train()
        return ratio.item()


def reduce_gradients(params, world, central=False):
    if world == 1:
        return
    # Sum per-rank contributions divided by the entire global batch's supervised token count.
    buf = []
    count = 0
    for p in params:
        if p.grad is None:
            raise RuntimeError("Unused trainable parameter")
        buf.append(p.grad)
        count += p.numel()
        if count >= 12_000_000 or p is params[-1]:
            flat = torch._utils._flatten_dense_tensors(buf)
            if central:
                dist.reduce(flat, dst=0)
            else:
                dist.all_reduce(flat)
            torch._foreach_copy_(
                buf, list(torch._utils._unflatten_dense_tensors(flat, buf))
            )
            count = 0
            buf = []


@torch.no_grad()
def sync_parameters(params):
    # Distribute the updated FP32 weights, keeping one copy of Adam's moments.
    buf = []
    count = 0
    for p in params:
        buf.append(p)
        count += p.numel()
        if count >= 12_000_000 or p is params[-1]:
            flat = torch._utils._flatten_dense_tensors(buf)
            dist.broadcast(flat, src=0)
            torch._foreach_copy_(
                buf, list(torch._utils._unflatten_dense_tensors(flat, buf))
            )
            buf = []
            count = 0


def atomic_save(path, value):
    tmp = path.with_suffix(".part")
    torch.save(value, tmp)
    tmp.replace(path)


def train(mode, args, device, rank, world):
    task = args.task
    study = getattr(args, "study", None)
    if study:
        weights, out = study.weights, study.out
    else:
        weights, out = locations(task, mode)
        if args.items:
            assert task == "joint" and mode == "full" and EXT.name == "balanced"
            weights, out = weights.with_name(EXP.name), EXP
        if task == "rgb":
            out = RUN / mode
    if (out / "completed.json").is_file():
        return
    out.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    model, raw, groups, params = setup(mode, device)
    proc = load_processor(BASE_MODEL)
    data = Batches(mode, raw, proc, device, task, args.items, study)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        err = data.check()
    if not args.no_checkpoint:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    trainable = list(params.values())
    central = args.rank0_adam and world > 1
    opt = torch.optim.Adam(
        [{"params": ps, "lr": LRS[n]} for n, ps in groups.items()], fused=True
    )
    cfg = dict(
        mode=mode,
        task=task,
        visual_tokens=100 * data.views,
        cache_relative_error=err,
        seed=SEED,
        epochs=EPOCHS,
        batch=BATCH,
        world=world,
        microbatch=args.microbatch,
        autocast="bf16",
        optimizer="Adam",
        grad_clip=1.0,
        gradient_checkpoint=not args.no_checkpoint,
        objective="token CE on JSON and EOS, local sums divided by global token count",
        training_sha256=digest(train_path(task)),
        split_lock=digest(study.lock if study else EXT / "split/lock.json"),
        base_sha256=digest(BASE_MODEL / "config.json"),
        peft_version=peft.__version__,
        torch=torch.__version__,
        lora_r=16,
        lora_alpha=32,
        target=TARGETS,
        learning_rates={n: LRS[n] for n in groups},
        counts={n: sum(p.numel() for p in ps) for n, ps in groups.items()},
        rank0_adam=central,
    )
    if study:
        cfg.update(protocol="validation_only", variant=study.name, mask=study.mask)
    if args.items:
        cfg.update(
            prompt=ITEM_PROMPT,
            answers_sha256=digest(TASK),
            max_tokens=data.width,
            objective="Token CE on food name and gram JSON plus EOS, no meal totals",
        )
    if rank == 0:
        print("started", mode, cfg["counts"], "image feature relerr", err, flush=True)
        dump(out / "config.json", cfg)
    history = []
    if (weights / "resume.pt").exists():
        obj = torch.load(
            weights / "resume.pt", map_location="cpu", weights_only=True, mmap=True
        )
        assert obj["mode"] == mode
        if study:
            assert obj["study"] == (study.name, cfg["split_lock"])
        history = obj["history"]
        load_weights(params, weights / f"epoch_{len(history):02d}.pt")
        if not central or rank == 0:
            opt.load_state_dict(obj["opt"])
        del obj
        if rank == 0:
            print("resume", len(history), flush=True)
    # All frozen weights are read from the same checkpoint. Ensure identical LoRA tensors.
    if world > 1:
        for p in trainable:
            dist.broadcast(p.data, 0)
    raw.train()
    torch.cuda.reset_peak_memory_stats(device)
    for ep in range(len(history) + 1, EPOCHS + 1):
        order = torch.randperm(
            len(data.keys), generator=torch.Generator().manual_seed(SEED + ep - 1)
        ).tolist()
        start = time.monotonic()
        ntokens = 0
        loss_sum = 0.0
        for step, offset in enumerate(range(0, len(order), BATCH), 1):
            global_ids = order[offset : offset + BATCH]
            local = global_ids[rank::world]
            count = sum(data.lengths[i] for i in global_ids)
            ntokens += count
            opt.zero_grad(set_to_none=True)
            losses = torch.zeros((), device=device)
            offset2 = 0
            while offset2 < len(local):
                group = local[offset2 : offset2 + args.microbatch]
                if args.items:
                    while (
                        len(group) > 1
                        and max(data.lengths[i] for i in group) * len(group) > 1240
                    ):
                        group = group[:-1]
                offset2 += len(group)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = data.forward(group)
                (loss / count).backward()
                losses += loss.detach()
                del loss
            if not local:
                # 2595 % 32 == 3: an idle rank contributes zero on the last step.
                for p in trainable:
                    p.grad = torch.zeros_like(p)
            reduce_gradients(trainable, world, central)
            if world > 1:
                dist.all_reduce(losses)
            if step == 1 and ep == 1 and rank == 0:
                norms = {
                    k: float(torch.stack([p.grad.norm() for p in ps]).norm())
                    for k, ps in groups.items()
                }
                assert all(v > 0 for v in norms.values())
                dump(out / "initial_grad_norms.json", norms)
                print("gradients", norms, flush=True)
                if mode == "full":
                    tower = raw.model.visual
                    parts = {
                        "patch_embed": tower.patch_embed,
                        "pos_embed": tower.pos_embed,
                        **{f"block_{j}": blk for j, blk in enumerate(tower.blocks)},
                        "merger": tower.merger,
                    }
                    part_norms = {
                        k: float(
                            torch.stack(
                                [p.grad.norm() for p in mod.parameters()]
                            ).norm()
                        )
                        for k, mod in parts.items()
                    }
                    assert all(v > 0 for v in part_norms.values())
                    dump(out / "vision_grad_norms.json", part_norms)
            if not central or rank == 0:
                gn = torch.nn.utils.clip_grad_norm_(
                    trainable, 1.0, error_if_nonfinite=True
                )
                opt.step()
            if central:
                sync_parameters(trainable)
            loss_sum += losses.item()
            if rank == 0 and (step in (1, 5, 82) or step % 20 == 0):
                print(
                    mode,
                    "epoch",
                    ep,
                    "step",
                    step,
                    "CE",
                    round(loss_sum / ntokens, 6),
                    "grad",
                    round(gn.item(), 4),
                    "sec",
                    round(time.monotonic() - start, 1),
                    "peakGiB",
                    round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
                    flush=True,
                )
        assert ntokens == sum(data.lengths) and step == math.ceil(
            len(data.keys) / BATCH
        )
        history.append(
            dict(
                epoch=ep,
                training_ce=loss_sum / ntokens,
                steps=step,
                tokens=ntokens,
                seconds=round(time.monotonic() - start, 2),
            )
        )
        if rank == 0:
            atomic_save(
                weights / f"epoch_{ep:02d}.pt",
                {n: p.detach().cpu() for n, p in params.items()},
            )
            save_csv(out / "training.csv", history)
            atomic_save(
                weights / "resume.pt",
                dict(
                    opt=opt.state_dict(),
                    history=history,
                    mode=mode,
                    **({"study": (study.name, cfg["split_lock"])} if study else {}),
                ),
            )
        if world > 1:
            dist.barrier()
    if rank == 0:
        dump(
            out / "completed.json",
            dict(
                epochs=EPOCHS,
                steps=EPOCHS * math.ceil(len(data.keys) / BATCH),
                exposures=EPOCHS * len(data.keys),
            ),
        )
    if world > 1:
        dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("rgb", "sensor", "joint"), default="rgb")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--items", action="store_true")
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument(
        "--rank0-adam",
        action="store_true",
        help="Sum gradients on rank 0, apply Adam there, broadcast each update.",
    )
    args = parser.parse_args()
    if args.task != "rgb":
        args.modes = [read_json(EXT / "strategy.json")["mode"]]
    rank, world = (
        int(os.environ.get("LOCAL_RANK", 0)),
        int(os.environ.get("WORLD_SIZE", 1)),
    )
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    if world > 1:
        dist.init_process_group(
            "nccl", device_id=device, timeout=datetime.timedelta(minutes=15)
        )
    import gc

    for mode in args.modes:
        print(rank, mode, "loading", flush=True)
        train(mode, args, device, rank, world)
        gc.collect()
        torch.cuda.empty_cache()
    if world > 1:
        dist.destroy_process_group()
