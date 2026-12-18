"""Independent workers evaluate each full RGB checkpoint on disjoint photo lists."""

import argparse
import gc
import time
from concurrent.futures import ThreadPoolExecutor
import torch
from cohort import RUN, dump, digest, read
from vision import BASE_MODEL, load_processor, batch
from extra_views import photo_for
from extensions import train_path, MASKED
from criteria import locations, read_json
from train_qwen import setup, load_weights, EPOCHS
from evaluate_qwen import wait_for
from items_protocol import EXP, TASK, PROMPT

SPLIT = RUN / "masked_joint/split"
SETS = ["cafe1", "cafe2", "dfood"]


@torch.inference_mode()
def generate(net, proc, batches, device, n):
    net.eval()
    eos = net.generation_config.eos_token_id
    stops = set([eos] if isinstance(eos, int) else eos or [])
    stops.add(proc.tokenizer.eos_token_id)
    records = []
    for keys, x in batches:
        for i in range(0, len(keys), n):
            inputs = {
                k: v[i * 400 : (i + n) * 400].to(device)
                if k == "pixel_values"
                else v[i : i + n].to(device)
                for k, v in x.items()
            }
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net.generate(
                    **inputs,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=384,
                    use_cache=True,
                    eos_token_id=sorted(stops),
                    pad_token_id=proc.tokenizer.pad_token_id,
                )
            answers = out[:, inputs["input_ids"].shape[1] :].tolist()
            for k, t in zip(keys[i : i + n], answers, strict=True):
                end = next((j for j, u in enumerate(t) if u in stops), len(t))
                text = proc.tokenizer.decode(
                    t[:end],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                records.append(
                    dict(dish_id=k, raw=text, ended=end < len(t), tokens=end)
                )
            if len(records) == len(answers):
                print(
                    "first",
                    len(answers),
                    records[0],
                    round(torch.cuda.max_memory_allocated(device) / 2**30, 1),
                    flush=True,
                )
    return records


def main(a):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    root = locations("joint", "full")[0].with_name(EXP.name)
    assert not MASKED
    wait_for(EXP / "config.json", 1200)
    cfg = read_json(EXP / "config.json")
    assert (
        cfg["training_sha256"]
        == digest(train_path("joint"))
        == digest(SPLIT / "joint_train.csv")
    )
    assert (
        cfg["mode"] == "full"
        and cfg["answers_sha256"] == digest(TASK)
        and cfg["prompt"] == PROMPT
    )
    proc = load_processor(BASE_MODEL)
    proc.tokenizer.padding_side = "left"
    tools, net, groups, params = setup("full", device)
    size = a.batch
    batches = []
    with ThreadPoolExecutor(5) as pool:
        for s in SETS:
            keys = [r["dish_id"] for r in read(SPLIT / (s + ".csv"))][a.shard :: 2]
            for i in range(0, len(keys), size):
                sub = keys[i : i + size]
                x = batch(proc, list(pool.map(photo_for, sub)), PROMPT)
                batches.append((sub, dict(x)))
            print("ready", s, len(keys), flush=True)
    for ep in a.epochs:
        p = root / f"epoch_{ep:02d}.pt"
        dest = EXP / f"predictions/{ep:02d}_{a.shard}.json"
        if dest.exists():
            continue
        wait_for(p, 3600)
        start = time.monotonic()
        print("begin", ep, flush=True)
        sha = digest(p)
        load_weights(params, p)
        while True:
            try:
                rows = generate(net, proc, batches, device, size)
                break
            except torch.cuda.OutOfMemoryError:
                if size <= 4:
                    raise
                size = size // 2
                print("reduce batch", size, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        elapsed = round(time.monotonic() - start, 1)
        dump(
            dest,
            dict(
                epoch=ep,
                shard=a.shard,
                inputs="RGB",
                sha256=sha,
                prompt=PROMPT,
                seconds=elapsed,
                batch=size,
                predictions=rows,
            ),
        )
        print(
            "end",
            ep,
            "seconds",
            elapsed,
            "samples",
            len(rows),
            "truncated",
            sum(not r["ended"] for r in rows),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=int, choices=[0, 1], required=True)
    p.add_argument("--batch", type=int, default=52)
    p.add_argument("--epochs", type=int, nargs="+", default=list(range(1, EPOCHS + 1)))
    main(p.parse_args())
