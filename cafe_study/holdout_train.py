"""Train independently initialized variants using only the designated training rows."""

import argparse
import os
import time
from types import SimpleNamespace
import torch
from holdout import SPECS, SPLIT, weights, output, rows, SCRATCH
from extensions import MASKED
from train_qwen import train
from items_protocol import TASK


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=SPECS)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--no-checkpoint", action="store_true")
    p.add_argument("--rank0-adam", action="store_true")
    args = p.parse_args()
    name = args.name
    args.task, mode, mask = SPECS[name]
    assert mode not in ("base", "resnet") and MASKED == mask
    args.items = name in ("q_items", "q_items_raw")
    args.study = SimpleNamespace(
        name=name,
        mask=mask,
        weights=weights(name),
        out=output(name),
        lock=SPLIT / "lock.json",
    )
    required = ["rgb"]
    if args.task == "joint":
        required.append("mask" if mask else "raw")
    if args.task == "sensor":
        required.append("sensor")
    needs = [SCRATCH / "cache" / (view + ".json") for view in required] + (
        [TASK] if args.items else []
    )
    start = time.monotonic()
    for path in needs:
        while not path.is_file():
            if time.monotonic() - start > 1800:
                raise TimeoutError(path)
            time.sleep(3)
    assert rows("train") and rows("joint_train")
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("LOCAL_RANK", 0))
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    torch.set_num_threads(2)
    if world > 1:
        torch.distributed.init_process_group("nccl", device_id=dev)
    print(
        "Starting",
        name,
        "model",
        mode,
        "gpu",
        torch.cuda.get_device_name(dev),
        "free GB",
        torch.cuda.mem_get_info()[0] / 1e9,
    )
    train(mode, args, dev, rank, world)
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
