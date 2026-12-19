"""Sequence independent jobs on the GPUs vacated by the preceding training run."""

from pathlib import Path
import os
import sys
import subprocess
import time
from holdout import RUN, SPECS, output

here = Path(__file__).parent.resolve()
env = dict(
    os.environ,
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    NUTRI_COMPACT_EMBEDDINGS="1",
    NUTRI_MASK_STUDY="0",
)


def wait_until(p):
    while not p.exists():
        time.sleep(15)


def run(gpu, log, cmd, mask=False):
    print(time.ctime(), "launch", log, "GPU", gpu, flush=True)
    local = dict(env, CUDA_VISIBLE_DEVICES=gpu, NUTRI_MASK_STUDY=str(int(mask)))
    with (RUN / "logs" / (log + ".log")).open("a") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True, env=local)
    print(time.ctime(), "finished", log, flush=True)


def chain(gpu, first, names):
    wait_until(output(first) / "completed.json")
    time.sleep(12)
    for name in names:
        if (output(name) / "completed.json").exists():
            continue
        if "," in gpu:
            cmd = [
                "torchrun",
                "--standalone",
                "--nproc-per-node=" + str(len(gpu.split(","))),
                str(here / "holdout_train.py"),
                name,
                "--rank0-adam",
                "--microbatch",
                "3",
            ]
        else:
            cmd = [
                sys.executable,
                "-Bu",
                str(here / "holdout_train.py"),
                name,
                "--microbatch",
                "8",
            ]
        run(gpu, "train_" + name, cmd, SPECS[name][2])
        assert (output(name) / "completed.json").exists()


def evaluate(gpu):
    for n in ("q_d", "q_mask", "q_raw", "q_zero"):
        wait_until(output(n) / "evaluated.json")
    time.sleep(15)
    for n in ("q_a", "q_b", "q_c"):
        run(
            gpu,
            "eval_" + n,
            [sys.executable, "-Bu", str(here / "holdout_eval.py"), n, "--batch", "38"],
        )
    run(
        gpu,
        "eval_extensions",
        [
            sys.executable,
            "-Bu",
            str(here / "holdout_eval.py"),
            "q_items",
            "q_items_raw",
            "q_depth",
            "--batch",
            "28",
        ],
    )


if __name__ == "__main__":
    if sys.argv[1] == "eval":
        evaluate(sys.argv[2])
    else:
        chain(sys.argv[1], sys.argv[2], sys.argv[3:])
