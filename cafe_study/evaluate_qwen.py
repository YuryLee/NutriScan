"""Evaluate fixed validation folds and exploratory test-selected checkpoints separately."""

import argparse
import gc
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from cohort import FIELDS, dump, digest
from vision import BASE_MODEL, load_processor
from extra_views import get_images, collate
from extensions import EXT, VAL, TEST, RANK, rows, path_of, train_path, MASKED
from criteria import metrics, scale_for, locations, read_json, choose, matrix
from train_qwen import MODES, setup, load_weights, EPOCHS
from scripts.evaluate import parse_response, FIELDS as KEYS


def wait_for(path, timeout):
    start = time.monotonic()
    while not path.is_file():
        if time.monotonic() - start > timeout:
            raise TimeoutError(str(path))
        time.sleep(4)


def photo_batches(proc, keys, limit, task, blank=False):
    result = []
    with ThreadPoolExecutor(6) as readers:
        for i in range(0, len(keys), limit):
            sub = keys[i : i + limit]
            x = collate(
                proc, list(readers.map(lambda d: get_images(d, task, blank), sub))
            )
            result.append((sub, dict(x)))
    return result


@torch.inference_mode()
def generate(net, proc, batches, device):
    net.eval()
    eos = net.generation_config.eos_token_id
    stops = set([eos] if isinstance(eos, int) else eos or [])
    stops.add(proc.tokenizer.eos_token_id)
    result = []
    for keys, ins in batches:
        inputs = {k: v.to(device) for k, v in ins.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = net.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=192,
                use_cache=True,
                eos_token_id=sorted(stops),
                pad_token_id=proc.tokenizer.pad_token_id,
            )
        for k, tokens in zip(
            keys, outputs[:, inputs["input_ids"].shape[1] :].tolist(), strict=True
        ):
            end = next((i for i, t in enumerate(tokens) if t in stops), len(tokens))
            text = proc.tokenizer.decode(
                tokens[:end],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            status, obj = parse_response(text)
            result.append(
                dict(
                    dish_id=k,
                    raw=text,
                    ended=end < len(tokens),
                    status=status,
                    **{f: obj[q] if obj else None for f, q in zip(FIELDS, KEYS)},
                )
            )
    return result


def main(a):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    task = a.task
    mode = a.mode if task == "rgb" else read_json(EXT / "strategy.json")["mode"]
    root, out = locations(task, mode)
    out.mkdir(exist_ok=True, parents=True)
    assert sum((a.test, a.rank_test, a.both_folds)) <= 1
    assert not a.also_validation or (a.test and not a.blank and not a.paired)
    if a.test:
        ep = read_json(out / "test_selection.json")["epoch"]
        if a.use_validation:
            ep = read_json(out / "selection.json")["epoch"]
        if a.paired:
            assert task == "rgb"
            ep = read_json(out / "paired_selection.json")["epoch"]
        schedule = [ep]
        if a.also_validation:
            schedule = sorted({ep, read_json(out / "selection.json")["epoch"]})
        splits = TEST[task] if not a.splits else a.splits
        assert set(splits) <= set(TEST[task])
    else:
        assert not a.blank and not a.paired
        schedule = a.epochs or list(range(1, EPOCHS + 1))
        splits = RANK[task] if a.rank_test else VAL[task]
        if a.both_folds:
            splits = RANK[task] + VAL[task]
    assert mode in MODES and (not a.blank or task == "sensor")
    cfgpath = (root if task == "rgb" else out) / "config.json"
    wait_for(cfgpath, a.timeout)
    cfg = read_json(cfgpath)
    assert cfg["training_sha256"] == digest(train_path(task)) and cfg["mode"] == mode
    if MASKED:
        from masked_inputs import check_lock

        assert task == "joint" and a.both_folds and cfg["split_lock"] == check_lock()
    sd = scale_for(task)
    proc = load_processor(BASE_MODEL)
    proc.tokenizer.padding_side = "left"
    tables = {s: rows(s) for s in splits}
    wrapped, net, groups, params = setup(mode, device)
    size = a.batch
    images = {}
    for ep in schedule:
        p = root / f"epoch_{ep:02d}.pt"
        wait_for(p, a.timeout)
        start = time.monotonic()
        sha = digest(p)
        loaded = False
        for s in splits:
            dest = out / (("blank_" if a.blank else "") + f"{s}_{ep:02d}.json")
            data = tables[s]
            if dest.is_file():
                rec = read_json(dest)
                assert rec["sha256"] == sha and rec["manifest"] == digest(path_of(s))
                assert rec["epoch"] == ep and rec["blank"] == a.blank
            else:
                if not loaded:
                    load_weights(params, p)
                    loaded = True
                if s not in images:
                    images[s] = photo_batches(
                        proc, [r["dish_id"] for r in data], size, task, a.blank
                    )
                while True:
                    try:
                        preds = generate(net, proc, images[s], device)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if size <= 8:
                            raise
                        size = max(8, size // 2)
                    gc.collect()
                    torch.cuda.empty_cache()
                    print("Reduced evaluation batch", size, flush=True)
                    images.clear()
                    images[s] = photo_batches(
                        proc, [r["dish_id"] for r in data], size, task, a.blank
                    )
                assert [v["dish_id"] for v in preds] == [r["dish_id"] for r in data]
                rec = dict(
                    task=task,
                    mode=mode,
                    epoch=ep,
                    sha256=sha,
                    manifest=digest(path_of(s)),
                    batch=size,
                    blank=a.blank,
                    metrics=metrics(data, matrix(preds), sd),
                    predictions=preds,
                )
                dump(dest, rec)
            ms = rec["metrics"]
            print(
                task,
                mode,
                ep,
                s,
                "kcal",
                round(ms["calories"], 3),
                "mass",
                round(ms["mass"], 3),
                "score",
                round(ms["score"], 5),
                "invalid",
                ms["invalid"],
                "seconds",
                round(time.monotonic() - start, 1),
                "peak",
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
                flush=True,
            )
    if (
        not MASKED
        and not a.test
        and all(
            (out / f"{s}_{ep:02d}.json").exists() for ep in range(1, 16) for s in splits
        )
    ):
        for by_test in [True, False] if a.both_folds else [a.rank_test]:
            print("selected", choose(task, mode, by_test=by_test), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("rgb", "sensor", "joint"), default="rgb")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--then-mode", choices=MODES)
    parser.add_argument("--rank-test", action="store_true")
    parser.add_argument("--both-folds", action="store_true")
    parser.add_argument("--also-validation", action="store_true")
    parser.add_argument("--use-validation", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--blank", action="store_true")
    parser.add_argument("--epochs", type=int, nargs="+", choices=range(1, 16))
    parser.add_argument("--splits", nargs="+")
    parser.add_argument("--timeout", type=int, default=5400)
    parser.add_argument("--batch", type=int, default=40)
    args = parser.parse_args()
    main(args)
    if args.then_mode:
        assert args.task == "rgb"
        gc.collect()
        torch.cuda.empty_cache()
        args.mode = args.then_mode
        main(args)
