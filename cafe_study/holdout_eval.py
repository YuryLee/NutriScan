"""Evaluate Qwen on validation only for each epoch and test only the locked model."""

import argparse
import fcntl
import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from PIL import Image
from cohort import FIELDS, dump, digest, manifest
from holdout import EPOCHS, SPECS, SPLIT, rows, output, weights, valid_splits
from holdout_scores import track, choice, val_path, test_path, test_splits
from vision import BASE_MODEL, load_processor, model_load, batch, prepare_image
from extensions import image_path
from extra_views import depth_view, IMAGES, collate
from masked_inputs import qwen_photo
from train_qwen import setup, load_weights
from evaluate_qwen import generate
from eval_items import generate as generate_items
from items_protocol import EXP, PROMPT as ITEM_PROMPT, TASK
from predict_items import decode


def source(split):
    return {"df_raw": "df_test", "blank1": "cafe1", "blank2": "cafe2"}.get(split, split)


def prepare_foods():
    from items_protocol import truths, vocab
    from criteria import matrix

    data = rows("joint_train")
    ids = {r["dish_id"] for r in data}
    # Restrict the ground-truth list to training IDs before making targets.
    truth = truths(ids, testing=True)
    answers = {
        k: {
            n: int(round(g, 1)) if round(g, 1).is_integer() else round(g, 1)
            for n, g in truth[k].items()
            if round(g, 1) > 0
        }
        for k in sorted(ids)
    }
    assert all(answers.values()) and len(answers) == 3866
    _, table = vocab()
    y = matrix(data).sum(0)
    dump(
        EXP / "densities.json",
        dict(fields=FIELDS, density=table, unknown=(y / y[1]).tolist()),
    )
    dump(TASK, dict(prompt=ITEM_PROMPT, answers=answers))


def sum_foods(preds):
    table = json.loads((EXP / "densities.json").read_text())
    assert tuple(table["fields"]) == FIELDS
    for row in preds:
        items, status = decode(row)
        row.update(status=status, items=items)
        if items:
            z = sum(
                w * np.array(table["density"].get(k, table["unknown"]))
                for k, w in items.items()
            )
            row.update(zip(FIELDS, z.tolist()))
        else:
            row.update(dict.fromkeys(FIELDS))


def build(proc, split, style, mask, size):
    keys = [r["dish_id"] for r in rows(source(split))]

    def images(k):
        a = qwen_photo(k) if mask else prepare_image(image_path(k))
        if style != "sensor":
            return (a,)
        if k.startswith("dfood_"):
            return a, Image.new("RGB", a.size, 0)
        return a, depth_view(
            IMAGES / k / "depth_raw.png",
            "blank" if split.startswith("blank") else "measured",
        )

    groups = []
    with ThreadPoolExecutor(6) as pool:
        for i in range(0, len(keys), size):
            ids = keys[i : i + size]
            xs = list(pool.map(images, ids))
            x = (
                batch(proc, [z[0] for z in xs], ITEM_PROMPT)
                if style == "items"
                else collate(proc, xs)
            )
            # The model autocasts pixel_values to bfloat16 in the visual encoder.
            groups.append((ids, dict(x)))
    return groups


class Evaluator:
    def __init__(self, bs):
        self.proc = load_processor(BASE_MODEL)
        self.proc.tokenizer.padding_side = "left"
        self.device = torch.device("cuda:0")
        self.style = None
        self.bs = bs
        self.net = None
        self.params = None
        self.current = None
        self.prepared = {}

    def load(self, name, ep):
        if self.current == (name, ep):
            return
        _, mode, _ = SPECS[name]
        if self.style != mode:
            self.net = self.params = None
            gc.collect()
            torch.cuda.empty_cache()
            if mode == "base":
                self.net = model_load(self.device)
            else:
                _, self.net, _, self.params = setup(mode, self.device)
            self.style = mode
        if mode != "base":
            path = weights(name) / f"epoch_{ep:02d}.pt"
            cfg = json.loads((output(name) / "config.json").read_text())
            assert cfg["variant"] == name and cfg["split_lock"] == digest(
                SPLIT / "lock.json"
            )
            assert cfg["training_sha256"] == digest(
                manifest("joint_train" if cfg["task"] == "joint" else "train")
            )
            assert cfg["base_sha256"] == digest(BASE_MODEL / "config.json")
            assert cfg["mask"] == SPECS[name][2]
            if name.startswith("q_items"):
                assert cfg["answers_sha256"] == digest(TASK)
            load_weights(self.params, path)
            self.hash = digest(path)
        else:
            self.hash = digest(BASE_MODEL / "config.json")
        self.current = (name, ep)

    def evaluate(self, name, split, ep, testing):
        task, mode, mask = SPECS[name]
        dst = test_path(name, split) if testing else val_path(name, split, ep)
        if dst.exists():
            saved = json.loads(dst.read_text())
            assert (
                saved["name"] == name
                and saved["epoch"] == ep
                and saved["split"] == split
            )
            assert saved["lock"] == digest(SPLIT / "lock.json") and saved[
                "sample_sha256"
            ] == digest(manifest(source(split)))
            return saved["metrics"]
        assert split in (test_splits(task) if testing else valid_splits(task))
        if testing and mode != "base":
            assert choice(name)["epoch"] == ep
        start = time.monotonic()
        self.load(name, ep)
        cover = split == "df_test" if testing else mask and split == "df_val"
        style = (
            "items"
            if name.startswith("q_items")
            else ("sensor" if task == "sensor" else "direct")
        )
        key = (split, style, cover)
        if key in self.prepared:
            groups = self.prepared[key]
        else:
            groups = build(self.proc, split, style, cover, self.bs)
            if not testing:
                self.prepared[key] = groups
        if style == "items":
            predictions = generate_items(
                self.net, self.proc, groups, self.device, self.bs
            )
            sum_foods(predictions)
        else:
            predictions = generate(self.net, self.proc, groups, self.device)
        m = track(
            name,
            split,
            ep,
            predictions,
            dst,
            weight_hash=self.hash,
            mask=cover,
            batch=self.bs,
            depth="blank"
            if style == "sensor"
            and (split.startswith("blank") or split.startswith("df_"))
            else "measured"
            if style == "sensor"
            else "none",
        )
        print(
            name,
            ep,
            split,
            "valid",
            m["valid"],
            "/",
            m["n"],
            "score",
            round(m["score"], 5),
            "kcal",
            round(m["calories"], 2),
            "elapsed",
            round(time.monotonic() - start, 1),
            "peakGiB",
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )
        return m


def complete(ev, name):
    task, mode, _ = SPECS[name]
    if mode == "base":
        sel = dict(epoch=0, criterion="zero_shot", splits=[])
    else:
        sel = choice(name)
        print("locked", sel)
    ep = sel["epoch"]
    for split in test_splits(task):
        ev.evaluate(name, split, ep, True)
    out = output(name)
    record = dict(selection=sel, sets=list(test_splits(task)))
    if mode != "base":
        h = digest(weights(name) / f"epoch_{ep:02d}.pt")
        for s in valid_splits(task):
            assert json.loads(val_path(name, s, ep).read_text())["weight_hash"] == h
        for s in test_splits(task):
            assert json.loads(test_path(name, s).read_text())["weight_hash"] == h
        record["sha256"] = h
    dump(out / "evaluated.json", record)


def evaluate(args):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    engine = Evaluator(args.batch)
    names = list(args.names)
    assert all(n.startswith("q_") for n in names)
    while names:
        progress = False
        for name in names.copy():
            out = output(name)
            if (out / "evaluated.json").exists():
                names.remove(name)
                continue
            # More than one validation GPU may follow the same checkpoint queue.
            out.mkdir(exist_ok=True, parents=True)
            with (out / ".evaluation.lock").open("a") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if (out / "evaluated.json").exists():
                    names.remove(name)
                    continue
                task, mode, cover = SPECS[name]
                if mode == "base":
                    complete(engine, name)
                    names.remove(name)
                    continue
                splits = valid_splits(task)
                for ep in range(1, EPOCHS + 1):
                    if all(val_path(name, s, ep).exists() for s in splits):
                        continue
                    if not (weights(name) / f"epoch_{ep:02d}.pt").is_file():
                        break
                    for s in splits:
                        engine.evaluate(name, s, ep, False)
                    progress = True
                    break
                else:
                    if not (out / "completed.json").is_file():
                        continue
                    complete(engine, name)
                    names.remove(name)
                    progress = True
        if names and not progress:
            if args.once:
                return
            time.sleep(10)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", choices=list(SPECS) + ["prepare"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    if a.names == ["prepare"]:
        prepare_foods()
    else:
        evaluate(a)
