"""A fixed checkpoint sees each Chinese test meal twice, with and without the LCD."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps
import torch
from cohort import FIELDS, SEED, dump, digest, RUN
from extensions import EXT, MASKED, rows, image_path, path_of
from criteria import scale_for, metrics, read_json, matrix, locations
from masked_inputs import check_lock, PAIRS
from joint_resnet import data
from resnet import predict, make_model, TARGETS


def model_path(kind, train, ep):
    home = RUN / "balanced" if train == "visible" else EXT
    if kind == "resnet":
        r = home / "joint_resnet_rank"
        p = r / "best.pt"
        selection = read_json(r / "test_selection.json")
        assert selection["epoch"] == ep
        assert digest(p) == selection["sha256"]
    else:
        root = locations("joint", "full")[0] if train == "masked" else home / "joint"
        p = root / f"epoch_{ep:02}.pt"
        assert (
            digest(p) == read_json(home / "joint" / f"df_test_{ep:02}.json")["sha256"]
        )
    return p


def visible_thumbnail(key):
    with Image.open(image_path(key)) as im:
        return np.asarray(
            ImageOps.exif_transpose(im)
            .convert("RGB")
            .resize((224, 224), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )


def resnet_pair(p, device):
    state = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    net = make_model(pretrained=False).to(device, memory_format=torch.channels_last)
    net.load_state_dict(state["state_dict"])
    assert tuple(state["targets"]) == tuple(TARGETS)
    order = [TARGETS.index(k) for k in FIELDS]
    for split in PAIRS["dfood"]:
        truth, hidden, _ = data(split, device)
        ids = [r["dish_id"] for r in truth]
        with ThreadPoolExecutor(6) as pool:
            visible = (
                torch.from_numpy(np.stack(list(pool.map(visible_thumbnail, ids))))
                .permute(0, 3, 1, 2)
                .to(device)
            )
        for cond, x in (("masked", hidden), ("visible", visible)):
            z = predict(net, x, np.array(state["mean"]), np.array(state["scale"]))[
                :, order
            ]
            yield (
                split,
                cond,
                [
                    dict(dish_id=d, **dict(zip(FIELDS, v)))
                    for d, v in zip(ids, z, strict=True)
                ],
            )


def qwen_pair(p, device, batch_size):
    from evaluate_qwen import (
        photo_batches,
        generate,
        BASE_MODEL,
        load_processor,
        setup,
        load_weights,
    )
    from vision import prepare_image, batch

    proc = load_processor(BASE_MODEL)
    proc.tokenizer.padding_side = "left"
    wrapped, net, groups, params = setup("full", device)
    load_weights(params, p)
    for split in PAIRS["dfood"]:
        ids = [r["dish_id"] for r in rows(split)]
        hidden = photo_batches(proc, ids, batch_size, "joint")
        yield split, "masked", generate(net, proc, hidden, device)
        visible = []
        with ThreadPoolExecutor(6) as pool:
            for sub, _ in hidden:
                images = list(pool.map(lambda k: prepare_image(image_path(k)), sub))
                visible.append((sub, dict(batch(proc, images))))
        yield split, "visible", generate(net, proc, visible, device)


def main(a):
    assert MASKED
    lock = check_lock()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    start = time.monotonic()
    p = model_path(a.model, a.train, a.epoch)
    h = digest(p)
    sd = scale_for("joint")
    out = EXT / "controls"
    fn = (
        resnet_pair(p, device) if a.model == "resnet" else qwen_pair(p, device, a.batch)
    )
    for split, tst, preds in fn:
        truth = rows(split)
        assert [r["dish_id"] for r in truth] == [r["dish_id"] for r in preds]
        sc = metrics(truth, matrix(preds), sd)
        dest = out / f"{a.model}_{a.train}_{tst}_{split}.json"
        dump(
            dest,
            dict(
                epoch=a.epoch,
                model=a.model,
                train=a.train,
                test=tst,
                sha256=h,
                lock=lock,
                manifest=digest(path_of(split)),
                metrics=sc,
                predictions=preds,
            ),
        )
        print(
            a.model,
            a.train,
            tst,
            split,
            round(sc["calories"], 3),
            round(sc["mass"], 3),
            round(time.monotonic() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["resnet", "qwen"], required=True)
    ap.add_argument("--train", choices=["visible", "masked"], required=True)
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--batch", type=int, default=42)
    main(ap.parse_args())
