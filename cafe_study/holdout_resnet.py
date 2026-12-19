"""Fresh ResNet-50 for RGB-only, joint masked, joint visible. Validation selects checkpoints."""

import argparse
import math
import time
import functools
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from PIL import Image, ImageOps
from cohort import SEED, FIELDS, dump, save_csv, digest, manifest
from extensions import image_path
from masked_inputs import masked_input
from holdout import rows, output, valid_splits, SPECS, scales, SPLIT
from holdout_scores import choice, track, val_path, test_path, test_splits
from resnet import make_model, normalize, targets_for, TARGETS, batch, epochs, predict


def thumbnail(key, cover):
    if cover and key.startswith("dfood_"):
        photo = masked_input(key)
    else:
        with Image.open(image_path(key)) as src:
            photo = ImageOps.exif_transpose(src).convert("RGB")
    return np.asarray(
        photo.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8
    )


@functools.lru_cache(maxsize=12)
def data(split, cover):
    source = "df_test" if split == "df_raw" else split
    ds = rows(source)
    with ThreadPoolExecutor(6) as pool:
        arr = np.stack(list(pool.map(lambda r: thumbnail(r["dish_id"], cover), ds)))
    return ds, torch.from_numpy(arr).permute(0, 3, 1, 2)


def run(name):
    task, _, mask = SPECS[name]
    out = output(name)
    out.mkdir(exist_ok=True, parents=True)
    if (out / "completed.json").exists():
        return
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    source = "joint_train" if task == "joint" else "train"
    ds, train_x = data(source, mask)
    train_x = train_x.to(dev)
    y = targets_for(ds)
    center, scale = y.mean(0), y.std(0)
    order = [TARGETS.index(k) for k in FIELDS]
    np.testing.assert_allclose(scale[order], scales(task))
    target = torch.tensor((y - center) / scale, device=dev, dtype=torch.float32)
    torch.manual_seed(SEED)
    net = make_model(pretrained=True).to(dev, memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    cfg = dict(
        name=name,
        mask=mask,
        start="ImageNet1K_V2",
        seed=SEED,
        training_sha256=digest(manifest(source)),
        targets=TARGETS,
        mean=center.tolist(),
        scale=scale.tolist(),
        optimizer="Adam",
        lr=1e-4,
        epochs=epochs,
        batch=batch,
        split_lock=digest(SPLIT / "lock.json"),
        protocol="validation_only",
    )
    dump(out / "config.json", cfg)

    def evaluate(s, ep, testing=False):
        cover = s == "df_test" if testing else mask and s == "df_val"
        truth, x = data(s, cover)
        pr = predict(net, x.to(dev), center, scale)[:, order]
        preds = [
            dict(dish_id=r["dish_id"], **dict(zip(FIELDS, a)))
            for r, a in zip(truth, pr, strict=True)
        ]
        dst = test_path(name, s) if testing else val_path(name, s, ep)
        return track(name, s, ep, preds, dst, mask=cover)

    best = float("inf")
    history = []
    for ep in range(1, epochs + 1):
        start = time.monotonic()
        net.train()
        total = torch.zeros((), device=dev)
        perm = torch.randperm(
            len(ds), generator=torch.Generator().manual_seed(SEED + ep - 1)
        )
        for step, i in enumerate(perm.split(batch), 1):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(net(normalize(train_x[i])), target[i])
            loss.backward()
            opt.step()
            total += loss.detach() * len(i)
        assert step == math.ceil(len(ds) / batch) and torch.isfinite(total)
        score = float(np.mean([evaluate(s, ep)["score"] for s in valid_splits(task)]))
        history.append(
            dict(
                epoch=ep,
                training_loss=total.item() / len(ds),
                validation=score,
                seconds=time.monotonic() - start,
            )
        )
        save_csv(out / "training.csv", history)
        if score < best:
            best = score
            tmp = out / "best.part"
            torch.save(
                dict(
                    epoch=ep,
                    state_dict=net.state_dict(),
                    targets=TARGETS,
                    mean=center.tolist(),
                    scale=scale.tolist(),
                ),
                tmp,
            )
            tmp.replace(out / "best.pt")
        print(
            name,
            ep,
            history[-1],
            "peak",
            round(torch.cuda.max_memory_allocated() / 2**30, 3),
        )
    selected = choice(name)
    rec = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    assert selected["epoch"] == rec["epoch"] and selected["score"] == best
    net.load_state_dict(rec["state_dict"])
    print("Locked validation selection", name, selected)
    for s in test_splits(task):
        print(s, evaluate(s, selected["epoch"], True))
    dump(
        out / "completed.json",
        dict(epochs=epochs, selected=selected, exposures=epochs * len(ds)),
    )
    print("done", name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+", choices=["r_mask", "r_raw", "r_rgb"])
    for name in p.parse_args().names:
        run(name)
        torch.cuda.empty_cache()
