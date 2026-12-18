"""Matched fresh ImageNet initialization, joint labels fitted on training data only."""

import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image, ImageOps

from cohort import SEED, FIELDS, dump, save_csv, digest
from extensions import EXT, MASKED, rows, image_path, path_of, TEST, VAL, RANK
from masked_inputs import masked_input, check_lock, PAIRS
from resnet import (
    make_model,
    normalize,
    targets_for,
    TARGETS,
    batch,
    epochs,
    predict,
)

from criteria import scale_for, metrics, combine


def read_thumbnail(row):
    if MASKED and row["dish_id"].startswith("dfood_"):
        return np.asarray(
            masked_input(row["dish_id"]).resize((224, 224), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
    with Image.open(image_path(row["dish_id"])) as im:
        return np.asarray(
            ImageOps.exif_transpose(im)
            .convert("RGB")
            .resize((224, 224), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )


def data(split, device):
    records = rows(split)
    with ThreadPoolExecutor(6) as pool:
        xs = np.stack(list(pool.map(read_thumbnail, records)))
    return (
        records,
        torch.from_numpy(xs).permute(0, 3, 1, 2).to(device),
        targets_for(records),
    )


def run(task):
    if MASKED:
        assert task == "joint"
        lock = check_lock()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    out = EXT / (task + "_resnet_rank")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "completed.json").is_file():
        return
    source = "joint_train" if task == "joint" else "train"
    train, x, y = data(source, device)
    center, scale = y.mean(0), y.std(0)
    sd = scale_for(task)
    order = [TARGETS.index(k) for k in FIELDS]
    np.testing.assert_allclose(scale[order], sd)
    assert len(train) == (4258 if task == "joint" else 2595)
    targets = torch.tensor((y - center) / scale, dtype=torch.float32, device=device)
    evaluation = {s: data(s, device) for s in VAL[task] + TEST[task]}
    torch.manual_seed(SEED)
    net = make_model(pretrained=True).to(device, memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    config = dict(
        seed=SEED,
        n=len(train),
        start="torchvision ResNet-50 ImageNet-1K V2 with fresh 5D head",
        scaler=source,
        targets=TARGETS,
        mean=center.tolist(),
        scale=scale.tolist(),
        optimizer="Adam",
        lr=1e-4,
        epochs=epochs,
        batch=batch,
        training_sha256=digest(path_of(source)),
        validation=[] if MASKED else list(VAL[task]),
        selection_test=list(PAIRS) if MASKED else list(RANK[task]),
        **(dict(split_lock=lock, test_shards=PAIRS) if MASKED else {}),
    )
    dump(out / "config.json", config)
    history = []
    best = (np.inf, 0)
    val_best = (np.inf, 0)
    for ep in range(1, epochs + 1):
        start = time.monotonic()
        net.train()
        total = torch.zeros((), device=device)
        perm = torch.randperm(
            len(train), generator=torch.Generator().manual_seed(SEED + ep - 1)
        )
        for step, indices in enumerate(perm.split(batch), 1):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(
                net(normalize(x[indices])), targets[indices]
            )
            loss.backward()
            opt.step()
            total += loss.detach() * len(indices)
        assert step == math.ceil(len(train) / batch) and torch.isfinite(total)
        scores = {}
        preds = []
        for s, (records, xx, _) in evaluation.items():
            values = predict(net, xx, center, scale)[:, order]
            scores[s] = metrics(records, values, sd)
            preds.extend(
                dict(dish_id=r["dish_id"], split=s, epoch=ep, **dict(zip(FIELDS, p)))
                for r, p in zip(records, values, strict=True)
            )
        for section, group in (("val", VAL[task]), ("test", TEST[task])):
            save_csv(
                out / f"{section}_{ep:02d}.csv",
                [r for r in preds if r["split"] in group],
            )
        if MASKED:
            # The old shards only preserve the inference batches. Pool before scoring.
            per_id = {r["dish_id"]: [r[k] for k in FIELDS] for r in preds}
            scores = {}
            for name, parts in PAIRS.items():
                truth = [r for p in parts for r in evaluation[p][0]]
                scores[name] = metrics(
                    truth, np.array([per_id[r["dish_id"]] for r in truth]), sd
                )
            mean = combine(scores)
        else:
            mean = combine({s: scores[s] for s in RANK[task]})
            val = combine({s: scores[s] for s in VAL[task]})
        history.append(
            dict(
                epoch=ep,
                training_loss=total.item() / len(train),
                steps=step,
                score=mean,
                **({} if MASKED else dict(validation_score=val)),
                **{s + "_" + k: v for s, g in scores.items() for k, v in g.items()},
            )
        )
        save_csv(out / "training.csv", history)
        if not MASKED and val < val_best[0]:
            val_best = (val, ep)
            torch.save(
                dict(
                    state_dict=net.state_dict(),
                    targets=TARGETS,
                    mean=center.tolist(),
                    scale=scale.tolist(),
                    epoch=ep,
                ),
                out / "best_validation.pt",
            )
        if mean < best[0]:
            best = (mean, ep)
            p = out / "best.pt"
            torch.save(
                dict(
                    state_dict=net.state_dict(),
                    targets=TARGETS,
                    mean=center.tolist(),
                    scale=scale.tolist(),
                    epoch=ep,
                ),
                p.with_suffix(".part"),
            )
            p.with_suffix(".part").replace(p)
        print(
            task,
            "ResNet",
            ep,
            "kcal",
            *[
                round(scores[s]["calories"], 2)
                for s in (PAIRS if MASKED else RANK[task])
            ],
            "score",
            round(mean, 5),
            "sec",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    choices = [
        (
            "test_selection.json",
            best,
            "best.pt",
            PAIRS if MASKED else RANK[task],
            "merged_test" if MASKED else "test",
        )
    ]
    if not MASKED:
        choices.append(
            ("selection.json", val_best, "best_validation.pt", VAL[task], "validation")
        )
    for filename, picked, name, splits, rule in choices:
        dump(
            out / filename,
            dict(
                epoch=picked[1],
                score=picked[0],
                criterion=rule,
                splits=list(splits),
                sha256=digest(out / name),
            ),
        )
    print("selected", best, flush=True)
    state = torch.load(
        out / "best.pt", map_location="cpu", weights_only=True, mmap=True
    )
    assert (
        state["mean"] == center.tolist()
        and state["scale"] == scale.tolist()
        and state["epoch"] == best[1]
    )
    net.load_state_dict(state["state_dict"])
    preds = []
    for s in evaluation if MASKED else TEST[task]:
        records, xx, _ = evaluation[s]
        values = predict(net, xx, center, scale)[:, order]
        sc = metrics(records, values, sd)
        print(task, s, round(sc["calories"], 3), round(sc["mass"], 3), flush=True)
        preds.extend(
            dict(
                dish_id=r["dish_id"],
                split=s,
                epoch=state["epoch"],
                **dict(zip(FIELDS, p)),
            )
            for r, p in zip(records, values, strict=True)
        )
    save_csv(out / "test.csv", preds)
    dump(
        out / "completed.json",
        dict(steps=epochs * step, exposures=epochs * len(train), best=best[1]),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["rgb", "joint", "both"], default="both")
    a = ap.parse_args()
    for t in ["rgb", "joint"] if a.task == "both" else [a.task]:
        run(t)
        torch.cuda.empty_cache()
