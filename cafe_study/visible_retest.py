"""Fresh RGB inference on unmodified photos, with either set of joint checkpoints."""

import argparse
import time
import numpy as np
import torch
from cohort import FIELDS, RUN, SEED, digest, dump, read
from criteria import read_json, metrics, scale_for, matrix
from extensions import EXT, MASKED, rows, path_of
from masked_inputs import PAIRS, N

PREVIOUS = RUN / "masked_joint" / "analysis"


def load_qwen(ep, device, home):
    from evaluate_qwen import (
        BASE_MODEL,
        load_processor,
        setup,
        load_weights,
        photo_batches,
        generate,
    )

    folder = home / "joint"
    cfg = read_json(folder / "config.json")
    assert cfg["mode"] == "full" and cfg["training_sha256"] == digest(
        path_of("joint_train")
    )
    p = folder / f"epoch_{ep:02}.pt"
    sha = digest(p)
    assert all(
        read_json(folder / f"{s}_{ep:02}.json")["sha256"] == sha
        for parts in PAIRS.values()
        for s in parts
    )
    proc = load_processor(BASE_MODEL)
    proc.tokenizer.padding_side = "left"
    wrapped, net, groups, params = setup("full", device)
    load_weights(params, p)

    def forward(split):
        keys = [r["dish_id"] for r in rows(split)]
        return generate(net, proc, photo_batches(proc, keys, 42, "joint"), device)

    return sha, forward


def load_resnet(ep, device, home):
    from joint_resnet import data
    from resnet import make_model, predict, TARGETS

    folder = home / "joint_resnet_rank"
    cfg = read_json(folder / "config.json")
    assert cfg["training_sha256"] == digest(path_of("joint_train"))
    p = folder / "best.pt"
    sha = digest(p)
    assert sha == read_json(folder / "test_selection.json")["sha256"]
    state = torch.load(p, weights_only=True, map_location="cpu", mmap=True)
    assert state["epoch"] == ep and list(state["targets"]) == list(TARGETS)
    assert state["mean"] == cfg["mean"] and state["scale"] == cfg["scale"]
    order = [TARGETS.index(f) for f in FIELDS]
    net = make_model(pretrained=False).to(device, memory_format=torch.channels_last)
    net.load_state_dict(state["state_dict"])

    def forward(split):
        truth, x, _ = data(split, device)
        z = predict(net, x, np.array(state["mean"]), np.array(state["scale"]))[:, order]
        return [
            dict(dish_id=r["dish_id"], **dict(zip(FIELDS, a)))
            for r, a in zip(truth, z, strict=True)
        ]

    return sha, forward


def main(model, domains, train="visible"):
    # MASKED governs the actual input preprocessing. Select the weights separately.
    assert not MASKED and EXT == RUN / "balanced"
    home = PREVIOUS.parent if train == "masked" else EXT
    out = RUN / ("masked_to_visible" if train == "masked" else "visible_retest")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    ep = next(
        int(r["epoch"])
        for r in read(PREVIOUS / "selected.csv")
        if r["train"] == train and r["model"] == model
    )
    start = time.monotonic()
    sha, forward = (load_qwen if model == "qwen" else load_resnet)(ep, device, home)
    assert (
        sha
        == read_json(
            PREVIOUS.parent / "controls" / f"{model}_{train}_visible_df_test.json"
        )["sha256"]
    )
    print(model, train, ep, sha, torch.cuda.get_device_name(0), flush=True)
    for d in domains:
        truth = []
        preds = []
        for split in PAIRS[d]:
            truth.extend(rows(split))
            preds.extend(forward(split))
            print(d, split, len(preds), round(time.monotonic() - start, 1), flush=True)
        assert len(truth) == N[d] and [r["dish_id"] for r in truth] == [
            r["dish_id"] for r in preds
        ]
        assert truth == read(PREVIOUS.parent / "split" / (d + ".csv"))
        score = metrics(truth, matrix(preds), scale_for("joint"))
        dump(
            out / f"{model}_{d}.json",
            dict(
                model=model,
                train=train,
                test="visible",
                epoch=ep,
                domain=d,
                masked=False,
                checkpoint_sha256=sha,
                metrics=score,
                predictions=preds,
            ),
        )
        print(d, score, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["qwen", "resnet"])
    parser.add_argument("domains", nargs="+", choices=tuple(PAIRS))
    parser.add_argument("--train", choices=("visible", "masked"), default="visible")
    args = parser.parse_args()
    main(args.model, args.domains, args.train)
