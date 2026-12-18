"""Post hoc display-region sensitivity. No checkpoint selection, no image writes."""

import argparse
from collections import Counter
import numpy as np
import torch
from PIL import Image
from cohort import HERE, FIELDS, digest, read, dump, save_csv
from extensions import EXT, rows, image_path, path_of
from criteria import matrix, read_json, locations

OUT = EXT / "display"
ANNOTATIONS = HERE / "readouts.csv"
MODES = ("original", "screen", "control")


def boxes():
    marks = read(ANNOTATIONS)
    assert [r["dish_id"] for r in marks] == [r["dish_id"] for r in rows("df_test")]
    result = {}
    for row in marks:
        if not row["cx"]:
            continue
        key = row["dish_id"]
        x, y, w, h = [int(row[t]) / 100 for t in ("cx", "cy", "width", "height")]
        with Image.open(image_path(key)) as im:
            iw, ih = im.size
            assert im.getexif().get(274, 1) == 1
        assert (iw > ih) == (w < h)
        result[key] = (x, y, w, h, iw / max(iw, ih), ih / max(iw, ih))
    assert len(result) == 199
    return result


def masks(ids, marks, variant, size, padded):
    """Convert coordinates in a centered square to Qwen (padded) or ResNet (stretched) tensors."""
    dst = torch.zeros((len(ids), size, size), dtype=torch.bool)
    if variant == "original":
        return dst
    for j, k in enumerate(ids):
        if k not in marks:
            continue
        x, y, w, h, iw, ih = marks[k]
        if variant == "control":
            if w > h:
                y = min(1 - y, y - h - 0.02)
            else:
                x = min(1 - x, x - w - 0.02)
        if not padded:
            x, y = (x - 0.5) / iw + 0.5, (y - 0.5) / ih + 0.5
            w, h = w / iw, h / ih
        dx, dy = round(w * size), round(h * size)
        a, b = round(x * size - dx / 2), round(y * size - dy / 2)
        assert 0 <= a < a + dx <= size and 0 <= b < b + dy <= size
        dst[j, b : b + dy, a : a + dx] = True
    return dst


def patch_mask(m):
    # Raster order [batch, block_y, merge_y, py, block_x, merge_x, px].
    idx = m.view(-1, 10, 2, 16, 10, 2, 16).permute(0, 1, 4, 2, 5, 3, 6)
    return idx.reshape(-1, 10, 10, 2, 2, 1, 1, 16, 16)


def with_mask(batch, marks, variant):
    ids, inputs = batch
    if variant == "original":
        return batch
    block = patch_mask(masks(ids, marks, variant, 320, True))
    x = inputs["pixel_values"]
    assert x.shape == (len(ids) * 400, 1536)
    pixels = x.view(len(ids), 10, 10, 2, 2, 3, 2, 16, 16)
    # Qwen's input channel mean is 0.5. Work only on a fresh normalized tensor.
    changed = pixels.masked_fill(block, 0.0).reshape_as(x)
    return ids, dict(inputs, pixel_values=changed)


def check(marks):
    ids = [t["dish_id"] for t in rows("df_test")]
    for size, padded in [(320, True), (224, False)]:
        x, y = [masks(ids, marks, key, size, padded) for key in MODES[1:]]
        assert not (x & y).any() and torch.equal(x.sum((1, 2)), y.sum((1, 2)))
        assert int(x.any((1, 2)).sum()) == len(marks)
        if padded:
            # Reconstruct each channel from processor patch order.
            m = patch_mask(x)
            inv = (
                m.reshape(-1, 10, 10, 2, 2, 16, 16)
                .permute(0, 1, 3, 5, 2, 4, 6)
                .reshape_as(x)
            )
            assert torch.equal(x, inv)
    print(len(marks), "paired masks verified", flush=True)


def report(name, ep, sha, reference, results, marks):
    truth = rows("df_test")
    ids = [r["dish_id"] for r in truth]
    sources = [reference, *[results[k] for k in MODES]]
    assert all([r["dish_id"] for r in group] == ids for group in sources)
    arrays = [matrix(group) for group in sources]
    same = np.isclose(arrays[0], arrays[1], rtol=1e-6, atol=1e-5, equal_nan=True).all(1)
    assert same[ids.index("dfood_003280")], "Check restored source image prediction"
    keep = np.array([d in marks for d in ids])
    assert keep.sum() == 199
    valid = np.isfinite(np.stack(arrays)).all((0, 2))
    test = valid & keep
    meta = dict(
        model=name,
        epoch=ep,
        sha256=sha,
        manifest=digest(path_of("df_test")),
        annotations=digest(ANNOTATIONS),
        reproduced=int(same.sum()),
        total=len(ids),
        marked=int(keep.sum()),
        valid=int(test.sum()),
        restored_sample_agrees=bool(same[ids.index("dfood_003280")]),
        all_exact_mass=int(
            (np.abs(arrays[1][:, 1] - matrix(truth)[:, 1]) < 1e-6).sum()
        ),
    )
    print(meta, flush=True)
    stats = []
    for key, arr in zip(MODES, arrays[1:]):
        ae = np.abs(arr[test] - matrix(truth)[test])
        row = dict(
            model=name,
            variant=key,
            epoch=ep,
            eligible=int(keep.sum()),
            n=len(ae),
            invalid=int((keep & ~np.isfinite(arr).all(1)).sum()),
            exact_mass=int((ae[:, 1] < 1e-6).sum()),
            **dict(zip(FIELDS, ae.mean(0))),
        )
        print(key, "MAE", ae.mean(0).round(3), flush=True)
        stats.append(row)
    dump(OUT / (name + ".json"), dict(**meta, predictions=results))
    save_csv(OUT / (name + ".csv"), stats)


def resnet(marks):
    from joint_resnet import data, make_model, predict, TARGETS

    root = EXT / "joint_resnet_rank"
    s = read_json(root / "test_selection.json")
    assert s["sha256"] == digest(root / "best.pt")
    payload = torch.load(
        root / "best.pt", weights_only=True, map_location="cpu", mmap=True
    )
    dev = torch.device("cuda")
    rs, x, _ = data("df_test", dev)
    net = make_model().to(dev, memory_format=torch.channels_last)
    net.load_state_dict(payload["state_dict"])
    ref = [r for r in read(root / "test.csv") if r["split"] == "df_test"]
    ids = [r["dish_id"] for r in rs]
    out = {}
    for variant in MODES:
        m = masks(ids, marks, variant, 224, False).to(dev)
        temp = x.clone()
        temp.masked_fill_(m[:, None], 128)
        pred = predict(net, temp, np.array(payload["mean"]), np.array(payload["scale"]))
        out[variant] = [
            dict(dish_id=k, **{f: float(v[TARGETS.index(f)]) for f in FIELDS})
            for k, v in zip(ids, pred, strict=True)
        ]
    report("joint_resnet", s["epoch"], s["sha256"], ref, out, marks)


def qwen(marks):
    from evaluate_qwen import (
        generate,
        photo_batches,
        setup,
        BASE_MODEL,
        load_processor,
        load_weights,
    )

    scope = read_json(EXT / "strategy.json")["mode"]
    root, path = locations("joint", scope)
    s = read_json(path / "test_selection.json")
    ep = s["epoch"]
    ref = read_json(path / f"df_test_{ep:02d}.json")
    p = root / f"epoch_{ep:02d}.pt"
    assert digest(p) == ref["sha256"]
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    proc = load_processor(BASE_MODEL)
    proc.tokenizer.padding_side = "left"
    wrapped, net, _, params = setup(scope, dev)
    load_weights(params, p)
    ids = [r["dish_id"] for r in rows("df_test")]
    photos = photo_batches(proc, ids, ref["batch"], "joint")
    out = {}
    for variant in MODES:
        result = generate(
            net, proc, (with_mask(b, marks, variant) for b in photos), dev
        )
        print(variant, Counter(r["status"] for r in result), flush=True)
        out[variant] = result
    report("joint", ep, ref["sha256"], ref["predictions"], out, marks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("qwen", "resnet", "check"), required=True)
    args = ap.parse_args()
    torch.set_num_threads(2)
    marks = boxes()
    check(marks)
    if args.model == "resnet":
        resnet(marks)
    if args.model == "qwen":
        qwen(marks)
