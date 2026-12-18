"""Audit each trainable component at the final and validation-selected checkpoints."""

import torch
import json
import re
from collections import defaultdict
from safetensors import safe_open
from cohort import VLM, dump, digest
from extensions import EXT, VAL, RANK, train_path
from criteria import MODES, locations, read_json

base = VLM / "ingredient_qwen35/base_model"
idx = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]


def check(name, path, ckpt):
    counts = defaultdict(int)
    changes = defaultdict(float)
    by_component = defaultdict(float)
    layers = set()
    state = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    if name == "full":
        assert {k for k in state if k.startswith("model.visual.")} == {
            k for k in idx if k.startswith("model.visual.")
        }
    for key, w in state.items():
        assert torch.isfinite(w).all()
        if "language_model." in key and "lora_" in key:
            group = "language"
            if "lora_B." in key:
                changes[group] += w.square().sum().item()
        else:
            if "model.visual.merger." in key:
                group = "merger"
                component = "merger"
            elif name == "full" and key.startswith(
                ("model.visual.patch_embed.", "model.visual.pos_embed.")
            ):
                group = "full"
                component = key.split(".")[2]
            else:
                m = re.match(r"model\.visual\.blocks\.(\d+)\.", key)
                assert m and name in {"top4", "full"} and 0 <= int(m[1]) < 27, key
                group = name
                component = f"block_{m[1]}"
                layers.add(int(m[1]))
            with safe_open(base / idx[key], framework="pt", device="cpu") as src:
                orig = src.get_tensor(key).bfloat16().float()
            value = (w - orig).square().sum().item()
            changes[group] += value
            by_component[component] += value
        counts[group] += w.numel()
    if name == "top4":
        assert layers == {23, 24, 25, 26}
    if name == "full":
        assert layers == set(range(27))
        grads = json.loads((path / "vision_grad_norms.json").read_text())
        assert (
            set(grads)
            == set(by_component)
            == (
                {"patch_embed", "pos_embed", "merger"}
                | {f"block_{i}" for i in range(27)}
            )
        )
        assert all(v > 0 for v in grads.values())
        assert all(v > 0 for v in by_component.values())
    assert counts == json.loads((path / "config.json").read_text())["counts"]
    assert min(changes.values()) > 0
    return {
        "checkpoint": ckpt.name,
        "trainable": dict(counts),
        "visual_layers": sorted(layers),
        "L2_change_or_lora_B_norm": {k: v**0.5 for k, v in changes.items()},
        "vision_L2_change": {k: v**0.5 for k, v in by_component.items()},
    }


def audit(task, mode):
    weights, path = locations(task, mode)
    metadata = weights if task == "rgb" else path
    cfg = read_json(metadata / "config.json")
    assert cfg["training_sha256"] == digest(train_path(task))
    selection = read_json(path / "test_selection.json")
    other = read_json(path / "selection.json")
    assert selection["splits"] == list(RANK[task])
    assert other["splits"] == list(VAL[task])
    out = {}
    for ep in sorted({selection["epoch"], other["epoch"], 15}):
        checkpoint = weights / f"epoch_{ep:02d}.pt"
        metrics = check(mode, metadata, checkpoint)
        sha = digest(checkpoint)
        for split in VAL[task] + RANK[task]:
            assert sha == read_json(path / f"{split}_{ep:02d}.json")["sha256"]
        print(
            task,
            mode,
            ep,
            sum(metrics["trainable"].values()),
            "parameters,",
            len(metrics["visual_layers"]),
            "visual blocks verified",
            flush=True,
        )
        out[str(ep)] = dict(**metrics, sha256=sha)
    return out


if __name__ == "__main__":
    import argparse

    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("rgb", "extra", "all"), default="all")
    args = parser.parse_args()
    if args.stage in ["rgb", "all"]:
        dump(EXT / "weights_rgb.json", {m: audit("rgb", m) for m in MODES})
    if args.stage in ["extra", "all"]:
        choice = read_json(EXT / "strategy.json")["mode"]
        dump(
            EXT / "weights_extra.json",
            {k: audit(k, choice) for k in ("sensor", "joint")},
        )
