"""Select the matched RGB checkpoint on the exact same 323 validation photos as RGB-D."""

from holdout import EPOCHS, output, rows
from holdout_scores import track, choice, val_path
import argparse
import json


def prepare():
    keep = {r["dish_id"] for r in rows("paired_val")}
    assert len(keep) == 323
    for ep in range(1, EPOCHS + 1):
        spec = json.loads(val_path("q_d", "val", ep).read_text())
        assert spec["epoch"] == ep and spec["split"] == "val"
        preds = [r for r in spec["predictions"] if r["dish_id"] in keep]
        track(
            "q_d",
            "paired_val",
            ep,
            preds,
            val_path("q_d", "paired_val", ep),
            mask=False,
            weight_hash=spec["weight_hash"],
            batch=spec["batch"],
        )
    return choice("q_d", paired=True)["epoch"]


def main(size):
    selected = prepare()
    orig = choice("q_d")["epoch"]
    print("RGB reference trained on 2417. 324/323 validation choices", orig, selected)
    if selected == orig:
        return
    from holdout_eval import Evaluator, build, generate
    import torch

    torch.set_num_threads(2)
    engine = Evaluator(size)
    engine.load("q_d", selected)
    for s in ("cafe1", "cafe2"):
        path = output("q_d") / "paired_test" / (s + ".json")
        if path.is_file():
            data = json.loads(path.read_text())
            assert data["epoch"] == selected and data["weight_hash"] == engine.hash
            continue
        pred = generate(
            engine.net,
            engine.proc,
            build(engine.proc, s, "direct", False, size),
            engine.device,
        )
        print(
            s,
            track(
                "q_d",
                s,
                selected,
                pred,
                path,
                weight_hash=engine.hash,
                mask=False,
                batch=size,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=34)
    main(p.parse_args().batch)
