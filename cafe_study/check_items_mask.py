"""Post-selection diagnostic. Use the same batches as the main trial and change the display only."""

import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
from cohort import RUN, dump, digest, read
from extensions import MASKED
from masked_inputs import check_lock, qwen_photo
from items_protocol import EXP, PROMPT
from eval_items import generate, BASE_MODEL, batch, load_processor, setup, load_weights
from score_items import estimate, decode, total, intervals


def main():
    assert MASKED
    lock = check_lock()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    dev = torch.device("cuda:0")
    info = json.loads((EXP / "selected.json").read_text())
    ep = info["epoch"]
    ck = (
        Path(os.environ.get("NUTRI_CKPT_DIR", EXP.parent))
        / EXP.name
        / f"epoch_{ep:02d}.pt"
    )
    assert digest(ck) == info["sha256"]
    proc = load_processor(BASE_MODEL)
    proc.tokenizer.padding_side = "left"
    wrap, net, _, params = setup("full", dev)
    load_weights(params, ck)
    keys = [r["dish_id"] for r in read(RUN / "masked_joint/split/dfood.csv")]
    output = []
    originals = {}
    for shard in [0, 1]:
        rec = json.loads((EXP / f"predictions/{ep:02d}_{shard}.json").read_text())
        assert rec["sha256"] == info["sha256"]
        originals.update(
            {
                r["dish_id"]: decode(r)[0]
                for r in rec["predictions"]
                if r["dish_id"] in keys
            }
        )
        group = keys[shard::2]
        chunks = []
        with ThreadPoolExecutor(5) as pool:
            for i in range(0, len(group), 60):
                sub = group[i : i + 60]
                x = batch(proc, list(pool.map(qwen_photo, sub)), PROMPT)
                chunks.append((sub, dict(x)))
        output.extend(generate(net, proc, chunks, dev, rec["batch"]))
    predictions = {r["dish_id"]: decode(r)[0] for r in output}
    assert set(predictions) == set(keys) and len(output) == 477
    truth = json.loads((EXP / "eval/truth.json").read_text())
    paired = [k for k in keys if originals[k] and predictions[k]]
    delta = intervals(
        "dfood",
        paired,
        {k: total(originals[k]) for k in paired},
        {k: total(predictions[k]) for k in paired},
    )
    metric = estimate("dfood", predictions, truth)
    print(metric)
    dump(
        EXP / "eval/masked_check.json",
        dict(
            epoch=ep,
            sha256=info["sha256"],
            mask_lock=lock,
            stats=metric,
            change=delta,
            predictions=output,
        ),
    )


if __name__ == "__main__":
    main()
