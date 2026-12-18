"""Validate all epoch/weight hashes, retain selected and final checkpoints, check D."""

import shutil
import torch
from cohort import digest, dump, read
from extensions import EXT, MASKED
from criteria import locations, read_json
from check_weights import check
from masked_compare import select, MASK, PAIRS
from masked_inputs import check_lock


def finish():
    assert MASKED
    torch.set_num_threads(2)
    lock = check_lock()
    model = "qwen"
    source, out = locations("joint", "full")
    _, scores, _, best = select(model, MASK)
    keep = {best["epoch"], 15}
    report = {}
    for ep in range(1, 16):
        name = f"epoch_{ep:02}.pt"
        p = source / name
        dest = out / name
        sha = {
            read_json(out / f"{part}_{ep:02}.json")["sha256"]
            for pair in PAIRS.values()
            for part in pair
        }
        assert len(sha) == 1 and digest(p) in sha
        details = dict(sha256=sha.pop(), score=scores[ep - 1]["score"])
        if ep in keep:
            if not dest.exists():
                tmp = dest.with_suffix(".part")
                shutil.copyfile(p, tmp)
                assert digest(tmp) == details["sha256"]
                tmp.replace(dest)
            assert digest(dest) == details["sha256"]
            details["audit"] = check("full", out, dest)
            assert len(details["audit"]["visual_layers"]) == 27
            print("verified", name, details["sha256"], flush=True)
        report[ep] = details
    assert len(read(out / "training.csv")) == 15
    dump(
        EXT / "weights_check.json",
        dict(lock=lock, checkpoints=report, retained=sorted(keep)),
    )
    dump(
        out / "test_selection.json",
        dict(criterion="merged_test", **best, sha256=report[best["epoch"]]["sha256"]),
    )
    print("selected", best["epoch"], flush=True)


if __name__ == "__main__":
    finish()
