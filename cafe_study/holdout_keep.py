"""Validate selected Qwen files before exporting, with optional temporary-file cleanup."""

import argparse
import json
import shutil
from pathlib import Path
from cohort import digest, dump
from holdout import SPECS, SCRATCH, SPLIT, output, weights, valid_splits
from holdout_scores import test_path, val_path, test_splits


def keep(name, archive, cleanup=False):
    out = output(name)
    record = json.loads((out / "evaluated.json").read_text())
    config = json.loads((out / "config.json").read_text())
    assert config["variant"] == name and config["split_lock"] == digest(
        SPLIT / "lock.json"
    )
    task, mode, _ = SPECS[name]
    assert mode not in ("resnet", "base")
    selection = json.loads((out / "selection.json").read_text())
    assert (
        selection == record["selection"] and selection["criterion"] == "validation_only"
    )
    assert selection["splits"] == list(valid_splits(task))
    epoch = selection["epoch"]
    assert 1 <= epoch <= 15
    key = record["sha256"]
    for path in [test_path(name, s) for s in test_splits(task)] + [
        val_path(name, s, epoch) for s in valid_splits(task)
    ]:
        evaluation = json.loads(path.read_text())
        assert evaluation["weight_hash"] == key and evaluation["epoch"] == epoch
    if name == "q_d":
        paired = json.loads((out / "paired_selection.json").read_text())
        if paired["epoch"] != epoch:
            raise RuntimeError(
                "Archive the independent paired checkpoint before cleanup"
            )
    root = weights(name)
    assert (
        not root.is_symlink()
        and root.resolve().parent == (SCRATCH / "weights").resolve()
    )
    src = root / f"epoch_{epoch:02d}.pt"
    archive.mkdir(exist_ok=True, parents=True, mode=0o700)
    dst = archive / f"{name}_epoch_{epoch:02d}.pt"
    if not dst.exists():
        assert digest(src) == key
        if shutil.disk_usage(archive).free - src.stat().st_size < 3 * 2**30:
            raise OSError(
                "Insufficient free space for selected checkpoint and remaining runs"
            )
        part = dst.with_suffix(".saving")
        shutil.copyfile(src, part)
        assert digest(part) == key
        part.replace(dst)
    assert digest(dst) == key
    dump(
        out / "archive.json",
        dict(epoch=epoch, sha256=key, bytes=dst.stat().st_size, path=str(dst)),
    )
    print(name, epoch, dst, key[:18], flush=True)
    if cleanup:
        assert SCRATCH.resolve().parent == Path("/dev/shm") and SCRATCH.name.startswith(
            "nutriscan-"
        )
        for ep in range(1, 16):
            if ep == epoch:
                continue
            p = root / f"epoch_{ep:02d}.pt"
            if p.exists() and not p.is_symlink():
                p.unlink()
        resume = root / "resume.pt"
        if resume.exists() and not resume.is_symlink():
            resume.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--cleanup-temp", action="store_true")
    a = parser.parse_args()
    for model in a.names:
        keep(model, a.archive, a.cleanup_temp)
