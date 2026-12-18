"""Check and copy selected and final adapters from the temporary training area."""

import os
import json
import shutil
from pathlib import Path
from cohort import dump, digest
from items_protocol import EXP
from check_weights import check


def archive():
    source = Path(os.environ["NUTRI_CKPT_DIR"]) / EXP.name
    assert source.resolve() != EXP.resolve()
    best = json.loads((EXP / "selected.json").read_text())
    assert json.loads((EXP / "completed.json").read_text())["epochs"] == 15
    info = {}
    assert shutil.disk_usage(EXP).free > 5 * 1024**3
    for epoch in sorted(set([best["epoch"], 15])):
        f = source / f"epoch_{epoch:02d}.pt"
        h = digest(f)
        rec = json.loads((EXP / f"predictions/{epoch:02d}_0.json").read_text())
        assert h == rec["sha256"]
        if epoch == best["epoch"]:
            assert h == best["sha256"]
        tmp = EXP / f.with_suffix(".tmp").name
        dst = EXP / f.name
        if not dst.exists():
            shutil.copyfile(f, tmp)
            assert digest(tmp) == h
            tmp.replace(dst)
        assert digest(dst) == h
        info[str(epoch)] = dict(sha256=h, **check("full", EXP, dst))
        print(
            epoch,
            info[str(epoch)]["trainable"],
            len(info[str(epoch)]["visual_layers"]),
            h,
            flush=True,
        )
    dump(EXP / "weight_audit.json", info)


if __name__ == "__main__":
    archive()
