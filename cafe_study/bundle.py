"""Pack the locked, auditable experiment with no checkpoints, training images or caches."""

import argparse
from pathlib import Path
from tempfile import gettempdir
import hashlib
from zipfile import ZipFile, ZIP_DEFLATED
from cohort import HERE, RUN
from extensions import EXT
from criteria import MODES
from verify_results import verify


def pack(dest):
    if not __debug__:
        raise RuntimeError("Run with Python checks enabled")
    verify(EXT)
    sources = {}
    for p in HERE.iterdir():
        if p.suffix in (".py", ".md", ".cjs") or p.name == "readouts.csv":
            sources["cafe_study/" + p.name] = p
    for sub in (
        "split",
        "summary",
        "summary_validation",
        "display",
        "rgb_resnet_rank",
        "joint_resnet_rank",
        *MODES,
        "sensor",
        "joint",
    ):
        for p in (EXT / sub).iterdir():
            if p.suffix in {".json", ".csv"}:
                sources[f"balanced/{sub}/{p.name}"] = p
    for p in EXT.glob("*.json"):
        if p.name != "resnet_audit.json":
            sources[f"balanced/{p.name}"] = p
    for mode in MODES:
        names = [
            "training.csv",
            "config.json",
            "completed.json",
            "initial_grad_norms.json",
        ]
        if mode == "full":
            names.append("vision_grad_norms.json")
        for filename in names:
            sources[f"training/{mode}/{filename}"] = RUN / mode / filename
    assert all(p.is_file() and not p.is_symlink() for p in sources.values())
    assert all(
        "balanced/" + name in sources
        for name in (
            "image_audit.json",
            "weights_rgb.json",
            "weights_extra.json",
            "resnet_rank_audit.json",
            "strategy.json",
        )
    )
    contents = {}
    note = """# NutriScan 实验复核材料

先阅读 [分组消融说明](cafe_study/BALANCED.md)。本归档使用验证与测试近似等分的方案。

- 主分析使用测试集择优，存在选择偏差。单库和深度只用两个食堂选轮，联合实验才加入 DFood-TJ。按验证集择优的对照另列在 balanced/summary_validation。
- 从 balanced/summary/metrics.csv 开始查看五项误差，选轮依据见 balanced/summary/selection_scores.csv 和 curves.csv。
- balanced 下各模型目录提供各轮原始验证和测试输出。training 只收录原单库 A–D 的训练配置与记录。联合和深度的训练记录在 balanced/joint 和 balanced/sensor。
- balanced/display 提供对电子秤读数的遮挡对照与独立复跑结果。这项事后检查不改变选轮。
- 在解压后的根目录执行以下命令即可离线核查，运行时请保留 Python 的断言功能。

```bash
sha256sum -c SHA256SUMS
python cafe_study/verify_results.py balanced
```

复算无需 GPU、模型、照片或第三方包。若需重新训练，请把 cafe_study 放入 [NutriScan 基础仓库](https://github.com/YuryLee/NutriScan/tree/61d6a490065a0702b12735d25c3f6048a954b701)，按实验说明准备原始数据、运行环境和通用预训练权重。
"""
    dest.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(
        dest.with_suffix(".part"), "w", compression=ZIP_DEFLATED, compresslevel=7
    ) as z:
        for name, path in sorted({**sources, "README.md": None}.items()):
            data = path.read_bytes() if path else note.encode("utf8")
            for root in (Path.home(), Path(gettempdir())):
                assert (str(root) + "/").encode() not in data, name
            z.writestr(name, data)
            contents[name] = hashlib.sha256(data).hexdigest()
        z.writestr(
            "SHA256SUMS", "".join(f"{sha}  {name}\n" for name, sha in contents.items())
        )
    with ZipFile(dest.with_suffix(".part")) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(contents) + 1
    dest.with_suffix(".part").replace(dest)
    print(dest, dest.stat().st_size, "bytes,", len(contents) + 1, "members")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    pack(ap.parse_args().out)
