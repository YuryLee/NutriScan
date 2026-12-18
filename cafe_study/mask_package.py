"""Make a results-only audit kit. Never package images, weights, notebooks or caches."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from tempfile import TemporaryDirectory
from subprocess import run
import sys
from cohort import RUN, digest, HERE
from mask_tables import DEST, ROOT, TITLE


def collect():
    group = RUN / "balanced"
    entries = {}
    for folder in (group, ROOT):
        for name in (
            "split",
            "joint",
            "joint_resnet_rank",
            *(("analysis", "controls") if folder == ROOT else ()),
        ):
            for p in (folder / name).iterdir():
                if p.suffix in (".json", ".csv"):
                    entries[str(p.relative_to(RUN))] = p
    for p in ROOT.glob("*.json"):
        entries["masked_joint/" + p.name] = p
    for name in ("joint_pixels.json", "weights_extra.json"):
        entries["balanced/" + name] = group / name
    names = [
        "cohort.py",
        "extensions.py",
        "criteria.py",
        "vision.py",
        "extra_views.py",
        "train_qwen.py",
        "items_protocol.py",
        "predict_items.py",
        "evaluate_qwen.py",
        "resnet.py",
        "joint_resnet.py",
        "check_weights.py",
        "summarize.py",
        "workbook.py",
        "print.cjs",
        "display_control.py",
        "dfood_displays.csv",
        "verify_mask.py",
        "MASKED.md",
    ]
    for p in [HERE / name for name in names] + sorted(HERE.glob("mask*.py")):
        entries["cafe_study/" + p.name] = p
    for suffix in (".md", ".pdf", ".xlsx"):
        name = TITLE + suffix
        entries[name] = DEST / name
    return entries


def package():
    entries = collect()
    dest = DEST / (TITLE + "-materials.zip")
    assert all(p.is_file() and not p.is_symlink() for p in entries.values())
    note = """# NutriScan 秤屏遮挡复核材料

先看 NutriScan-masked-joint.pdf 及同名工作簿。详细说明见 [实验口径和复跑步骤](cafe_study/MASKED.md)。

在本目录运行 `python cafe_study/verify_mask.py .` 即可用标准库从每轮原始预测复核所有主实验 MAE、选轮和中餐交叉对照。数据只含匿名餐食编号、分组、标签、坐标、预测与训练记录。包内不含原图、权重和缓存。

历史分片文件名保留下来保证推理顺序一致，所有正式对比都以 masked_joint/analysis 内按完整测试集计算的结果为准。测试集用于选轮，结论存在选择偏差。
"""
    lines = []
    with ZipFile(dest, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("README.md", note)
        for k, p in sorted(entries.items()):
            z.write(p, k)
            lines.append(f"{digest(p)}  {k}")
        z.writestr("SHA256SUMS", "\n".join(lines) + "\n")
    with TemporaryDirectory() as tmp, ZipFile(dest) as z:
        assert z.testzip() is None
        z.extractall(tmp)
        for name, p in entries.items():
            assert digest(Path(tmp) / name) == digest(p)
        run(
            [sys.executable, "-B", "cafe_study/verify_mask.py", "."],
            cwd=tmp,
            check=True,
        )
    print(dest, len(entries) + 2, dest.stat().st_size, digest(dest))


if __name__ == "__main__":
    package()
