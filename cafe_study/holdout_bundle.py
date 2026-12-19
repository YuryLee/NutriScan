"""Bundle the new source files and numeric records, without images, caches or weights."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(os.environ["NUTRI_RUN"]).resolve()
code = Path(__file__).resolve().parent
out = (
    Path(os.environ["NUTRI_DATA"])
    / "NutriScan_deliverables"
    / "NutriScan-validation-audit.zip"
)
note = """# NutriScan 验证选轮实验复核包

## 复核结果

本地解压后，在复核包目录运行以下命令。需要 Python 3.10 或更高版本，无需安装额外包或使用 GPU。

```bash
python verify.py
```

脚本根据逐图记录独立计算训练集标准差、285 份验证评测和 54 份测试评测，检查 12 组训练模型的选轮以及 Qwen 零样本的两个中餐输入条件。最后复算主实验在 1,202 张共同有效图上的结果。校验成功时最后一行会显示文件数量。Linux 可用 `sha256sum -c SHA256SUMS` 查看全部记录的校验结果。

## 文件

- summary/main.csv 包含三种主要方法按各自有效图计算的结果。matched.csv、fair_macro.csv 分别为共同有效测试图的分场景结果和三场景等权平均。
- summary/all.csv 汇集所有方法、输入组合与指标。cross.csv 为遮挡消融，cross_matched.csv 固定各组图号。transfer.csv 和 tuning.csv 分别比较联合训练与视觉解冻策略。depth.csv 区分真实深度、全黑第二图和相同验证子集的配对比较。
- summary/selection.csv 和 validation.csv 提供验证选轮结果与逐轮明细。paired.csv 为基于图片配对和分组自助抽样的误差差值与区间。
- summary/lookup.csv 和 food.csv 对比逐项查表与直接预测。diagnostics.csv 使用真实标注核验成分表和总重影响，仅供误差分析。archive.csv 仅为早期方法在交集图片上的历史参照。
- balanced/split 存放划分、真值及哈希，models 存放训练配置、训练日志表、验证和测试预测。逐餐数据仅供本地复核，请依照原始数据集的使用约定处理。
- 名称中 r 和 q 分别对应 ResNet-50 和 Qwen3.5-9B。mask 表示中餐遮挡图训练，raw 表示中餐原图训练，items 表示逐项查表。q_items 是遮挡组。df_test 和 df_raw 分别表示相同中餐测试图的遮挡版和原图版。模型输出为空的图仍保留原始回答。

## 重跑训练

code 目录中是本轮新增或改动的实验代码，供合并到 [NutriScan 基础版本](https://github.com/YuryLee/NutriScan/tree/663993987e5bbc053115b4a5edd6a64ee774348a) 的副本。详见 [本轮实验说明](code/cafe_study/HOLDOUT.md)。训练还需要本地原始数据、依赖和通用预训练权重。请为新训练单独指定输出目录。此包不含餐图、模型权重、旧版报告和运行环境。

主实验遮挡中餐可定位的秤屏。两食堂测试数分别为 503、228，中餐为 477。以联合训练集的标签总体标准差归一化五项 MAE，指标、场景各自等权平均。第一食堂单库模型仅用第一食堂训练标签标准化和验证选轮。测试只使用已锁定的模型。此前的探索性实验接触过部分测试图片。
"""


def bundle():
    subprocess.run(
        [sys.executable, str(code / "holdout_verify.py"), str(root)], check=True
    )
    sums = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.zip")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:

        def add(name, content):
            assert name not in sums
            for local_path in (
                root,
                code,
                Path.home(),
                os.environ.get("NUTRI_SCRATCH"),
            ):
                if local_path and len(str(local_path)) > 3:
                    assert os.fsencode(local_path) + b"/" not in content, name
            sums[name] = hashlib.sha256(content).hexdigest()
            z.writestr(name, content)

        add("README.md", note.encode())
        add("verify.py", (code / "holdout_verify.py").read_bytes())
        for pattern in [
            "holdout*.py",
            "train_qwen.py",
            "HOLDOUT.md",
            "holdout_data/roster.csv",
            "dfood_displays.csv",
        ]:
            for path in sorted(code.glob(pattern)):
                add(
                    "code/cafe_study/" + path.relative_to(code).as_posix(),
                    path.read_bytes(),
                )
        for folder in ["balanced/split", "models", "summary", "joint_items"]:
            for f in sorted((root / folder).rglob("*")):
                if (
                    f.suffix not in {".json", ".csv"}
                    and f.name != "validation-curves.png"
                ):
                    continue
                if f.name in {"archive.json", "tables.json"}:
                    continue
                assert f.is_file() and not f.is_symlink()
                add(f.relative_to(root).as_posix(), f.read_bytes())
        weights = []
        for f in sorted((root / "models").glob("*/archive.json")):
            info = json.loads(f.read_text())
            weights.append(
                dict(
                    model=f.parent.name,
                    epoch=info["epoch"],
                    sha256=info["sha256"],
                    bytes=info["bytes"],
                )
            )
        for f in sorted((root / "models").glob("r_*/best.pt")):
            k = json.loads((f.parent / "selection.json").read_text())
            weights.append(
                dict(
                    model=f.parent.name,
                    epoch=k["epoch"],
                    sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                    bytes=f.stat().st_size,
                )
            )
        assert len(weights) == 12
        add("selected-hashes.json", (json.dumps(weights, indent=2) + "\n").encode())
        z.writestr(
            "SHA256SUMS", "".join(f"{sha}  {name}\n" for name, sha in sums.items())
        )
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        for name, sha in sums.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == sha
    tmp.replace(out)
    print(out, len(sums), out.stat().st_size)


if __name__ == "__main__":
    bundle()
