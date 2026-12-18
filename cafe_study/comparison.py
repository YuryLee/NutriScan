"""Export all five unrounded-source metrics to compact Markdown tables."""

import argparse
from pathlib import Path

from cohort import read, FIELDS
from criteria import read_json
from summarize import OUT, AREAS, DOMAINS, NAMES, SINGLE

HEADER = [
    "方法",
    "轮次",
    "有效/总图数",
    "热量 kcal",
    "重量 g",
    "蛋白质 g",
    "碳水 g",
    "脂肪 g",
    "分域分",
]


def table(titles, values):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"

    return "\n".join(
        [line(titles), line(["---"] + ["---:"] * (len(titles) - 1)), *map(line, values)]
    )


def make(folder):
    alt = folder.with_name(folder.name + "_validation")
    cfg, ref = [read_json(x / "selection.json") for x in (folder, alt)]
    members = cfg["models"]
    base = cfg["strategy"]
    group = NAMES[base][0]
    models = [
        m
        for m in [*SINGLE, "paired_rgb", "sensor", "blank", "joint_resnet", "joint"]
        if m in members
    ]

    def name(m):
        return NAMES[m] + (
            "（" + group + "）"
            if m in ("paired_rgb", "sensor", "blank", "joint")
            else ""
        )

    parts = [
        "# NutriScan 餐食估算实验对照",
        "主结果按**测试集**五项标准化 MAE 的平均值最低选轮。测试集参与了轮次和策略选择，结果有偏乐观的风险。下方另列验证集选轮的对照。所有原单位误差均为 MAE，越小越好。",
        "单库模型在 Café 1 的 2,595 张图上训练。Café 1 和 Café 2 各占选轮分数的 50%，中餐只测迁移。联合模型再加入 1,663 张 DFood-TJ 训练图，三个数据集等权选轮。验证/测试图数依次为 324/325、114/114、238/239。",
        "先将五项 MAE 各自除以该项训练标签的总体标准差，平均后得到分域分，再按数据集等权平均得到综合分。单库和联合训练的分母与选轮数据集不同，横向比较请看同一测试集中的五项 MAE。",
        "## 各模型选中的轮次",
        table(
            ["方法", "测试选轮", "测试综合分", "验证选轮", "验证综合分"],
            [
                [
                    name(m),
                    members[m]["epoch"],
                    f"{members[m]['score']:.5f}",
                    ref["models"][m]["epoch"],
                    f"{ref['models'][m]['score']:.5f}",
                ]
                for m in models
                if m != "blank"
            ],
        ),
        "按测试集择优，Qwen 选中 **"
        + name(base)
        + "**。按验证集择优，选中 **"
        + name(ref["strategy"])
        + "**。各组训练 15 轮。ResNet 仅使用训练标签拟合标准化参数，Qwen 直接生成五项数值。",
    ]
    if "sensor" in members:
        parts.append(
            "RGB-D 和联合训练均从通用预训练基座重新开始，训练范围沿用测试集择优选出的策略。遮深度对照在同一个 RGB-D 检查点上用黑图替换测距图。配对 RGB 与 RGB-D 验证都排除一张深度图缺失的 Café 1 样本。"
        )

    def show(source, heading, domains, skip_pair=False):
        ix = {(r["model"], r["split"]): r for r in read(source / "metrics.csv")}
        parts.append("## " + heading)
        for s in domains:
            data = []
            for m in models:
                if m == "paired_rgb" and skip_pair:
                    continue
                code = (
                    "paired_val" if m in ("paired_rgb", "sensor") and s == "val" else s
                )
                v = ix.get((m, code))
                if v:
                    data.append(
                        [
                            name(m),
                            v["epoch"],
                            f"{int(v['n']) - int(v['invalid'])}/{v['n']}",
                            *[f"{float(v[k]):.2f}" for k in FIELDS],
                            f"{float(v['score']):.5f}",
                        ]
                    )
            if data:
                parts.extend(["### " + AREAS[s], table(HEADER, data)])

    show(folder, "测试集择优后的测试结果", DOMAINS, True)
    show(folder, "同一轮在验证集上的结果", ("val", "cafe2_val", "df_val"))
    show(alt, "按验证集选轮后的测试结果", DOMAINS)
    if "joint" in members:
        conditions = {
            "original": "原图",
            "screen": "遮挡秤显示区",
            "control": "等面积对照",
        }
        results = [
            r
            for key in ("joint_resnet", "joint")
            for r in read(folder.parent / "display" / (key + ".csv"))
        ]
        parts.extend(
            [
                "## 中餐电子秤读数遮挡检查",
                "从 239 张中餐测试图中定位到 199 张可见电子秤显示区的图。在各模型的三种输入均有效的同一批图上计算。完全命中数表示预测重量与标签相同的图数。此项检查只使用已选好的联合模型，未用于选轮。",
                table(
                    ["方法", "输入", "有效", *HEADER[3:8], "重量完全命中"],
                    [
                        [
                            name(t["model"]),
                            conditions[t["variant"]],
                            t["n"],
                            *[f"{float(t[k]):.2f}" for k in FIELDS],
                            t["exact_mass"],
                        ]
                        for t in results
                    ],
                ),
                "Qwen 对电子秤显示区域高度敏感。对照矩形有时也会盖住食物，这项事后检查无法代替真实无秤场景下的测试。",
            ]
        )
    parts.append(
        "五项字段都可解析的图才计入 MAE。Café 2 缺失的四项整餐营养标签采用食材标注求和，重量保留原始值。中餐测试集仅覆盖 5 位参与者。历史实验使用过这些留出数据，单次训练的结果无法反映随机种子带来的变化。"
    )
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--folder", type=Path, default=OUT)
    args.add_argument("--out", type=Path, required=True)
    a = args.parse_args()
    a.out.write_text(make(a.folder), encoding="utf8")
