"""Make the comparison and its denominators easy to audit in Excel."""

import argparse
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from openpyxl.chart import LineChart, Reference

from cohort import FIELDS, read
from criteria import read_json
from summarize import OUT, NAMES, AREAS, SINGLE, DOMAINS

KEYS = ["热量 (kcal)", "重量 (g)", "蛋白质 (g)", "碳水 (g)", "脂肪 (g)"]
INK = "183438"
GREEN = "10695E"
GREY = "476368"
BEST = "DCF5EB"


def rgb(code):
    return PatternFill("solid", fgColor=code)


def add(w, title, head, widths, rows, freeze="B2", highlight=(), filtering=True):
    s = w.create_sheet(title)
    s.sheet_view.showGridLines = False
    s.freeze_panes = freeze
    s.sheet_properties.pageSetUpPr.fitToPage = True
    s.page_setup.orientation = "landscape"
    s.page_setup.fitToWidth = 1
    s.page_setup.fitToHeight = 0
    s.print_title_rows = "1:1"
    s.sheet_properties.tabColor = GREEN
    assert len(head) == len(widths)
    for i, wd in enumerate(widths, 1):
        s.column_dimensions[get_column_letter(i)].width = wd
    s.append(head)
    for x in rows:
        assert len(x) == len(head), (x, head)
        s.append(x)
    for idx, row in enumerate(s.iter_rows(), 1):
        s.row_dimensions[idx].height = 35 if idx == 1 else 26
        for j, c in enumerate(row, 1):
            c.font = Font(
                name="Microsoft YaHei",
                bold=idx == 1 or (idx, j) in highlight,
                color="FFFFFF" if idx == 1 else GREEN if (idx, j) in highlight else INK,
                size=10,
            )
            c.alignment = Alignment(
                vertical="center",
                horizontal="right" if isinstance(c.value, (float, int)) else "left",
                indent=1,
                wrap_text=True,
            )
            if isinstance(c.value, float):
                c.number_format = "0.00;[Red]-0.00;0.00"
            c.fill = rgb(
                GREEN
                if idx == 1
                else BEST
                if (idx, j) in highlight
                else "EFF5F3"
                if idx % 2 == 0
                else "FFFFFF"
            )
    if filtering:
        s.auto_filter.ref = s.dimensions
    return s


def append_notes(s, lines):
    cols = s.max_column
    for i, txt in enumerate(lines, s.max_row + 2):
        s.merge_cells(start_row=i, end_row=i, start_column=1, end_column=cols)
        c = s.cell(i, 1, txt)
        c.font = Font(name="Microsoft YaHei", color=GREY, size=10)
        c.alignment = Alignment(indent=1, vertical="center", wrap_text=True)
        s.row_dimensions[i].height = 37


def make(folder, path):
    info = read_json(folder / "selection.json")
    methods = info["models"]
    winner = info["strategy"]
    table = {(r["model"], r["split"]): r for r in read(folder / "metrics.csv")}
    order = (
        list(SINGLE)
        + ["paired_rgb", "sensor"]
        + (["blank"] if "blank" in methods else [])
        + ["joint_resnet", "joint"]
    )
    curves = read(folder / "curves.csv")
    lookup = {(r["model"], int(r["epoch"])): r for r in curves}

    def ep(m):
        return methods[m]["epoch"]

    def title(m):
        name = NAMES[m]
        if m in ("sensor", "paired_rgb", "joint", "blank"):
            name += "（" + NAMES[winner][0] + "）"
        return name

    w = Workbook()
    w.remove(w.active)
    w.properties.creator = "NutriScan"
    w.properties.title = "NutriScan · 视觉消融、深度对照与两库联合训练"
    other = folder.with_name(folder.name + "_validation")
    alternate = read_json(other / "selection.json")
    test_models = [*SINGLE, "sensor", "blank", "joint_resnet", "joint"]

    def matrix_sheet(sheet_name, rows, meta, focus):
        cols = [
            "数据集",
            "方法",
            "轮次",
            "择优综合分",
            *KEYS,
            "分域得分",
            "有效",
            "失败",
            "热量偏差",
            "重量偏差",
        ]
        sheet = add(
            w,
            sheet_name,
            cols,
            [24, 30, 9, 15, 15, 14, 16, 14, 13, 14, 10, 10, 15, 15],
            [
                [
                    AREAS[s],
                    title(m),
                    int(t["epoch"]),
                    meta[m]["score"] if m != "blank" else None,
                    *[float(t[k]) for k in FIELDS],
                    float(t["score"]),
                    int(t["n"]) - int(t["invalid"]),
                    int(t["invalid"]),
                    float(t["kcal_bias"]),
                    float(t["mass_bias"]),
                ]
                for t in rows
                for m, s in [(t["model"], t["split"])]
            ],
            "C2",
            {
                (i + 2, j)
                for i, t in enumerate(rows)
                for j in range(1, 15)
                if t["model"] in (focus, "sensor", "joint")
            },
        )
        for i in range(2, len(rows) + 2):
            for j in (4, 10):
                sheet.cell(i, j).number_format = "0.00000"
        return sheet

    main = matrix_sheet(
        "01 测试集择优 · 测试结果",
        [table[m, s] for s in DOMAINS for m in test_models if (m, s) in table],
        methods,
        winner,
    )
    append_notes(
        main,
        [
            "探索性分析。按测试集综合分最低选轮与策略，结果可能偏乐观。第 04 表列出相同轮次在验证集上的五项误差。第 12 表对照使用验证集选轮的结果。",
            "五项数值均为 MAE，越小越好。每项除以相应训练标签的总体标准差，五项等权后再按数据集等权平均。第 13 表列出标准化明细。",
            "单库训练只用 Café 1 的 2,595 张训练图，测试择优只看两个食堂，各占 50%。单库 DFood-TJ 仅做跨库测试。联合训练用 4,258 张 RGB 图，三个测试集各占 1/3。",
            "分域得分只看该行所在数据集。择优综合分是模型在选轮数据集上的均值。不同训练集的分母与参与数据集不同，跨训练条件请比较同一数据集上原单位的五项误差。",
            "绿色标记入选的单库 Qwen、对应 RGB-D 与联合 Qwen。遮深度只在推理时使用同一个 RGB-D 检查点，未单独选轮。区间均以已选轮次为条件，没有校正择优偏差。",
        ],
    )
    contrasts = read(folder / "paired.csv")

    def paired_sheet(label, subset):
        sel = [t for t in contrasts if subset(t)]
        return add(
            w,
            label,
            [
                "测试集",
                "比较模型",
                "参照模型",
                "指标",
                "有效数",
                "采集日或人数",
                "MAE 差\n前者减后者",
                "95% 下限",
                "95% 上限",
                "方向",
            ],
            [18, 31, 31, 16, 12, 16, 17, 16, 16, 21],
            [
                [
                    AREAS[t["split"]],
                    title(t["model"]),
                    title(t["reference"]),
                    KEYS[FIELDS.index(t["metric"])],
                    int(t["n"]),
                    int(t["groups"]),
                    float(t["difference"]),
                    float(t["low"]),
                    float(t["high"]),
                    "区间含零"
                    if float(t["low"]) <= 0 <= float(t["high"])
                    else "前者误差更低"
                    if float(t["high"]) < 0
                    else "前者误差更高",
                ]
                for t in sel
            ],
            "C2",
            {
                (i, j)
                for i, t in enumerate(sel, 2)
                for j in [4, 7]
                if t["metric"] in ["calories", "mass"]
            },
        )

    p = paired_sheet("02 深度对照", lambda r: r["model"] == "sensor")
    append_notes(
        p,
        [
            "比较模型的误差减去参照模型误差，负值代表 RGB-D 的 MAE 更低。第二张图是同餐真实测距图。测试遮深度时将第二张图变黑，不重新训练。"
        ],
    )
    paired_sheet("03 联合训练对照", lambda r: r["model"] in ("joint", "joint_resnet"))
    holdouts = ("val", "paired_val", "cafe2_val", "df_val")
    val = matrix_sheet(
        "04 同轮验证 · 五项结果",
        [table[m, s] for s in holdouts for m in order if (m, s) in table],
        methods,
        winner,
    )
    append_notes(
        val,
        [
            "本表使用第 01 表在测试集上选中的轮次。分域得分取本行验证集的标准化平均值。Café 1 的 RGB-D 验证与对应单张 RGB 均排除缺失深度的 1 张图，保留 323 张。"
        ],
    )
    models = [m for m in order if m != "blank"]
    chart = add(
        w,
        "05 测试择优曲线",
        ["轮次"] + [title(m) for m in models],
        [11] + [20] * len(models),
        [[i] + [float(lookup[m, i]["score"]) for m in models] for i in range(1, 16)],
        "B2",
        {(ep(m) + 1, j) for j, m in enumerate(models, 2)},
        False,
    )
    chart.row_dimensions[1].height = 60
    for row in list(chart.rows)[1:]:
        for c in row[1:]:
            c.number_format = "0.00000"
    for label, a, b, anchor in [
        ("单库 · 两个食堂的平均测试分", 2, 6, "A19"),
        ("深度对照 · 同一批测试图", 7, 8, "A42"),
        ("联合训练 · 三个测试集平均分", 9, 10, "A65"),
    ]:
        plot = LineChart()
        plot.title = label
        plot.y_axis.title = "五项标准化平均 MAE"
        plot.x_axis.title = "训练轮次"
        plot.width = 26
        plot.height = 11
        plot.legend.position = "b"
        plot.add_data(
            Reference(chart, min_col=a, max_col=b, min_row=1, max_row=16),
            titles_from_data=True,
        )
        plot.set_categories(Reference(chart, min_col=1, min_row=2, max_row=16))
        for ln, col in zip(
            plot.series, ["526C7F", "2268A0", "BF6426", "855B99", "178463"]
        ):
            ln.graphicalProperties.line.solidFill = col
            ln.smooth = False
        chart.add_chart(plot, anchor)
    details = add(
        w,
        "06 测试 · 每轮明细",
        [
            "方法",
            "轮次",
            "训练损失",
            "测试综合分",
            "选中",
            "测试数据集",
            "域内分数",
            "无效",
            "总样本",
            *KEYS,
        ],
        [32, 11, 17, 18, 10, 20, 16, 12, 13, 17, 15, 16, 15, 15],
        [
            [
                title(m),
                e,
                float(lookup[m, e]["training_loss"]),
                float(lookup[m, e]["score"]),
                "是" if e == ep(m) else "",
                AREAS[t["split"]],
                float(t["score"]),
                int(t["invalid"]),
                int(t["n"]),
                *[float(t[k]) for k in FIELDS],
            ]
            for t in read(folder / "selection_scores.csv")
            for m, e in [(t["model"], int(t["epoch"]))]
        ],
        "C2",
    )
    for row in list(details.rows)[1:]:
        for j in [2, 3, 6]:
            row[j].number_format = "0.00000"
    paired_sheet("07 视觉消融配对", lambda r: r["model"] in SINGLE)
    add(
        w,
        "08 热量分层",
        ["测试集", "方法", "真实 kcal", "有效", "热量 MAE", "热量偏差", "重量偏差"],
        [22, 33, 17, 12, 18, 18, 18],
        [
            [
                AREAS[t["split"]],
                title(t["model"]),
                "< 400" if t["group"] == "lt400" else "≥ 400",
                int(t["n"]),
                *[float(t[k]) for k in ("mae", "bias", "mass_bias")],
            ]
            for t in read(folder / "strata.csv")
            if t["split"] in DOMAINS
        ],
    )
    desc = [
        [
            "数据划分",
            "第一食堂的 649 张按采集日分成验证 324 张、测试 325 张。第二食堂的 228 张也按采集日划为 114 / 114。单库主表使用两个食堂的测试集选轮。",
        ],
        [
            "DFood-TJ",
            "清理混标、重复图片与重复份量后，按参与者隔离训练 1,663 张（81 人）、验证 238 张（5 人）、测试 239 张（5 人）。部分照片中能看到电子秤。",
        ],
        [
            "训练设置",
            "有效批量 32，15 轮，Adam，种子 42。训练集拟合目标标准化。ResNet 回归目标采用标准化 MSE，Qwen 生成五项 JSON，训练损失为答案词元交叉熵。",
        ],
        [
            "Qwen3.5-9B",
            "四组独立微调。语言 LoRA 秩 16，α 32，学习率 1e-4。B 再加训连接层，学习率 1e-5。C 或 D 在 B 的范围上开放视觉末四层或整个编码器，学习率 2e-6。",
        ],
        [
            "深度输入",
            "由同餐的 16 位传感器图转换，20 cm 为白色，50 cm 为暗灰，黑色表示无测距。RGB 和深度图分别占 100 个视觉 token。",
        ],
        [
            "五项标准差",
            "单库训练依次为 "
            + "、".join(f"{methods['train_only']['scales'][k]:.4f}" for k in FIELDS)
            + "。联合训练为 "
            + "、".join(f"{methods['joint']['scales'][k]:.4f}" for k in FIELDS)
            + "。顺序同主表。",
        ],
        [
            "评分",
            "偏差是预测减真值的均值。MAE 按有效样本等权平均。同图差值只使用双方共同有效图。区间按同一采集日或同一参与者整组重采样 10,000 次。",
        ],
        [
            "限制",
            "原先的留出样本曾做过历史评测。训练与留出间可能存在同盘的相邻扫描。各配置仅训练一个种子，区间不包含多次训练波动，未校正多重比较。",
        ],
    ]
    note = add(w, "09 实验设置", ["项目", "说明"], [25, 105], desc, filtering=False)
    for i in range(2, len(desc) + 2):
        note.row_dimensions[i].height = 55
    add(
        w,
        "10 图号划分",
        ["用途", "餐号", "采集日或匿名参与者"],
        [26, 30, 31],
        [
            [AREAS[t["split"]], t["dish_id"], t["cluster"]]
            for t in read(folder / "split_ids.csv")
        ],
    )
    add(
        w,
        "11 逐餐预测",
        ["数据集", "餐号", "方法", "轮次"]
        + [p + k for p in ["真值 · ", "预测 · "] for k in KEYS],
        [25, 26, 31, 10] + [18] * 10,
        [
            [
                AREAS[t["split"]],
                t["dish_id"],
                title(t["model"]),
                int(t["epoch"]),
                *[
                    float(t[p + k]) if t[p + k] else None
                    for p in ("true_", "pred_")
                    for k in FIELDS
                ],
            ]
            for t in read(folder / "predictions.csv")
        ],
        "D2",
    )
    alt_table = {(r["model"], r["split"]): r for r in read(other / "metrics.csv")}
    alt = matrix_sheet(
        "12 验证集择优 · 对照",
        [
            alt_table[m, s]
            for s in DOMAINS + holdouts
            for m in order
            if (m, s) in alt_table
        ],
        alternate["models"],
        alternate["strategy"],
    )
    append_notes(
        alt,
        [
            "本表按每种配置各自的验证综合分选轮，上半部分为测试结果，下半部分为验证结果。单库只用两个食堂的验证集，联合训练加入 DFood-TJ 验证集。",
            "验证择优的单库 Qwen 策略为 "
            + title(alternate["strategy"])
            + "。后续深度和联合训练的参数范围固定为主表选定的 "
            + title(winner)
            + "，本表只重新选轮。",
        ],
    )
    norm = add(
        w,
        "13 标准化明细",
        ["数据集", "方法", "轮次", "分域得分"]
        + [f"标准化 · {x}" for x in ("热量", "重量", "蛋白质", "碳水", "脂肪")]
        + ["训练标准差 · " + k for k in KEYS],
        [25, 31, 10, 14] + [19] * 5 + [23] * 5,
        [
            [
                AREAS[s],
                title(m),
                ep(m),
                float(r["score"]),
                *[float(r[k]) / methods[m]["scales"][k] for k in FIELDS],
                *[methods[m]["scales"][k] for k in FIELDS],
            ]
            for s in DOMAINS + holdouts
            for m in order
            if (r := table.get((m, s)))
        ],
        "C2",
    )
    for row in list(norm.rows)[1:]:
        for c in row[3:]:
            c.number_format = "0.00000"
    altcurves = {(r["model"], int(r["epoch"])): r for r in read(other / "curves.csv")}
    ref = add(
        w,
        "14 验证 · 每轮明细",
        [c.value.replace("测试", "验证") for c in details[1]],
        [32, 11, 17, 18, 10, 24, 16, 12, 13, 17, 15, 16, 15, 15],
        [
            [
                title(m),
                e,
                float(altcurves[m, e]["training_loss"]),
                float(altcurves[m, e]["score"]),
                "是" if e == alternate["models"][m]["epoch"] else "",
                AREAS[t["split"]],
                float(t["score"]),
                int(t["invalid"]),
                int(t["n"]),
                *[float(t[k]) for k in FIELDS],
            ]
            for t in read(other / "selection_scores.csv")
            for m, e in [(t["model"], int(t["epoch"]))]
        ],
        "C2",
    )
    for row in list(ref.rows)[1:]:
        for j in (2, 3, 6):
            row[j].number_format = "0.00000"
    common = add(
        w,
        "15 共同有效图",
        ["测试集", "方法", "轮次", "共同有效", *KEYS],
        [21, 33, 11, 14, 17, 17, 17, 17, 17],
        [
            [
                AREAS[t["split"]],
                title(t["model"]),
                ep(t["model"]),
                int(t["n"]),
                *[float(t[k]) for k in FIELDS],
            ]
            for t in read(folder / "common.csv")
        ],
        "C2",
    )
    append_notes(
        common,
        [
            "仅保留同一测试集上表内所有方法均成功给出完整五项数值的餐图。使用第 01 表的轮次，便于核查输出失败对比较的影响。"
        ],
    )
    regions = {"original": "原图", "screen": "遮挡显示区", "control": "等面积对照"}
    display = add(
        w,
        "16 电子秤读数检查",
        [
            "模型",
            "轮次",
            "输入",
            "有框",
            "共同有效",
            "该输入失败",
            *KEYS,
            "重量完全命中",
        ],
        [30, 11, 19, 11, 14, 16, 17, 17, 17, 17, 17, 18],
        [
            [
                title(m),
                ep(m),
                regions[t["variant"]],
                int(t["eligible"]),
                int(t["n"]),
                int(t["invalid"]),
                *[float(t[k]) for k in FIELDS],
                int(t["exact_mass"]),
            ]
            for m in ("joint_resnet", "joint")
            for t in read(folder.parent / "display" / (m + ".csv"))
        ],
        "D2",
        {(r, j) for r in (3, 6) for j in range(1, 13)},
    )
    append_notes(
        display,
        [
            "从中餐测试集 239 张中，按显示区能否定位标出 199 张。每个模型只比较三种输入下都成功输出五项的同一批图片。重量完全命中数按误差小于 0.000001 g 计算。",
            "遮挡区域采用中灰色，等面积对照位于图像的另一侧，可能遮挡部分食物。这项事后分析不参与选轮，也无法代替在自然无电子秤场景中的评测。",
        ],
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    w.save(path)
    check = load_workbook(path, read_only=True)
    assert (
        len(check.worksheets) == 16
        and check.worksheets[10].max_row == len(read(folder / "predictions.csv")) + 1
    )
    check.close()
    print(path, path.stat().st_size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT.parent / "NutriScan-balanced.xlsx")
    ap.add_argument("--folder", type=Path, default=OUT)
    args = ap.parse_args()
    make(args.folder, args.out)
