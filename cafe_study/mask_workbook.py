"""Generate the domain tables, the four-condition experiment and paired audit data."""

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font
from openpyxl.chart import LineChart, Reference
from workbook import add, append_notes, rgb
from mask_tables import (
    DEST,
    TITLE,
    NAMES,
    MODELS,
    SETS,
    HEAD,
    TERMS,
    FIELD,
    CHANGES,
    NOTES,
    Study,
    table,
    values,
)


def fmt(s, cols, fmt="0.0000"):
    for row in s.iter_rows(min_row=2):
        for j in cols:
            row[j - 1].number_format = fmt


def change(c, digits=2):
    if c.value is None:
        return
    better = c.value < 0
    c.fill = rgb("DDF4EA" if better else "FBE9DF" if c.value > 0 else "EDF1F3")
    c.font = Font(
        name="Microsoft YaHei",
        bold=True,
        color="075E50" if better else "963E13" if c.value > 0 else "556372",
        size=10,
    )
    pattern = "0." + "0" * digits
    c.number_format = "+" + pattern + ";-" + pattern + ";" + pattern


def sheets(w, st):
    items = []
    for d in SETS:
        for m in MODELS:
            for cond in NAMES:
                r = st.vals[m, d, cond]
                items.append(
                    [
                        SETS[d],
                        MODELS[m],
                        NAMES[cond],
                        r["epoch"],
                        r["n"] - r["invalid"],
                        *values(r),
                        st.best[m, cond]["score"],
                    ]
                )
            items.append(
                [
                    SETS[d],
                    MODELS[m],
                    "遮挡 − 原图",
                    None,
                    None,
                    *st.changes(m, d),
                    st.best[m, "masked"]["score"] - st.best[m, "visible"]["score"],
                ]
            )
    s = add(
        w,
        "三域总表",
        ["测试集", "模型", "训练及测试", "轮次", "有效餐数", *HEAD, "三域综合分"],
        [15, 16, 18, 10, 12, 14, 13, 14, 13, 13, 12, 15],
        items,
        "D2",
        filtering=False,
    )
    fmt(s, [11, 12], "0.00000")
    for j in range(4, 20, 3):
        for i in range(6, 13):
            change(s.cell(j, i), 5 if i >= 11 else 2)
    ordered = sorted(
        (r for (m, c, _), r in st.curves.items() if m == "qwen" and c == "masked"),
        key=lambda r: r["score"],
    )
    ranks = [
        next(
            row
            for row in table("all_metrics")
            if row["model"] == "qwen"
            and row["domain"] == "dfood"
            and row["train"] == "masked"
            and row["epoch"] == v["epoch"]
        )
        for v in ordered[:2]
    ]
    sensitivity = (
        f"遮挡 Qwen D 综合分最好的两轮是第 {ranks[0]['epoch']}、{ranks[1]['epoch']} 轮。"
        f"两轮综合分只差 {ordered[1]['score'] - ordered[0]['score']:.5f}，中餐热量 MAE 分别为 {ranks[0]['calories']:.2f} 和 {ranks[1]['calories']:.2f} kcal。"
    )
    append_notes(
        s, [NOTES[n] for n in (2, 3, 5)] + [sensitivity] + [NOTES[n] for n in (1, 0, 4)]
    )
    s.sheet_format.defaultRowHeight = 22
    items = []
    for m in MODELS:
        for d in SETS:
            u = st.vals[m, d, "visible"]
            v = st.vals[m, d, "masked"]
            for k in TERMS:
                p = st.pairs["retrain", m, d, k]
                items.append(
                    [
                        SETS[d],
                        MODELS[m],
                        FIELD[k],
                        u[k],
                        v[k],
                        v[k] - u[k],
                        (v[k] - u[k]) / u[k],
                        p["paired"],
                        p["lo"],
                        p["hi"],
                        p["wins"],
                        p["ties"],
                    ]
                )
    s = add(
        w,
        "逐项变化",
        [
            "测试集",
            "模型",
            "指标",
            "原图",
            "遮挡重训",
            "差值",
            "相对变化",
            "配对数",
            "区间下限",
            "区间上限",
            "误差减小",
            "误差持平",
        ],
        [16, 16, 15, 13, 14, 13, 14, 12, 14, 14, 13, 13],
        items,
        "D2",
    )
    for row in list(s.rows)[1:]:
        n = 5 if row[2].value == "域分" else 2
        for j in (4, 5, 9, 10):
            row[j - 1].number_format = "0." + "0" * n
        change(row[5], n)
        change(row[6])
        row[6].number_format = "+0.00%;-0.00%;0.00%"
    append_notes(
        s,
        [
            NOTES[5],
            "差值来自各自选中轮次的有效样本。配对区间只取双方均有有效输出的餐，分组及完整口径见「配对区间」。",
        ],
    )
    items = []
    for r in st.control_rows():
        items.append(
            [
                MODELS[r["model"]],
                NAMES[r["train"]],
                NAMES[r["test"]],
                r["epoch"],
                r["n"] - r["invalid"],
                *values(r),
                r["exact"],
                r["median"],
                r["p90"],
            ]
        )
    s = add(
        w,
        "中餐固定权重",
        [
            "模型",
            "训练图",
            "测试图",
            "轮次",
            "有效餐数",
            *HEAD,
            "克数全对",
            "重量中位误差 g",
            "重量 P90 g",
        ],
        [16, 13, 13, 10, 12, 14, 13, 14, 12, 12, 13, 13, 18, 15],
        items,
        "D2",
    )
    fmt(s, [11], "0.00000")
    append_notes(
        s,
        [
            "一份权重对同一批 477 餐分别用原图和遮挡图推理，测试图切换后不再选轮。每个模型的第一行和第三行对应主实验。",
            "克数全对指重量绝对误差小于 0.000001 g 的餐数。后两列为重量绝对误差的第 50 和第 90 百分位。",
            "此处的原图保留现场所有线索。灰块也改变了局部外观，不能把差值全部归因于读取数字。",
        ],
    )
    items = [
        [ep] + [st.curves[m, c, ep]["score"] for m in MODELS for c in NAMES]
        for ep in range(1, 16)
    ]
    hi = {
        (st.best[m, c]["epoch"] + 1, j)
        for j, (m, c) in enumerate([(m, c) for m in MODELS for c in NAMES], 2)
    }
    s = add(
        w,
        "选轮曲线",
        ["轮次"] + [MODELS[m] + " · " + NAMES[c] for m in MODELS for c in NAMES],
        [12, 23, 23, 23, 23],
        items,
        "B2",
        hi,
        False,
    )
    fmt(s, range(2, 6), "0.00000")
    chart = LineChart()
    chart.title = "三域综合分随训练轮次的变化"
    chart.x_axis.title = "轮次"
    chart.y_axis.title = "标准化 MAE"
    chart.y_axis.scaling.min = max(0, round(min(min(a[1:]) for a in items) - 0.025, 2))
    chart.add_data(
        Reference(s, min_col=2, max_col=5, min_row=1, max_row=16), titles_from_data=True
    )
    chart.set_categories(Reference(s, min_col=1, min_row=2, max_row=16))
    for j, ser in enumerate(chart.series):
        ser.graphicalProperties.line.solidFill = [
            "D28A50",
            "A44417",
            "45AFA0",
            "07665A",
        ][j]
        ser.graphicalProperties.line.width = 26000
        if j % 2 == 0:
            ser.graphicalProperties.line.prstDash = "dash"
    chart.legend.position = "b"
    chart.width = 20
    chart.height = 10
    s.add_chart(chart, "A19")
    append_notes(s, ["浅绿色标出各列的最低值。所有组独立选轮，测试结果可能偏乐观。"])
    items = []
    for r in table("epochs"):
        m, c = r["model"], r["train"]
        items.append(
            [
                MODELS[m],
                NAMES[c],
                r["epoch"],
                "入选" if r["epoch"] == st.best[m, c]["epoch"] else "",
                r["loss"],
                *[r[d] for d in SETS],
                r["score"],
                r["invalid"],
            ]
        )
    s = add(
        w,
        "逐轮综合分",
        [
            "模型",
            "条件",
            "轮次",
            "选轮",
            "训练损失",
            *SETS.values(),
            "综合分",
            "无效餐数",
        ],
        [16, 13, 10, 12, 14, 13, 13, 15, 14, 13],
        items,
        "D2",
    )
    fmt(s, range(5, 10), "0.00000")
    append_notes(
        s,
        [
            "ResNet-50 的训练损失为标准化目标的 MSE，Qwen D 为目标文本的交叉熵。不同模型的训练损失不可直接比较。"
        ],
    )
    items = [
        [
            MODELS[r["model"]],
            NAMES[r["train"]],
            r["epoch"],
            SETS[r["domain"]],
            r["n"],
            r["invalid"],
            *values(r),
        ]
        for r in table("all_metrics")
    ]
    s = add(
        w,
        "逐轮五项",
        ["模型", "条件", "轮次", "测试集", "餐数", "无效餐数", *HEAD],
        [16, 13, 11, 16, 11, 12, 14, 13, 14, 13, 13, 13],
        items,
        "E2",
    )
    fmt(s, [12], "0.00000")
    items = [
        [MODELS[r["model"]], SETS[r["domain"]], r["epoch"], r["n"], *values(r)]
        for r in table("paired_epochs")
    ]
    s = add(
        w,
        "同轮差值",
        ["模型", "测试集", "同一轮次", "配对餐数", *HEAD],
        [16, 16, 13, 14, 14, 13, 14, 13, 13, 13],
        items,
        "D2",
    )
    for row in list(s.rows)[1:]:
        for j in range(4, 10):
            change(row[j], 5 if j == 9 else 2)
    append_notes(
        s,
        [
            "固定同一轮次，计算遮挡重训减原图的 MAE 差值。每一行只取该轮双方均有效的餐。负值表示改善。各轮相关，不能当成独立重复。"
        ],
    )
    items = []
    for r in table("paired_intervals"):
        m = r["model"]
        items.append(
            [
                CHANGES[r["type"]],
                (MODELS | NAMES)[m],
                SETS[r["domain"]],
                FIELD[r["metric"]],
                r["paired"],
                r["groups"],
                *[
                    r[k]
                    for k in ("before", "after", "change", "lo", "hi", "wins", "ties")
                ],
            ]
        )
    s = add(
        w,
        "配对区间",
        [
            "计算方向",
            "模型或条件",
            "测试集",
            "指标",
            "配对数",
            "组数",
            "前值",
            "后值",
            "差值",
            "95% 下限",
            "95% 上限",
            "误差减小",
            "误差持平",
        ],
        [38, 16, 16, 15, 12, 10, 13, 13, 13, 14, 14, 13, 13],
        items,
        "E2",
    )
    fmt(s, range(7, 12), "0.00000")
    for row in list(s.rows)[1:]:
        change(row[8], 5 if row[3].value == "域分" else 2)
    append_notes(
        s,
        [
            "按采集日或参与者成组重采样 10,000 次。每次保留同一组中的全部配对餐，按餐平均，取 2.5% 和 97.5% 分位数。",
            "区间固定所选权重，未校正选轮、不同种子训练差异及多重比较。前值为减数，后值为被减数。",
        ],
    )

    for m in MODELS:
        keys = {
            "true": "真值",
            "visible": "原图",
            "masked": "遮挡重训",
            "test_only": "仅测试遮挡",
            "restore": "恢复原图",
        }
        items = [
            [SETS[r["domain"]], r["dish_id"], r["group"]]
            + [r[cond + "_" + k] for cond in keys for k in TERMS[:-1]]
            for r in table("predictions")
            if r["model"] == m
        ]
        assert len(items) == 1354
        s = add(
            w,
            MODELS[m] + " 逐餐",
            ["测试集", "餐食编号", "分组"]
            + [
                prefix + " · " + label
                for prefix in keys.values()
                for label in HEAD[:-1]
            ],
            [16, 23, 21] + [20] * 25,
            items,
            "D2",
        )
        append_notes(
            s,
            [
                "最后两组只在 DFood-TJ 测试图上进行。前者使用未遮挡训练的模型，后者使用遮挡训练的模型。所有数值保留原始精度。"
            ],
        )
    rows = list(zip(["训练", "合并测试", "分数", "选轮", "处理", "解释"], NOTES))
    rows += [
        (
            "遮挡范围",
            "DFood-TJ 原训练集 1,141 / 1,663，原验证集 238 / 238，原测试集 238 / 239。其余 523 张未见读数，保持原图。两个食堂均保留原图。",
        ),
        (
            "ResNet-50",
            "ImageNet-1K V2 初始化，随机五维回归头。Adam，学习率 0.0001，批量 32，种子 42。",
        ),
        (
            "Qwen D",
            "Qwen3.5-9B 原始基座，解冻全部 27 层视觉编码器和连接层，语言 LoRA r=16、α=32。三部分学习率分别为 2×10⁻⁶、10⁻⁵、10⁻⁴，批量 32，种子 42。",
        ),
        (
            "有效输出",
            "Qwen D 的五项均为有限数值才有效。解析失败单列并从该轮 MAE 中剔除。ResNet-50 保留原始回归值。",
        ),
        (
            "可见性",
            "原图来自真实采集环境，秤屏可能已被盘子挡住。覆盖区域包含部分边框，保留秤体和餐具等视觉信息。不能据此推断自然无秤场景的误差。",
        ),
    ]
    rows.extend(
        (label + " σ", f"{st.selection['sd'][k]:.9f}")
        for label, k in zip(HEAD, TERMS[:-1])
    )
    s = add(
        w,
        "实验口径",
        ["项目", "说明及训练集标准差"],
        [23, 107],
        rows,
        "B2",
        filtering=False,
    )
    for i in range(2, len(rows) + 2):
        s.row_dimensions[i].height = 49 if i <= 12 else 26
    for s in w.worksheets:
        s.sheet_view.zoomScale = 85
        s.page_setup.paperSize = s.PAPERSIZE_A3
        s.sheet_view.zoomScaleNormal = 85


def writebook():
    st = Study()
    wb = Workbook()
    wb.remove(wb.active)
    sheets(wb, st)
    DEST.mkdir(exist_ok=True, parents=True)
    file = DEST / (TITLE + ".xlsx")
    wb.save(file)
    saved = load_workbook(file, read_only=True, data_only=True)
    assert len(saved.worksheets) == 11 and saved["逐轮五项"].max_row == 181
    assert (
        saved["三域总表"]["G3"].value == st.vals["resnet", "cafe1", "masked"]["mass"]
        or abs(
            saved["三域总表"]["G3"].value - st.vals["resnet", "cafe1", "masked"]["mass"]
        )
        < 1e-10
    )
    saved.close()
    print(file, file.stat().st_size)


if __name__ == "__main__":
    writebook()
