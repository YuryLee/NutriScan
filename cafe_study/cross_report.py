"""Side-by-side tables of all four combinations, fixed checkpoint within training condition."""

from itertools import product
from openpyxl import Workbook, load_workbook
from workbook import add, append_notes, rgb
from cohort import FIELDS, DATA
from mask_tables import MODELS, SETS, HEAD, NAMES, DEST, NOTES
from cross_display import OUT, FLAGS, DOMAINS, KEYS, VIS, HID, summarize
from mask_brief import CSS, fmt_grid

FILE = "NutriScan-display-2x2"
METRICS = (*KEYS, "macro")
ORDER = list(product(MODELS, FLAGS, FLAGS))
GRID_HEAD = ["模型", "训练图", "测试图", "轮次", *HEAD[:5], "中餐分", "三域综合分"]
CONTRAST = {
    "restore_after_masked_training": "遮挡训练，测试原图减遮挡",
    "hide_after_visible_training": "原图训练，测试遮挡减原图",
    "compare_train_on_visible": "原图测试，训练遮挡减原图",
    "compare_train_on_masked": "遮挡测试，训练遮挡减原图",
}
LABELS = dict(zip(KEYS, HEAD))
SELECTION = "同一训练条件下固定一份权重。原图训练用原图测试选轮，遮挡训练用遮挡测试选轮。切换测试条件时不再选轮。测试集参与选轮，结果可能偏乐观。"
MASK_NOTE = "原图和遮挡仅指 DFood-TJ 的秤屏处理。Café 1 和 Café 2 始终使用原图，切换测试条件时复用同一批食堂预测。"
PROTOCOL = "遮挡覆盖中餐训练图 1,141 / 1,663 张和测试图 476 / 477 张，其余未见读数。缩放前填入中灰色，秤体和餐具等信息仍在。"


def labels(key):
    m, tr, te = key
    return [MODELS[m], NAMES[tr], NAMES[te]]


def main_grid(tables):
    return [
        labels(k)
        + [tables[(*k, "dfood")]["epoch"]]
        + [float(tables[(*k, "dfood")][metric]) for metric in METRICS]
        for k in ORDER
    ]


def format_scores(ws, *cols):
    for row in list(ws.rows)[1:]:
        for j in cols:
            row[j - 1].number_format = "0.00000"


def write_book(tables, diags, contrasts, samples):
    wb = Workbook()
    wb.remove(wb.active)
    grid = main_grid(tables)
    wins = set()
    for start in (0, 4):
        for j in range(4, 11):
            idx = min(range(start, start + 4), key=lambda i: grid[i][j])
            wins.add((idx + 2, j + 1))
    s = add(
        wb,
        "四种组合",
        GRID_HEAD,
        [17, 12, 12, 9, 15, 13, 14, 13, 13, 14, 16],
        grid,
        "D2",
        wins,
        False,
    )
    format_scores(s, 10, 11)
    append_notes(
        s,
        [
            "前五项为 DFood-TJ 477 餐的平均绝对误差，绿色为同一模型四个组合内各列最低值。Qwen D 为 Qwen3.5-9B 解冻全部视觉编码器与连接层，语言侧使用 LoRA。",
            MASK_NOTE,
            NOTES[2],
            SELECTION,
            PROTOCOL,
            NOTES[0],
            NOTES[1],
        ],
    )
    items = []
    for d in DOMAINS:
        for k in ORDER:
            r = tables[(*k, d)]
            items.append(
                [
                    SETS[d],
                    *labels(k),
                    r["epoch"],
                    r["n"],
                    *[float(r[f]) for f in METRICS],
                ]
            )
    s = add(
        wb,
        "三测试集明细",
        [
            "测试集",
            "模型",
            "中餐训练图",
            "中餐测试图",
            "轮次",
            "餐数",
            *HEAD,
            "三域综合分",
        ],
        [16, 16, 15, 15, 9, 10, 15, 13, 14, 13, 13, 13, 16],
        items,
        "E2",
    )
    format_scores(s, 12, 13)
    append_notes(
        s, [MASK_NOTE, "三域综合分对每个组合只有一个值，随对应组合在三组中重复列出。"]
    )
    items = []
    for row in diags:
        k = (row["model"], row["train"], row["test"])
        items.append(
            labels(k)
            + [
                row[t]
                for t in (
                    "exact_g",
                    "median_g",
                    "p90_g",
                    "median_kcal",
                    "p90_kcal",
                    "bias_kcal",
                    "large_kcal",
                    "high_carb",
                )
            ]
        )
    s = add(
        wb,
        "中餐误差分布",
        [
            "模型",
            "训练图",
            "测试图",
            "克数全对",
            "重量中位数 g",
            "重量 P90 g",
            "热量中位数 kcal",
            "热量 P90 kcal",
            "热量偏差 kcal",
            "热量误差超过 300 kcal",
            "碳水占预测重量 ≥ 90%",
        ],
        [17, 12, 12, 14, 16, 15, 18, 16, 16, 19, 19],
        items,
        "D2",
    )
    append_notes(
        s,
        [
            "重量和热量的中位数及 P90 指绝对误差的第 50 和第 90 百分位，热量偏差为预测值减真值的均值。克数全对指绝对误差小于 0.000001 g。",
            "最后两列为描述误差分布所用的餐数统计，阈值用于事后检查，所有预测都保留。",
        ],
    )
    items = []
    for r in contrasts:
        items.append(
            [
                MODELS[r["model"]],
                CONTRAST[r["contrast"]],
                LABELS[r["metric"]],
                *[float(r[k]) for k in ("before", "after", "change", "lo", "hi")],
                r["lower"],
                r["tie"],
            ]
        )
    s = add(
        wb,
        "中餐配对比较",
        [
            "模型",
            "差值方向",
            "指标",
            "参照值",
            "切换后",
            "差值",
            "95% 下限",
            "95% 上限",
            "误差降低餐数",
            "持平餐数",
        ],
        [16, 36, 14, 14, 14, 14, 14, 14, 16, 14],
        items,
        "D2",
    )
    for row in list(s.rows)[1:]:
        for c in row[3:8]:
            c.number_format = "0.00000" if row[2].value == "域分" else "0.00"
        row[5].fill = rgb("DDF4EA" if row[5].value < 0 else "FCE7D8")
    append_notes(
        s,
        [
            "同一餐配对，负值表示误差降低。对 10 位中餐测试参与者成组重采样 10,000 次，保留组内所有餐，列出 95% 分位区间。区间仅针对固定权重，未校正选轮、不同种子与多重比较。"
        ],
    )
    for m in MODELS:
        head = (
            ["测试集", "餐食编号"]
            + ["真值 · " + k for k in HEAD[:5]]
            + [
                f"{NAMES[a]}→{NAMES[b]} · {t}"
                for a, b in product(FLAGS, FLAGS)
                for t in HEAD[:5]
            ]
        )
        items = []
        for r in samples:
            if r["model"] != m:
                continue
            items.append(
                [
                    SETS[r["domain"]],
                    r["dish_id"],
                    *[r[f] for f in FIELDS],
                    *[
                        r[f"{a}_{b}_{f}"]
                        for a, b in product(FLAGS, FLAGS)
                        for f in FIELDS
                    ],
                ]
            )
        s = add(
            wb, MODELS[m] + " 逐餐", head, [15, 24] + [19] * 5 + [24] * 20, items, "C2"
        )
        s.row_dimensions[1].height = 42
        append_notes(
            s,
            [
                "表头的箭头从中餐训练条件指向中餐测试条件。原图表示保留采集时的可见信息。两个食堂的图像与中餐测试条件无关。"
            ],
        )
    for s in wb.worksheets:
        s.sheet_view.zoomScale = 85
        s.page_setup.paperSize = s.PAPERSIZE_A3
    file = DEST / (FILE + ".xlsx")
    wb.save(file)
    wb = load_workbook(file, read_only=True, data_only=True)
    assert len(wb.worksheets) == 6 and wb.worksheets[-1].max_row == 1357
    for row, ref in zip(list(wb.worksheets[0].values)[1:9], grid, strict=True):
        assert (
            list(row[:4]) == ref[:4]
            and max(abs(a - b) for a, b in zip(row[4:], ref[4:], strict=True)) < 1e-10
        )
    wb.close()
    print(file, file.stat().st_size)


def pdf_source(tables, diags, contrasts, samples):
    fonts = DATA / "NutriScan_showcase/work/fonts"
    css = CSS.replace("FONTSDM", (fonts / "dm.ttf").as_uri()).replace(
        "FONTSZH", (fonts / "sans.ttf").as_uri()
    )
    css += """
    h2{margin:15px 0 8px}
    .summary th,.summary td {font-size:12.2px;padding:4.6px 4px}
    .summary th{font-size:11.6px}
    .summary tr:nth-child(3) td,.summary tr:nth-child(7) td{background:#daf2ea;color:#095b50;font-weight:700}
    tbody tr:nth-child(even) td{background:#f3f7f6}
    .wide td,.wide th{padding:4.6px 6px}
    h1{font-size:28px}
    .case td,.case th{padding:5px}
    """

    def section(n, tag, content):
        return f"<section><header>NUTRISCAN　 /　电子秤读数对照实验<span>{tag}</span></header><main>{content}</main><footer><span>Nutrition5k × DFood-TJ　·　单图 RGB　·　固定各训练条件下的权重</span><b>0{n}　/　02</b></footer></section>"

    def tail(vals):
        return [f"{v:.2f}" if j < 5 else f"{v:.5f}" for j, v in enumerate(vals)]

    grid = [[str(p) for p in r[:4]] + tail(r[4:]) for r in main_grid(tables)]
    table = fmt_grid(
        ["模型", "训练", "测试", "轮次", *HEAD[:5], "中餐分", "三域分"], grid, "summary"
    )
    shifts = []
    for m in MODELS:
        r0 = tables[m, HID, HID, "dfood"]
        r1 = tables[m, HID, VIS, "dfood"]
        shifts.append(
            [MODELS[m]]
            + [
                f"{r1[k] - r0[k]:+.{5 if k == 'score' else 2}f}".replace("-", "−")
                for k in KEYS
            ]
        )
    delta = fmt_grid(["遮挡训练", *HEAD[:5], "中餐分"], shifts, "wide")
    q = next(
        r for r in samples if r["model"] == "qwen" and r["dish_id"] == "dfood_003163"
    )
    cases = [
        [t] + [f"{q[p + k]:.2f}" for k in FIELDS]
        for t, p in [
            ("真实标签", ""),
            ("遮挡训练 → 遮挡测试", "masked_masked_"),
            ("遮挡训练 → 原图测试", "masked_visible_"),
        ]
    ]
    example = fmt_grid(["DFood-TJ · 003163", *HEAD[:5]], cases, "case")
    first = section(
        1,
        "训练 × 测试　 /　四种组合",
        f"""
    <h1>恢复秤屏后，Qwen D 估重更准，热量误差更大</h1>
    <p class="lead">固定遮挡训练的第 11 轮权重，恢复中餐原图后，重量 MAE 从 14.08 降至 11.62 g，热量 MAE 从 46.80 升至 68.75 kcal。ResNet-50 在同一切换下的五项误差都略有上升。</p>
    <h2>DFood-TJ 的五项 MAE 与三域综合分　<small>477 餐，越低越好</small></h2>
    {table}
    <p class="note">绿色行标出遮挡训练后用原图测试的结果。前五项仅统计中餐。中餐分为五项 MAE 除以各自训练集标准差后的平均值，三域分为三个测试集标准化分数的等权平均。</p>
    <h2>遮挡训练后，从遮挡测试切换到原图测试</h2>
    {delta}
    <p class="note">差值为原图测试减遮挡测试，负值表示误差下降。数值由未舍入的逐餐结果计算。</p>
    <h2>同一餐的两次预测</h2>
    {example}
    <div class="box">这餐的实际重量为 236 g。测试时露出秤屏，Qwen D 预测的重量和碳水都为 235 g。477 餐中有 11 餐的预测碳水达到预测总重量的 90% 或以上，另外三种 Qwen 条件下均为 0 餐。此项为事后检查，所有餐都保留在主表中。</div>
    <div class="box caveat">{SELECTION}</div>""",
    )
    cafes = []
    for d in ("cafe1", "cafe2"):
        for m, tr in product(MODELS, FLAGS):
            r = tables[m, tr, VIS, d]
            cafes.append(
                [
                    SETS[d],
                    MODELS[m],
                    NAMES[tr],
                    str(r["epoch"]),
                    *tail([r[k] for k in KEYS]),
                ]
            )
    cafe_table = fmt_grid(["食堂", "模型", "训练", "轮次", *HEAD], cafes, "wide")
    statrows = [
        [
            MODELS[r["model"]],
            NAMES[r["train"]],
            NAMES[r["test"]],
            str(r["exact_g"]),
            f"{r['median_g']:.2f}",
            f"{r['p90_g']:.2f}",
            f"{r['median_kcal']:.2f}",
            f"{r['p90_kcal']:.2f}",
            str(r["large_kcal"]),
        ]
        for r in diags
    ]
    diagnostics = fmt_grid(
        [
            "模型",
            "训练",
            "测试",
            "克数全对",
            "重量中位",
            "重量 P90",
            "热量中位",
            "热量 P90",
            ">300 kcal",
        ],
        statrows,
        "summary",
    )
    second = section(
        2,
        "食堂结果　 /　中餐误差分布",
        f"""
    <h1>两个食堂的结果与中餐误差分布</h1>
    <p class="lead">{MASK_NOTE}下表按训练条件各列一次。Café 1 共 649 餐，Café 2 共 228 餐。</p>
    <h2>Nutrition5k　<small>五项 MAE 与标准化分数</small></h2>
    {cafe_table}
    <h2>DFood-TJ　<small>同一批 477 餐</small></h2>
    {diagnostics}
    <p class="note">克数全对表示重量绝对误差小于 0.000001 g 的餐数。中位与 P90 是绝对误差的第 50 和第 90 百分位，重量用 g，热量用 kcal。最后一列统计热量绝对误差大于 300 kcal 的餐数。</p>
    <div class="box">恢复原图后，遮挡训练的 Qwen D 重量完全正确的餐数从 39 增至 94，热量绝对误差超过 300 kcal 的餐数也从 16 增至 33。估重改善没有带来同样的热量改善。</div>
    <h2>测试口径与限制</h2>
    <p class="note">{NOTES[0]}Qwen D 使用 Qwen3.5-9B，训练全部 27 层视觉编码器、连接层和语言 LoRA。原验证集已并入各测试集，训练集和测试集不重叠。</p>
    <p class="note">{PROTOCOL}中餐测试仅含 10 位参与者，灰块也会改变局部外观。该结果不能直接外推到没有电子秤的拍摄环境。</p>""",
    )
    (OUT / "four.html").write_text(
        f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>NutriScan 训练与测试秤屏四种组合</title><style>{css}</style><body>{first}{second}</body></html>',
        encoding="utf8",
    )


if __name__ == "__main__":
    results = summarize()
    pdf_source(*results)
    write_book(*results)
