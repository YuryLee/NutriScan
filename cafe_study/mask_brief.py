"""Generate the brief from the validated analysis tables, with one source of numeric results."""

from html import escape
from mask_tables import (
    Study,
    HEAD,
    FIELD,
    SETS,
    MODELS,
    NOTES,
    NAMES,
    DEST,
    ROOT,
    TITLE,
    DATA,
    N,
    values,
)


def num(value, digits=2, delta=False):
    if delta:
        return f"{value:+.{digits}f}".replace("-", "−")
    return f"{value:.{digits}f}"


def sequence(xs, diff=False):
    return [num(x, 5 if i == 5 else 2, diff) for i, x in enumerate(xs)]


def rows_and_changes(st, d):
    for model, tag in MODELS.items():
        for c, label in NAMES.items():
            row = st.vals[model, d, c]
            yield [tag, label, str(row["epoch"]), *sequence(values(row))]
        yield [tag, "差值", "—", *sequence(st.changes(model, d), True)]


def control_table(st):
    return [
        [
            MODELS[r["model"]],
            NAMES[r["train"]],
            NAMES[r["test"]],
            str(r["epoch"]),
            *sequence(values(r)),
            str(r["exact"]),
        ]
        for r in st.control_rows()
    ]


def comparison(st):
    return [
        [
            name,
            *[
                f"{st.best[m, c]['epoch']} / {st.best[m, c]['score']:.5f}"
                for c in NAMES
            ],
            num(
                st.best[m, "masked"]["score"] - st.best[m, "visible"]["score"], 5, True
            ),
        ]
        for m, name in MODELS.items()
    ]


def intervals(st):
    rows = []
    for m, tag in MODELS.items():
        for k in ("calories", "mass"):
            a = st.pairs["retrain", m, "dfood", k]
            rows.append(
                [
                    tag,
                    FIELD[k],
                    num(a["change"], 2, True),
                    f"{num(a['lo'], 2, True)} 至 {num(a['hi'], 2, True)}",
                    str(a["wins"]) + "/" + str(a["paired"]),
                    str(st.match(m, k)) + "/15",
                ]
            )
    return rows


def fmt_md(head, items):
    return "\n".join(
        "| " + " | ".join(cells) + " |"
        for cells in (head, ["---"] + ["---:"] * (len(head) - 1), *items)
    )


def fmt_grid(head, items, cls=""):
    def cell(v, header=False):
        tag = "th" if header else "td"
        col = "lower" if v.startswith("−") else "higher" if v.startswith("+") else ""
        return f'<{tag} class="{col}">{escape(v)}</{tag}>'

    body = []
    for r in items:
        kind = (
            "diff"
            if "差值" in r
            else "focus"
            if cls == "ctrl" and r[1:3] == ["遮挡", "遮挡"]
            else ""
        )
        body.append(f'<tr class="{kind}">' + "".join(cell(x) for x in r) + "</tr>")
    return (
        '<table class="'
        + cls
        + '"><thead><tr>'
        + "".join(cell(x, True) for x in head)
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table>"
    )


def context(st):
    exact = st.controls["qwen", "visible", "visible"]["exact"]
    hide = st.controls["qwen", "visible", "masked"]["exact"]
    redo = st.controls["qwen", "masked", "masked"]["exact"]
    a, b = st.coverage()
    count = f"四组入选模型的有效输出共 {a:,} / {b:,} 条。"
    text = f"原 Qwen D 在 477 餐中有 {exact} 餐的预测重量与标签完全相同。只遮挡测试图后降至 {hide} 餐，遮挡重训后为 {redo} 餐。"
    return count, text


H = ["模型", "条件", "轮次", *HEAD]
HC = ["模型", "训练图", "测试图", "轮次", *HEAD, "克数全对"]
HS = ["模型", "原图 · 轮次 / 分数", "遮挡 · 轮次 / 分数", "综合分差值"]
HI = ["模型", "指标", "差值", "配对 95% 区间", "误差降低的餐数", "同轮改善次数"]


def md(st, lead, change_text, control_text):
    count, exact = context(st)
    body = [
        "# NutriScan｜遮挡电子秤读数后，餐食估算有哪些变化？",
        lead,
        change_text,
        "**评测限制**　" + NOTES[3],
        "## 三域综合分",
        fmt_md(HS, comparison(st)),
        NOTES[2],
        count
        + "下列各表均为 MAE 和标准化域分。差值按遮挡重训减去原图训练计算，负值表示误差下降。",
    ]
    for d, n in N.items():
        body.extend([f"## {SETS[d]} · {n} 餐", fmt_md(H, rows_and_changes(st, d))])
    body.extend(
        [
            "## 在 477 餐中切换测试图",
            control_text,
            fmt_md(HC, control_table(st)),
            exact + "克数全对的判据为绝对误差小于 0.000001 g。",
            "## 中餐配对与同轮对照",
            fmt_md(HI, intervals(st)),
            NOTES[5],
            "同轮改善次数统计 15 对相同轮次中，遮挡组 MAE 更低的次数。各训练轮之间相关。",
            "## 数据与训练",
            "\n".join("- " + NOTES[i] for i in (0, 1, 4)),
            "中餐训练 1,141 / 1,663 张、原验证 238 / 238 张、原测试 238 / 239 张覆盖秤屏。其余 523 张未见读数，保留原图。遮挡区域的中位面积约为图片的 5.43%。灰块会同时影响局部外观，也保留了秤体和餐具等参照。",
            "ResNet-50 从 ImageNet-1K V2 初始化，随机初始化五维回归头。Qwen D 从 Qwen3.5-9B 基座开始，训练完整 27 层视觉编码器、连接层和语言 LoRA。两组均为 15 轮，批量 32，随机种子 42。",
            "逐餐数据、各轮有效数、完整区间和同轮差值见 [Excel 工作簿]("
            + TITLE
            + ".xlsx)。",
        ]
    )
    (DEST / (TITLE + ".md")).write_text("\n\n".join(body) + "\n", encoding="utf8")


def chart(st):
    # Show a common vertical scale for the four runs.
    lo, hi = 0.18, 0.38
    all_scores = [r["score"] for r in st.curves.values()]
    lo = min(lo, min(all_scores) - 0.01)
    hi = max(hi, max(all_scores) + 0.01)

    def x(ep):
        return 55 + (ep - 1) * 43

    def y(v):
        return 12 + 157 * (hi - v) / (hi - lo)

    svg = [
        '<svg viewBox="0 0 680 200" width="100%" role="img" aria-label="三域综合分随轮次变化">'
    ]
    for k in [i / 100 for i in range(20, 41, 4) if lo <= i / 100 <= hi]:
        svg.append(
            f'<path d="M50 {y(k)} H662" stroke="#dae4e2"/><text x="7" y="{y(k) + 4}">{k:.2f}</text>'
        )
    for ep in range(1, 16):
        svg.append(f'<text text-anchor="middle" x="{x(ep)}" y="192">{ep}</text>')
    for m, col in [("qwen", "#007967"), ("resnet", "#b95925")]:
        for c in NAMES:
            dash = 'stroke-dasharray="6,4"' if c == "visible" else ""
            pts = " ".join(
                f"{x(e)},{y(st.curves[m, c, e]['score'])}" for e in range(1, 16)
            )
            svg.append(
                f'<polyline points="{pts}" stroke="{col}" {dash} stroke-width="2.4" stroke-linejoin="round" fill="none"/>'
            )
            best = st.best[m, c]
            svg.append(
                f'<circle cx="{x(best["epoch"])}" cy="{y(best["score"])}" r="4.8" stroke="white" stroke-width="1.3" fill="{col}"/>'
            )
    return "".join(svg) + "</svg>"


CSS = """
@page{size:A4;margin:0}
@font-face{font-family:dm;src:url(FONTSDM)}
@font-face{font-family:zh;src:url(FONTSZH)}
*{box-sizing:border-box}
body{margin:0;background:white;font-family:dm,zh,sans-serif;color:#152f32;font-size:14px;font-variant-numeric:tabular-nums}
section{width:210mm;height:296.8mm;position:relative;padding:12mm 13mm;break-after:page}
section:last-child{break-after:auto}
header,footer,.split{display:flex;justify-content:space-between;align-items:center}
header{border-bottom:2px solid #0b7563;padding-bottom:10px;color:#096351;font-size:13px;font-weight:700;letter-spacing:.6px}
header span{color:#516b6d;font-weight:500}
footer{position:absolute;bottom:9.5mm;left:13mm;right:13mm;border-top:1px solid #bdd4d0;padding-top:9px;font-size:11.5px;color:#516366}
h1,h2,p{margin:0}
h1{font-size:29px;line-height:1.33;margin:22px 0 10px;letter-spacing:-.3px}
h2{font-size:17px;line-height:1.35;margin:19px 0 8px}
p{line-height:1.72;margin:7px 0}
small,.note{font-size:12.2px;color:#51696a;line-height:1.7}
.note{margin:8px 0}
.lead{font-size:15px;line-height:1.66}
.box{padding:10px 13px;background:#eff7f4;border-left:3px solid #078772;margin-top:13px;font-size:13px;line-height:1.65}
.box.caveat{background:#fff6eb;border-left-color:#bd6026}
table{width:100%;border-collapse:collapse;font-size:13.2px;white-space:nowrap}
th,td{text-align:right;border-bottom:1px solid #d9e6e2;padding:4.5px 6px;line-height:1.29;font-weight:500}
th{font-size:12px;font-weight:640;background:#1a4545;color:#fff;padding-top:6px;padding-bottom:6px}
th:first-child,td:first-child{text-align:left}
td:first-child{font-weight:650}
.diff td{background:#f0f5f3;font-size:12.4px}
.diff td:first-child{font-weight:500;color:#536d6d}
.lower{color:#00735e;font-weight:700}
.higher{color:#b84c19;font-weight:700}
.focus td{background:#e9f6f1;font-weight:680}
.ctrl td,.ctrl th{padding:4.65px 4px;font-size:12px}
.ctrl th{font-size:11.5px}
.wide td,.wide th{padding:5.9px 7px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:10px 0}
.card{padding:8px 15px;border:1px solid #cadfd9;border-radius:8px}
.card div{color:#086d5c;font-size:23px;font-weight:700;margin-top:4px}
strong{font-weight:680}
svg text{font-family:dm;fill:#526969;font-size:12px}
.legend{display:flex;align-items:center;gap:21px;font-size:12px;margin:0 7px 9px}
.legend b{color:#007967}
.legend b:first-child{color:#b95925}
"""


def page(no, tag, body):
    return f"""<section><header>NUTRISCAN　 /　秤屏遮挡实验<span>{tag}</span></header><main>{body}</main><footer><span>Nutrition5k × DFood-TJ　·　单张 RGB　·　按合并测试集选轮</span><b>{no:02d}　/　03</b></footer></section>"""


def brief(st, lead, change_text, control_text):
    count, exact = context(st)
    fonts = DATA / "NutriScan_showcase/work/fonts"
    css = CSS.replace("FONTSDM", (fonts / "dm.ttf").as_uri()).replace(
        "FONTSZH", (fonts / "sans.ttf").as_uri()
    )
    doc = f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>NutriScan 联合训练与秤屏遮挡</title><style>{css}</style><body>'
    sections = "".join(
        f"<h2>{SETS[d]}　<small>{N[d]} 餐</small></h2>"
        + fmt_grid(H, rows_and_changes(st, d))
        for d in ("dfood", "cafe1", "cafe2")
    )
    doc += page(
        1,
        "三个测试集 · 五项 MAE",
        f"""
    <h1>遮住电子秤读数后，估算误差怎么变？</h1>
    <p class="lead">{lead}</p>
    <p class="note">只改变中餐图片。差值为遮挡重训减原图组，<b class="lower">负值表示改善</b>，<b class="higher">正值表示退步</b>。各组使用各自选中的轮次。</p>
    {sections}
    <p class="note">{count}域分为五项 MAE 各除以训练集对应标准差后取平均。差值由未舍入数据计算。</p>
    <div class="box caveat">原验证集已并入测试集。三个测试域共同参与选轮，结果可能偏乐观，适合作为探索性对照。</div>""",
    )
    cards = ""
    for model in ("resnet", "qwen"):
        a, b, c = [
            st.controls[model, u, v]["mass"]
            for u, v in [
                ("visible", "visible"),
                ("visible", "masked"),
                ("masked", "masked"),
            ]
        ]
        cards += f'<div class="card"><strong>{MODELS[model]}　重量 MAE · g</strong><div>{a:.2f} → {b:.2f} → {c:.2f}</div><small>原图　→　仅测试遮挡　→　遮挡重训</small></div>'
    doc += page(
        2,
        "DFood-TJ · 同餐配对",
        f"""
    <h1>原模型有多依赖秤屏？</h1><p class="lead">{control_text}</p>
    <div class="grid">{cards}</div>
    <h2>固定每份权重，在同一批 477 餐上切换测试图</h2>
    {fmt_grid(HC, control_table(st), "ctrl")}
    <p class="note">每个模型前两行固定原图组权重，后两行固定遮挡重训权重。浅绿色行对应遮挡重训主结果。克数全对指重量绝对误差小于 0.000001 g。</p>
    <div class="box">{exact}</div>
    <h2>遮挡重训相对原图组的变化</h2>
    {fmt_grid(HI, intervals(st), "wide")}
    <p class="note">以 10 位中餐测试参与者为单位，有放回重采样 10,000 次，保留组内全部餐，取配对误差差值的 95% 分位区间。区间未考虑选轮、不同训练种子及多重比较。</p>
    <p class="note">同轮改善次数统计 15 对相同轮次中遮挡组误差更低的次数。各轮来自同一次训练，不能作为 15 次独立实验。</p>
    <div class="box caveat">灰块会同时遮住局部边框或盘缘，秤体与餐具等线索仍在。这个实验衡量模型在该数据集上对显示区的依赖，不能直接估计自然无秤场景的表现。</div>""",
    )
    std = "、".join(
        f"{label.split()[0]} {st.selection['sd'][k]:.3f}"
        for k, label in list(FIELD.items())[:5]
    )
    doc += page(
        3,
        "选轮与复核 · 训练集标准化",
        f"""
    <h1>按三个域的综合分分别选轮</h1>
    <p class="lead">{change_text}</p>
    {fmt_grid(HS, comparison(st), "wide")}
    <h2>15 轮的三域综合分　<small>越低越好</small></h2>
    <div class="legend"><b>●　ResNet-50</b><b>●　Qwen D</b><span>虚线为原图，实线为遮挡，圆点标出所选轮次</span></div>
    {chart(st)}
    <p class="note">横轴为轮次。每个测试域先合并两部分的逐餐结果，再算五项 MAE。五项等权，三域等权。训练集总体标准差依次为{std}。解析失败剔除并另计。</p>
    <h2>哪些图片做了遮挡</h2>
    {fmt_grid(["数据来源", "训练餐数", "合并测试餐数", "训练图遮挡数", "测试图遮挡数"], [["Café 1", "2,595", "324 + 325 = 649", "0", "0"], ["Café 2", "0", "114 + 114 = 228", "0", "0"], ["DFood-TJ", "1,663", "238 + 239 = 477", "1,141", "238 + 238 = 476"]], "wide")}
    <p class="note">中餐 2,140 张逐图标记，1,617 张在原始分辨率下以中灰色覆盖可见或部分露出的显示区，523 张未见读数，保留原图。遮挡面积中位数为图片的 5.43%。原图哈希、框外像素和 Qwen 中餐训练缓存均已核对。</p>
    <h2>保持一致的训练条件</h2>
    <p>两组均用 4,258 餐联合训练，批量 32，随机种子 42。ResNet-50 从 ImageNet-1K V2 初始化，使用随机五维回归头。Qwen D 从 Qwen3.5-9B 基座训练完整 27 层视觉编码器、连接层和语言 LoRA。两组都直接预测整餐五项数值。</p>
    <p class="note">原图组沿用逐轮预测并重新选轮，遮挡组从各自的初始模型重新训练。工作簿提供逐轮数值、配对区间、有效餐数及逐餐预测。</p>""",
    )
    (ROOT / "brief.html").write_text(doc + "</body></html>", encoding="utf8")


if __name__ == "__main__":
    st = Study()
    from criteria import read_json

    copy = read_json(ROOT / "report_text.json")
    DEST.mkdir(parents=True, exist_ok=True)
    md(st, **copy)
    brief(st, **copy)
