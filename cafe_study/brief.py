"""Create a printable, local comparison sheet from verified metrics. No online dependencies."""

import argparse
import json
import math
from pathlib import Path

from cohort import read, FIELDS
from summarize import OUT, AREAS, SINGLE, DOMAINS
from extensions import EXT

CSS = """
@page { size: 210mm 297mm; margin:0 }
* { box-sizing:border-box }
html,body { margin:0; padding:0; background:#edf2f1; color:#183532 }
body { font-family:'DM','SC','Droid Sans Fallback',sans-serif; font-variant-numeric:tabular-nums; }
section { margin:0 auto 20px; width:210mm;height:297mm;background:white;position:relative;padding:44px 49px 50px; }
@media print {
  html,body { background:white;print-color-adjust:exact;-webkit-print-color-adjust:exact }
  section { margin:0; break-after:page; }
  section:last-child{break-after:auto}
}
header,footer {display:flex;justify-content:space-between;align-items:center}
header {color:#246c5b;border-bottom:1px solid #abc9c1;padding-bottom:13px}
header strong {font-size:21px;letter-spacing:-.4px}
header span,footer {font-size:12px;letter-spacing:.3px}
footer {border-top:1px solid #dce8e5;padding-top:14px;color:#607c77;position:absolute;bottom:30px;left:49px;right:49px}
h1 {font-size:30px;letter-spacing:-1px;margin:28px 0 9px;line-height:1.36;font-weight:760}
h2 {font-size:17px;line-height:1.35;margin:24px 0 10px;font-weight:750}
p {font-size:13px;line-height:1.7;margin:5px 0 8px;color:#385651}
b {color:#113e37;font-weight:710}
p.lead {font-size:14.2px;line-height:1.72;margin-bottom:12px}
p.tiny {font-size:11.8px;line-height:1.65;color:#58716e}
table {border-collapse:collapse;width:100%;font-size:13px}
th,td {padding:7px 10px;text-align:right;border-bottom:1px solid #e3ece9;line-height:1.45}
th:first-child,td:first-child{text-align:left}
thead th {background:#183f39;color:white;font-size:12px;font-weight:600}
tr.em td {background:#e2f4ee;font-weight:700;color:#0f5e4f}
tr.dim td {background:#f2f6f6}
table.compact th,table.compact td {padding:4px 9px}
table.compact {font-size:12.5px}
section:nth-of-type(n+2) h2 {margin:18px 0 8px}
section:nth-of-type(n+2) h1 {margin-top:22px}
section:nth-of-type(2) h2 {margin:14px 0 6px}
section:nth-of-type(2) table.compact :is(th,td) {padding:2px 5px;font-size:12px}
section:nth-of-type(2) p.tiny {margin:6px 0;line-height:1.55}
section:nth-of-type(n+4) h2 {margin:13px 0 7px}
section:nth-of-type(n+4) table.compact :is(th,td) {padding:3px 9px}
section:nth-of-type(3) .group {margin-top:9px;padding-top:4px}
section:nth-of-type(n+5) table.compact :is(th,td) {padding:3px 6px}
section:nth-of-type(n+5) table.compact {font-size:12px}
section:nth-of-type(2) svg {height:155px}
section:nth-of-type(6) table.compact :is(th,td) {padding:2.4px 5px}
section:nth-of-type(5) table.compact :is(th,td) {padding:4px 6px}
div.figure {padding:9px 11px 4px;border:1px solid #cfe2db;background:#fcfefd;margin:9px 0 8px}
svg {display:block;width:100%;height:auto}
div.legend {display:flex;gap:22px;margin:0 0 2px 25px;font-size:12px}
div.legend span {display:flex;align-items:center;gap:6px}
div.legend i {height:8px;width:12px;display:inline-block}
aside {border-left:4px solid #167a62;background:#eaf7f1;padding:10px 14px;margin:16px 0 0;}
aside p {font-size:13px;margin:0}
div.group {border-top:1px solid #dce8e5;margin-top:15px;padding-top:10px}
small{font-size:11px;color:#647d77}
"""
KEYS = ("language", "merger", "top4", "full")
TITLES = ("A · 仅语言", "B · 加连接层", "C · 加视觉末四层", "D · 全视觉编码器")
COLORS = ("#2364a6", "#be6625", "#9256a5", "#078364", "#677b78")
LABELS = ("ResNet-50",) + TITLES


def table(headers, rows, em=(), compact=False, dim=()):
    th = "".join(f"<th>{t}</th>" for t in headers)

    def row(i, cols):
        tone = "em" if i in em else "dim" if i in dim else ""
        return f'<tr class="{tone}">' + "".join(f"<td>{t}</td>" for t in cols) + "</tr>"

    body = "".join(row(i, cells) for i, cells in enumerate(rows))
    return f'<table class="{"compact" if compact else ""}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def page(i, heading, content):
    return f"""<section><header><strong>NutriScan</strong><span>Nutrition5k　 /　{heading}</span></header>
    <main>{content}</main><footer><span>餐食营养估算　·　视觉消融　/　RGB-D　/　联合训练</span><b>{i:02d}　/　07</b></footer></section>"""


def curve(rows, epochs):
    series = []
    for label, key, color in zip(
        TITLES + ("ResNet-50",), KEYS + ("train_only",), COLORS
    ):
        vals = [float(t["score"]) for t in rows if t["model"] == key]
        if vals:
            assert len(vals) == 15
            series.append((label, vals, color, epochs[key]))
    total = [v for _, vs, _, _ in series for v in vs]
    lo = math.floor((min(total) - 0.005) * 20)
    hi = math.ceil((max(total) + 0.005) * 20)
    gap = max(1, math.ceil((hi - lo) / 6))

    def x(i):
        return 45 + (i - 1) * 43.5

    def y(v):
        return 12 + (hi - v * 20) / (hi - lo) * 163

    legend = (
        '<div class="legend">'
        + "".join(
            f'<span><i style="background:{c}"></i>{h}</span>' for h, vs, c, _ in series
        )
        + "</div>"
    )
    body = ""
    for z in range(lo, hi + 1, gap):
        body += f'<path d="M40 {y(z / 20)}h620" stroke="#dde6e5"/><text x="30" y="{y(z / 20) + 4}" text-anchor="end">{z / 20:.2f}</text>'
    for i in range(1, 16):
        body += f'<text x="{x(i)}" y="196" text-anchor="middle">{i}</text>'
    for label, vals, c, e in reversed(series):
        line = " ".join(f"{x(i)},{y(v):.2f}" for i, v in enumerate(vals, 1))
        style = 'stroke-dasharray="4,4"' if c == COLORS[-1] else ""
        body += f'<polyline fill="none" points="{line}" stroke="{c}" {style} stroke-width="2.4" stroke-linejoin="round"/>'
        body += f'<circle cx="{x(e)}" cy="{y(vals[e - 1])}" r="4.1" fill="white" stroke="{c}" stroke-width="2.3"/>'
    return f'<div class="figure">{legend}<svg viewBox="0 0 670 205" style="font-size:12px;fill:#466360">{body}</svg></div>'


def document(folder, fonts=None):
    css = CSS
    if fonts:
        for family, name in [("DM", "dm"), ("SC", "sans")]:
            path = (fonts / f"{name}.ttf").resolve().as_uri()
            css += f"""@font-face{{font-family:{family};src:url('{path}');font-weight:100 900}}"""
    alt = folder.with_name(folder.name + "_validation")
    by = [json.loads((a / "selection.json").read_text()) for a in (folder, alt)]
    assert [p["criterion"] for p in by] == ["test", "validation"]
    tabs = [
        {(r["model"], r["split"]): r for r in read(a / "metrics.csv")}
        for a in (folder, alt)
    ]
    diffs = {
        (r["model"], r["reference"], r["split"], r["metric"]): r
        for r in read(folder / "paired.csv")
    }
    winner, other = [p["strategy"] for p in by]
    methods, ref = [p["models"] for p in by]
    epochs = {m: r["epoch"] for m, r in methods.items()}
    letter = "ABCD"[KEYS.index(winner)]
    labels = dict(zip(SINGLE, LABELS))
    labels.update(
        paired_rgb=f"{letter} · 配对 RGB",
        sensor=f"{letter} · RGB-D",
        blank="RGB-D · 遮深度",
        joint_resnet="ResNet · 联合",
        joint=f"{letter} · 两库联合",
    )
    rows = list(SINGLE) + ["sensor", "joint_resnet", "joint"]
    titles = ["热量", "重量", "蛋白质", "碳水", "脂肪"]
    c1, c2, df = DOMAINS

    def delta(a, b, s, k, ci=False):
        d = diffs[a, b, s, k]
        result = f"{float(d['difference']):+.2f}"
        if ci:
            result += f"　[{float(d['low']):+.2f}, {float(d['high']):+.2f}]"
        return result

    def five(s, items, em=(), which=0):
        def entry(m):
            split = "paired_val" if s == "val" and m in ("sensor", "paired_rgb") else s
            v = tabs[which][m, split]
            count = int(v["n"]) - int(v["invalid"])
            return [
                labels[m],
                int(v["epoch"]),
                count,
                *[f"{float(v[f]):.2f}" for f in FIELDS],
                f"{float(v['score']):.4f}",
            ]

        return table(
            ["方法", "轮次", "有效", *titles, "分域分"],
            [entry(m) for m in items],
            compact=True,
            em=[i for i, k in enumerate(items) if k in em],
        )

    def intervals(a, b):
        return table(
            ["指标", "Café 1", "Café 2"],
            [
                [label, *[delta(a, b, s, f, True) for s in (c1, c2)]]
                for label, f in zip(titles, FIELDS)
            ],
            compact=True,
            em=[0, 1],
        )

    sample = table(
        ["数据来源", "训练", "验证", "测试", "分组方式"],
        [
            ["Nutrition5k　Café 1", "2,595", 324, 325, "验证与测试各 40 个采集日"],
            ["Nutrition5k　Café 2", 0, 114, 114, "验证与测试各 16 个采集日"],
            ["DFood-TJ", "1,663", 238, 239, "参与者分为 81 / 5 / 5 人"],
        ],
        compact=True,
    )

    def same_scope(m, source):
        return sum(
            float(tabs[source][m, s]["score"]) for s in methods[m]["splits"]
        ) / len(methods[m]["splits"])

    choices = table(
        ["训练配置", "测试选轮", "测试分", "验证选轮", "验证分", "验证所选轮的测试分"],
        [
            [
                labels[m],
                epochs[m],
                f"{methods[m]['score']:.5f}",
                ref[m]["epoch"],
                f"{ref[m]['score']:.5f}",
                f"{same_scope(m, 1):.5f}",
            ]
            for m in rows
        ],
        compact=True,
        em=[rows.index(winner)],
        dim=[5, 6, 7],
    )
    body = f"""<h1>餐食估算的视觉微调、深度与联合训练</h1>
    <p class="lead">固定同一批餐图，比较 ResNet-50 和 Qwen3.5-9B。主表按测试集五项标准化 MAE 的平均值最低选轮和策略。各组另用验证集独立选轮，检验选择规则对结果的影响。</p>
    <aside><p><b>探索性结果</b>　测试集参与选轮与策略比较，主表误差可能偏乐观。下表最后一列用验证集所选轮次重新计算测试综合分，可与第三列直接对照。</p></aside>
    <h2>训练集保持不变，留出部分按 1∶1 划分</h2>{sample}
    <p class="tiny">共核对 5,612 张图，餐号与解码后 RGB 像素无重复。单库只用 Café 1 训练，联合训练加入中餐后共 4,258 张。Café 2 没有训练样本。两组联合模型分别从通用预训练权重独立初始化。</p>
    <h2>两种选轮规则　<small>各组训练 15 轮，绿色标记主实验选中的 Qwen 方案</small></h2>{choices}
    <p class="tiny">单库和深度实验只看两个食堂，各占 50%。联合实验才纳入 DFood-TJ，三组各占 1/3。单库模型也测试中餐，结果只作迁移对照。按验证集择优时，单库 Qwen 选中 {labels[other]}。</p>
    <h2>五项指标如何合成一个分数</h2>
    <p>每一项 MAE 除以对应训练标签的总体标准差，五项等权平均得到分域分，再对指定数据集等权平均。选综合分最低的轮次，同分取更早者。单库与联合的分母和参与评分的数据集不同，跨配置请对照原单位误差。</p>
    <p class="tiny">各页表格的热量单位为 kcal，重量、蛋白质、碳水、脂肪为 g。五项均为 MAE，越低越好。有效数要求五项均可解析。第 2–4 页为测试结果，第 5 页核对同轮验证表现，第 6 页为验证选轮的对照，第 7 页检查模型是否利用了电子秤读数。</p>"""
    pages = [page(1, "实验设计与两套选轮结果", body)]
    body = f"""<h1>解冻整个视觉编码器的效果</h1>
    <p class="lead">仅用 Café 1 训练。实线为四种 Qwen 方案，虚线为 ResNet-50。横轴表示轮次，纵轴为两个食堂等权的测试综合分。空心圆标出每组最低点。</p>
    {curve(read(folder / "curves.csv"), epochs)}
    <p class="tiny">A 仅训练语言 LoRA。B 加入视觉连接层。C 在 B 的基础上开放末四块。D 开放包含全部 27 个块、分块和位置嵌入的视觉编码器。四组可训练参数依次为 43.28、83.40、144.36、499.29 百万。</p>
    <h2>Café 1　<small>325 张测试图，浅绿色表示测试综合分最低的 Qwen 策略</small></h2>
    {five(c1, SINGLE, [winner])}
    <h2>Café 2　<small>114 张测试图，参与选轮，未参与梯度更新</small></h2>
    {five(c2, SINGLE, [winner])}
    <h2>D 减 C 的配对 MAE 差　<small>MAE 差及 95% 区间</small></h2>{intervals("full", "top4")}
    <p class="tiny">差值为两组在共同有效图片上的 MAE 之差，负值表示 D 更低。按采集日成组重采样 10,000 次。区间以所选轮次为条件，未校正测试集择优偏差、训练随机性和多重比较。</p>"""
    pages.append(page(2, "单库 RGB　/　测试集择优", body))
    sensor = ["paired_rgb", "sensor"] + (["blank"] if "blank" in methods else [])

    def change(k):
        return " / ".join(delta("sensor", "paired_rgb", s, k) for s in (c1, c2))

    sensitivity = [
        r
        for r in read(alt / "paired.csv")
        if r["model"] == "sensor"
        and r["reference"] == "paired_rgb"
        and r["metric"] == "mass"
    ]
    alternate_mass = " / ".join(f"{float(t['difference']):+.2f}" for t in sensitivity)
    occlusion = " / ".join(
        f"{-float(diffs['sensor', 'blank', s, 'mass']['difference']):+.2f}"
        for s in (c1, c2)
    )
    body = f"""<h1>加入实测深度后，重量与热量误差如何变化？</h1>
    <p class="lead">沿用测试综合分最低的 {letter} 组可训练范围，从 Qwen3.5-9B 基座重新训练。每餐按顺序输入彩色图和同餐的传感器深度灰度图，共 200 个视觉词元，直接生成五项营养数值。</p>
    <aside><p><b>RGB-D 减 RGB</b>　按 Café 1 / Café 2 的顺序，热量 MAE 变化 {change("calories")} kcal，重量 MAE 变化 {change("mass")} g。负值表示误差下降。</p></aside>
    <h2>Café 1　<small>325 张测试图，热量为 kcal，其余为 g</small></h2>{five(c1, sensor, ["sensor"])}
    <h2>Café 2　<small>114 张测试图</small></h2>{five(c2, sensor, ["sensor"])}
    <h2>加入深度后的同图 MAE 变化　<small>RGB-D 减配对 RGB，差值及 95% 区间</small></h2>
    {intervals("sensor", "paired_rgb")}
    <h2>结果对选轮规则敏感</h2>
    <p>若按验证集选轮，加入深度后两地的重量 MAE 变化为 {alternate_mass} g。固定主表 RGB-D 权重，仅把测距图换成黑图，重量 MAE 则变化 {occlusion} g。现有结果不足以说明实测深度带来稳定改善。</p>
    <p class="tiny">将 16 位原始测距的 20–50 cm 区间映射为灰度，近处亮、远处暗，黑色表示无回波。两张图均补边后输入模型，各占 100 个视觉词元。遮挡时保留原指令和图像数量。</p>
    <p class="tiny">两种输入使用相同的 325 + 114 张测试图选轮。Café 1 验证集有一张深度文件为空，配对验证均使用余下 323 张。RGB-D 同时改变了指令和视觉词元数量，主对照反映整套输入方式的变化。</p>"""
    pages.append(page(3, "实测深度与遮挡对照　/　测试集择优", body))
    both = ["train_only", "joint_resnet", winner, "joint"]

    def block(split, items, marks, which=0):
        n = tabs[which]["joint", split]["n"]
        return f"<h2>{AREAS[split]}　<small>{n} 张图</small></h2>" + five(
            split, items, marks, which
        )

    shift = table(
        ["联合减单库", "数据集", *titles],
        [
            [t, AREAS[s], *[delta(a, b, s, f) for f in FIELDS]]
            for a, b, t in [
                ("joint_resnet", "train_only", "ResNet-50"),
                ("joint", winner, "Qwen " + letter),
            ]
            for s in DOMAINS
        ],
        compact=True,
        em=[2, 5],
    )
    body = f"""<h1>加入中餐数据后的三组测试</h1>
    <p class="lead">两种模型均从通用预训练权重重新开始。ResNet 使用 ImageNet-1K V2 和新回归头，Qwen 使用原始基座与新 LoRA。联合训练统一输入单张 RGB，单库结果来自第 2 页所选轮次。</p>
    {"".join(block(s, both, ["joint_resnet", "joint"]) for s in DOMAINS)}
    <h2>五项误差如何变化　<small>差值按共同有效样本计算，负值表示联合后误差下降</small></h2>{shift}
    <p class="tiny">中餐测试只有 5 位参与者，且部分画面可见电子秤。Café 2 的四项整餐营养总量缺失，采用逐食材标注求和，重量保留原始整餐标注。所有配置均只训练一个种子。</p>"""
    pages.append(page(4, "联合训练　/　测试集择优", body))
    body = f"""<h1>同一轮权重在验证集上的表现</h1>
    <p class="lead">保留测试集所选轮次，改看验证集五项 MAE。下表的分域分只对应本行验证数据。浅绿色标出主实验后续使用的 Qwen 策略及两种扩展实验。</p>
    {block("val", list(SINGLE) + ["paired_rgb", "sensor", "joint_resnet", "joint"], [winner, "sensor", "joint"])}
    <p class="tiny">Café 1 的配对 RGB 与 RGB-D 各为 323 张，其余配置使用完整的 324 张验证图。</p>
    {block("cafe2_val", rows, [winner, "sensor", "joint"])}
    {block("df_val", ["joint_resnet", "joint"], ["joint"])}
    <p class="tiny">单库实验不使用 DFood-TJ 验证集。所有配置均训练 15 轮。有效批量 32，单库与联合分别更新 1,230 和 2,010 次。ResNet 仅以训练标签拟合目标标准化，Qwen 直接生成物理单位数值。</p>"""
    pages.append(page(5, "同轮验证　/　测试集择优", body))
    body = f"""<h1>若改用验证集选轮</h1>
    <p class="lead">各配置取验证集综合分最低的轮次，在对应测试集上重新读数。单库 Qwen 按验证集选中 {labels[other]}。深度和联合实验仍使用 {letter} 的训练范围，仅重新选轮。</p>
    {block(c1, list(SINGLE) + ["paired_rgb", "sensor", "joint_resnet", "joint"], [other, "sensor", "joint"], 1)}
    {block(c2, list(SINGLE) + ["paired_rgb", "sensor", "joint_resnet", "joint"], [other, "sensor", "joint"], 1)}
    {block(df, list(SINGLE) + ["joint_resnet", "joint"], [other, "joint"], 1)}
    <p class="tiny">配对 RGB 对照只在 323 + 114 张验证图上选轮。历史实验已评测过这些留出数据，训练与留出间也可能有同盘的相邻扫描。本页用于判断轮次选择的影响，无法消除既往试验和策略选择带来的偏差。</p>"""
    pages.append(page(6, "验证集择优　/　测试结果对照", body))
    names = {"original": "原图", "screen": "遮住显示区", "control": "等面积对照"}
    models = {"joint_resnet": "ResNet-50", "joint": f"Qwen {letter}"}
    probe = {k: read(folder.parent / "display" / (k + ".csv")) for k in models}

    def results(key):
        return table(
            ["输入", "有效", *titles, "重量命中"],
            [
                [
                    names[t["variant"]],
                    t["n"],
                    *[f"{float(t[k]):.2f}" for k in FIELDS],
                    t["exact_mass"],
                ]
                for t in probe[key]
            ],
            em=[1],
        )

    maximum = max(float(r["mass"]) for items in probe.values() for r in items)
    bars = ""
    for model, records in probe.items():
        for i, t in enumerate(records):
            value = float(t["mass"])
            color = ["#17755e", "#b35528", "#748c88"][i]
            bars += f'<div style="display:grid;grid-template-columns:98px 100px 1fr 57px;align-items:center;margin:7px 0 5px;font-size:12px"><b>{models[model] if not i else ""}</b><span>{names[t["variant"]]}</span><div style="height:13px;background:#e7edeb"><div style="background:{color};height:100%;width:{value / maximum * 100:.4f}%"></div></div><b style="text-align:right">{value:.2f}</b></div>'
        bars += '<div style="height:7px"></div>'
    body = f"""<h1>模型是否利用了电子秤上的读数？</h1>
    <p class="lead">DFood-TJ 的 239 张测试图里，有 199 张能明确定位电子秤显示区。固定第 4 页选中的两份联合训练权重，对比原图、遮挡显示区和等面积对照。以下结果没有参与选轮。</p>
    <h2>重量 MAE　<small>各组使用相同的横轴尺度，单位 g</small></h2><div class="figure">{bars}</div>
    <h2>ResNet-50　<small>联合训练第 {epochs["joint_resnet"]} 轮</small></h2>{results("joint_resnet")}
    <h2>Qwen3.5-9B　<small>联合训练第 {epochs["joint"]} 轮</small></h2>{results("joint")}
    <p class="tiny">每个模型在三种输入都成功输出五项的图片上统计。热量为 kcal，其余误差为 g。重量命中是预测与标签相同的张数，允许 0.000001 g 以内的浮点误差。</p>
    <h2>如何解读遮挡结果</h2>
    <p>先逐图标出显示区，再在模型输入张量中将对应矩形置为中灰。对照矩形大小一致，放在图像另一侧。原图复跑时对全部 239 张测试图逐项核对，表内仅比较能定位到显示区的子集。</p>
    <aside><p><b>解释范围</b>　遮住显示区后，Qwen 的重量命中数由 {probe["joint"][0]["exact_mass"]} 降至 {probe["joint"][1]["exact_mass"]}，等面积对照仍有 {probe["joint"][2]["exact_mass"]}。中餐重量预测高度依赖显示区。对照区域也可能盖住食物，这项事后检查无法替代真实无秤场景下的测试。</p></aside>"""
    pages.append(page(7, "中餐重量估计　/　显示区遮挡检查", body))
    return (
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>NutriScan · 餐食估算对比实验</title><style>'
        + css
        + "</style><body>"
        + "".join(pages)
        + "</body></html>"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    ap.add_argument("--out", type=Path, default=EXT / "brief.html")
    ap.add_argument("--folder", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.write_text(document(args.folder, args.fonts), encoding="utf8")
