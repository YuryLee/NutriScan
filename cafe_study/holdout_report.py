"""Typeset a results chapter from the verified workbook data. Requires python-docx."""

import argparse
import json
import os
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as CV
from docx.enum.table import WD_TABLE_ALIGNMENT as TA
from docx.enum.text import WD_ALIGN_PARAGRAPH as PA
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

ap = argparse.ArgumentParser()
ap.add_argument("--partial", action="store_true")
args = ap.parse_args()
folder = Path(os.environ["NUTRI_RUN"]) / ("interim" if args.partial else "summary")
out = Path(os.environ["NUTRI_DATA"]) / "NutriScan_deliverables"
tab = json.loads((folder / "tables.json").read_text())
doc = Document()
sec = doc.sections[0]
sec.page_height = Mm(297)
sec.page_width = Mm(210)
sec.left_margin = sec.right_margin = Mm(15)
sec.top_margin = Mm(18)
sec.bottom_margin = Mm(16)
sec.header_distance = Mm(8)
sec.footer_distance = Mm(7)
style = doc.styles["Normal"]
style.font.name = "Liberation Sans"
style.font.size = Pt(10)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
style.paragraph_format.space_after = Pt(0)
style.paragraph_format.line_spacing = 1.08
pine = "12684F"
night = "112F2B"
ink = "203D38"
muted = "526B64"
blue = "255579"
pale = "E6F3EB"
light = "F4F7F6"
orange = "9E4521"
cnn = "DFood-TJ"
c1 = "Café 1"
c2 = "Café 2"
rn = "ResNet-50 联合 · 遮挡"
q = "Qwen D 联合 · 遮挡"
z = "Qwen 9B 零样本"
rr = "ResNet-50 联合 · 原图"
qr = "Qwen D 联合 · 原图"
look = "Qwen D 查表 · 遮挡"
lookraw = "Qwen D 查表 · 原图"
a = "A 语言 LoRA"
b = "B 加连接层"
c = "C 再解冻末 4 层"
d = "D 完整视觉编码器"
r = "ResNet-50 单库"
sites = (c1, c2, cnn)
names = {
    rn: "ResNet-50",
    q: "Qwen D",
    z: "Qwen 零样本",
    rr: "ResNet-50",
    qr: "Qwen D",
    r: "ResNet-50",
    look: "逐菜查表",
    lookraw: "逐菜查表",
    a: "A 语言",
    b: "B 连接层",
    c: "C 末 4 层",
    d: "D 全视觉",
}
fields = ["calories", "mass", "protein", "carb", "fat", "score"]
labels = ["热量", "重量", "蛋白质", "碳水", "脂肪", "SD-NMAE"]


def text(p, s, size=10, bold=False, color=ink):
    v = p.add_run(str(s))
    v.font.name = "Liberation Sans"
    v._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    v.bold = bold
    v.font.size = Pt(size)
    v.font.color.rgb = RGBColor.from_string(color)
    return v


def line(s, size=10, bold=False, color=ink, above=0, below=4, spacing=1.22):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(above)
    pf.space_after = Pt(below)
    pf.line_spacing = spacing
    text(p, s, size, bold, color)
    return p


def shade(cell, bg):
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), bg)
    cell._tc.get_or_add_tcPr().append(shading)


def table(
    headers, data, widths, highlights=(), font=9.5, ht=7.4, tone=pine, align=(0,)
):
    assert len(headers) == len(widths) and all(len(r) == len(headers) for r in data)
    t = doc.add_table(rows=0, cols=len(headers))
    t.autofit = False
    t.alignment = TA.CENTER
    w = [x * 179.5 / sum(widths) for x in widths]
    for i, x in enumerate(w):
        t.columns[i].width = Mm(x)
    m = OxmlElement("w:tblCellMar")
    for side, n in [("left", 54), ("right", 54), ("top", 10), ("bottom", 10)]:
        v = OxmlElement("w:" + side)
        v.set(qn("w:w"), str(n))
        v.set(qn("w:type"), "dxa")
        m.append(v)
    t._tbl.tblPr.append(m)
    for i, values in enumerate([headers] + data):
        row = t.add_row()
        row.height = Mm(ht + 0.7 if i == 0 else ht)
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        active = i - 1 in highlights
        for j, (cell, val) in enumerate(zip(row.cells, values)):
            cell.width = Mm(w[j])
            cell.vertical_alignment = CV.CENTER
            bg = (
                tone if i == 0 else (pale if active else (light if i % 2 else "FFFFFF"))
            )
            shade(cell, bg)
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.03
            p.alignment = PA.LEFT if j in align else PA.CENTER
            text(
                p,
                val,
                font if i else min(font, 9.1),
                i == 0 or active,
                "FFFFFF" if i == 0 else (pine if active else ink),
            )
    return t


def block(title):
    line(title, 11.5, True, pine, 9, 5, 1.12)


def note(s):
    line(s, 9.3, False, muted, 5, 5, 1.23)


def page(i, title, sub):
    if i > 1:
        doc.add_page_break()
    line(f"{i:02}     /     NUTRISCAN    ·    实验结果", 9, True, pine, 0, 4, 1.1)
    line(title, 21, True, night, 0, 6, 1.12)
    line(sub, 10.6, False, ink, 0, 5, 1.24)


def find(section, **attrs):
    return next(
        row for row in tab[section] if all(row[k] == v for k, v in attrs.items())
    )


def nums(row):
    return [f"{row[k]:.4f}" if k == "score" else f"{row[k]:.2f}" for k in fields]


def std_table(
    data, high=(), first="模型", second="场景", w0=30, w1=23, ht=7.3, font=9.4
):
    table(
        [first, second, "有效"] + labels,
        data,
        [w0, w1, 12, 17, 17, 16, 15, 15, 22],
        high,
        font,
        ht,
        align=(0, 1),
    )


def contrast(model1, model2, site, metric):
    return find("paired", contrast=model1 + " − " + model2, site=site, target=metric)


def selected(model):
    return find("selection", model=model)


def main_rows(section):
    v = []
    for site in sites:
        for model in (rn, z, q):
            m = find(section, site=site, model=model)
            v.append([names[model], site, m["valid"]] + nums(m))
    return v


h = sec.header.paragraphs[0]
text(h, "NutriScan", 11, True, pine)
text(
    h,
    "      /      餐食营养估计                                         两库联合训练     ·     验证集选轮",
    9,
    False,
    muted,
)
f = sec.footer.paragraphs[0]
f.alignment = PA.RIGHT
text(
    f,
    "Nutrition5k    /    DFood-TJ        •        单张 RGB 主实验            ",
    8.5,
    False,
    muted,
)
fld = OxmlElement("w:fldSimple")
fld.set(qn("w:instr"), "PAGE")
f._p.append(fld)
m = {k: find("fair_macro", model=k) for k in (rn, z, q)}
improve = (1 - m[q]["score"] / m[rn]["score"]) * 100
page(
    1,
    "遮住秤屏，模型还能估准多少？",
    f"在三种方法均有有效预测的 {m[q]['valid']:,} 张测试图上，Qwen D 的综合误差比 ResNet-50 低 {improve:.1f}%。两者均采用联合训练，Qwen D 在三个场景中的五项平均绝对误差（MAE）均更低。",
)
block("主实验  /  三个场景等权，SD-NMAE 越低越好")
table(
    ["方法", "选轮", "第一食堂", "第二食堂", "中餐", "综合分"],
    [
        [names[k], m[k]["epoch"]]
        + [f"{m[k][f]:.4f}" for f in ["cafe1", "cafe2", "cn", "score"]]
        for k in (rn, z, q)
    ],
    [41, 17, 28, 29, 27, 29],
    [2],
    10.2,
    8.5,
)
note(
    "统一用 3,866 张联合训练图的五项标签总体标准差作为分母。先对五项归一化 MAE 取平均，再对三组测试图等权平均。零样本只做推理。"
)
block("数据划分  /  第二食堂仅用于跨食堂测试")
table(
    ["来源", "训练", "验证", "测试", "划分依据"],
    [
        ["Café 1", "2,417", "324", "503", "沿用官方测试侧，训练侧按采集日分组"],
        ["Café 2", "0", "0", "228", "全部保留给最终测试"],
        [cnn, "1,449", "214", "477", "参与者分别为 71、10、10 人"],
        ["合计", "3,866", "538", "1,208", "训练和验证图号均与测试图号互斥"],
    ],
    [29, 20, 18, 19, 93],
    [3],
    9.6,
    7.9,
    blue,
    (0, 4),
)
note(
    "第一食堂共 3,244 张俯拍图，官方测试清单 507 张中有 503 张在本次数据范围内。中餐训练、验证、测试中分别有 993、148、476 张可定位秤屏，统一在原图上用中灰色覆盖该区。其余图像保持原样。"
)
block("训练与选择  /  两种模型均按验证分选中第 13 轮")
p = doc.add_paragraph()
p.alignment = PA.CENTER
p.add_run().add_picture(str(folder / "validation-curves.png"), width=Mm(172))
note(
    "图中横轴为轮次。所有微调配置从通用预训练权重独立启动，训练 15 轮，有效批量 32。每轮只评验证集，第一食堂与中餐等权，分数相同取较早一轮。单库实验只看第一食堂。"
)
line(
    "此前探索性实验已使用过部分图片。本轮没有用测试结果选轮，仍需用独立外部数据确认泛化表现。",
    9.5,
    True,
    pine,
    3,
)
page(
    2,
    "主实验的五项误差",
    "热量单位为 kcal，重量和三项营养素的单位为 g。最后一列是无量纲的 SD-NMAE。下表同。",
)
block("表 1  /  各模型全部有效图")
std_table(main_rows("main"), [2, 5, 8], ht=7.1)
note(
    "零样本使用 Qwen3.5-9B 的通用权重。Qwen D 更新全部 27 个视觉块、视觉嵌入、连接层和语言 LoRA，冻结语言主干。ResNet-50 从 ImageNet-1K V2 初始化。"
)
block("表 2  /  三种方法共同有效的图片")
std_table(main_rows("matched"), [2, 5, 8], ht=7.1)
note(
    "零样本有 5 张输出无效，Qwen D 有 1 张。主实验按模型各自有效图统计和按共同有效图统计的排名一致。无效输出按图号列在配套工作簿中。"
)
block("第二食堂仍是热量估计最难的场景")
u = contrast(q, rn, c2, "热量 kcal")
v = contrast(q, rn, c2, "重量 g")
line(
    f"两模型在第二食堂共有 {u['valid']} 张有效图。Qwen D 相对 ResNet-50 的热量 MAE 差为 {u['delta']:.2f} kcal，95% 区间 [{u['low']:.2f}, {u['high']:.2f}] 跨过零。重量 MAE 差为 {v['delta']:.2f} g，区间 [{v['low']:.2f}, {v['high']:.2f}]，重量方面的优势更明确。",
    10,
)
page(
    3,
    "秤屏读数对估重有多大影响？",
    "训练和验证使用相同的秤屏条件。每次选定权重后，再让同一模型分别处理遮挡图与原图，不重新选轮。",
)
block("表 3  /  中餐测试集的四种训练与测试组合")
v = []
for model in (rn, rr, q, qr, z):
    for view in ["遮挡", "原图"]:
        item = find("cross", model=model, view=view)
        v.append(
            [
                names[model],
                ("—" if model == z else item["train"]) + " → " + view,
                item["valid"],
            ]
            + nums(item)
        )
std_table(v, [0, 4], second="训练 → 测试", w0=26, w1=29, ht=7.95)
note(
    "前八行分别为两种联合模型的四种组合。最后两行为相同零样本模型的两种输入。计数不等时，工作簿另给出共同图号上的复算结果。"
)
block("表 4  /  两个训练版本在相同中餐遮挡图上的比较")
v = []
for model in (rn, rr, q, qr):
    x = find("cross_matched", model=model, view="遮挡")
    v.append([names[model], x["train"], x["valid"]] + nums(x))
std_table(v, [0, 2], second="训练输入", ht=8.2)
masked = find("cross", model=q, view="遮挡")
raw_on_mask = find("cross", model=qr, view="遮挡")
raw_on_raw = find("cross", model=qr, view="原图")
block("模型对秤屏读数敏感")
line(
    f"原图训练的 Qwen D 在原图上的重量 MAE 为 {raw_on_raw['mass']:.2f} g。固定权重，只在测试时遮挡秤屏，误差升至 {raw_on_mask['mass']:.2f} g。在 477 张遮挡测试图上，改用遮挡图训练后，误差降至 {masked['mass']:.2f} g，热量 MAE 由 {raw_on_mask['calories']:.2f} 降至 {masked['calories']:.2f} kcal。"
)
note(
    "遮挡后仍保留秤体、容器和拍摄背景。这个实验检验了模型对读数的依赖，无法直接推断日常无秤餐照上的精度。"
)

if all(k in {s["model"] for s in tab["single"]} for k in (r, a, b, c, d)):
    page(
        4,
        "解冻视觉编码器能带来多大收益？",
        "五组均用第一食堂的 2,417 张图训练、324 张图验证。第二食堂和中餐只用于测试。",
    )
    block("表 5  /  训练配置与最佳验证分")
    configs = [
        (r, "完整骨干与五维回归头", "23.5 M"),
        (a, "语言 LoRA", "43.3 M"),
        (b, "A 加视觉连接层", "83.4 M"),
        (c, "B 加末 4 个视觉块", "144.4 M"),
        (d, "语言 LoRA、连接层和完整视觉编码器", "499.3 M"),
    ]
    table(
        ["组别", "训练范围", "可训练参数", "选轮", "验证分"],
        [
            [
                names[k],
                scope,
                count,
                selected(k)["epoch"],
                f"{selected(k)['aggregate']:.4f}",
            ]
            for k, scope, count in configs
        ],
        [29, 86, 24, 15, 23],
        [4],
        9.4,
        7.0,
        blue,
        (0, 1),
    )
    note(
        "A 至 D 均冻结语言主干，LoRA 秩为 16，缩放参数为 32。语言 LoRA、连接层和视觉编码器的学习率依次为 1e−4、1e−5、2e−6。表中 M 表示百万。"
    )
    block("表 6  /  单库训练后的三组测试结果，中餐使用遮挡图")
    v = []
    for site in sites:
        for k, _, _ in configs:
            x = find("single", model=k, site=site)
            v.append([names[k], site, x["valid"]] + nums(x))
    std_table(v, [4, 9, 14], ht=6.45)
    note(
        "表 5 按第一食堂训练集的标准差归一化，表 6 使用联合训练集标准差。绿色标出验证分最低的 D 组。"
    )
    block("选择依据与迁移效果")
    one = find("single", model=d, site=cnn)
    line(
        f"D 组最后一轮验证分最低，继续训练的收益尚不确定。A、D 的三组测试集平均分为 {find('macro', model=a, view='遮挡')['score']:.4f} 和 {find('macro', model=d, view='遮挡')['score']:.4f}，表现接近。加入中餐联合训练后，D 组中餐热量 MAE 从 {one['calories']:.2f} 降至 {masked['calories']:.2f} kcal。",
        9.8,
    )
if "depth" in tab:
    depth = "D 双图 RGB-D"
    rgb = "D 单图 · 深度配对"
    page(
        5,
        "深度图是否改善了重量和热量估计？",
        "第一食堂的 1 张验证图没有可用深度。RGB 与 RGB-D 各自在其余 323 张相同验证图上选轮。两组均采用 D 策略，只在第一食堂训练。",
    )
    block("表 7  /  两种输入方式在共同有效测试图上的结果")
    v = []
    for site in (c1, c2):
        for k, name in ((rgb, "RGB"), (depth, "RGB-D")):
            x = find("depth", model=k, site=site, note="同图比较，按配对验证集选轮")
            v.append(
                [name + " · " + str(x["epoch"]) + " 轮", site, x["valid"]] + nums(x)
            )
    std_table(v, [1, 3], first="输入与选轮", ht=8.4, w0=32, w1=21)
    note(
        "RGB-D 把原始深度图的 0.20 至 0.50 米范围映射为近亮远暗的灰度图，无效值为黑色。它和 RGB 照片分别作为两张图输入，视觉序列由 100 个 token 增至 200 个。"
    )
    block("表 8  /  加入深度后的误差变化及 95% 分组自助法区间")
    v = []
    for site in (c1, c2):
        for k in ["热量 kcal", "重量 g"]:
            x = find("paired", contrast="RGB-D 减 RGB · 配对", target=k, site=site)
            v.append(
                [
                    site,
                    k,
                    x["valid"],
                    f"{x['delta']:+.2f}",
                    f"[{x['low']:+.2f}, {x['high']:+.2f}]",
                    "降低"
                    if x["high"] < 0
                    else ("升高" if x["low"] > 0 else "区间含零"),
                ]
            )
    table(
        ["场景", "指标", "有效", "误差差值", "95% 区间", "判断"],
        v,
        [27, 28, 20, 28, 47, 28],
        font=9.5,
        ht=8.5,
        tone=blue,
        align=(0, 1),
    )
    note(
        "差值为 RGB-D 的 MAE 减去 RGB 的 MAE，负值表示误差减小。四项差值均为正，按采集日成组抽样得到的区间均包含零。此次加入深度没有显示出明确的估重或热量估计优势。"
    )
    block("表 9  /  固定 RGB-D 权重，单独将第二张图置黑")
    v = []
    for site in (c1, c2):
        for mode in ["RGB-D", "深度置黑"]:
            x = next(
                xx
                for xx in tab["depth"]
                if xx["model"] == depth
                and xx["site"] == site
                and xx["view"] == mode
                and "同图" not in xx["note"]
            )
            v.append([mode, site, x["valid"]] + nums(x))
    std_table(v, [0, 2], first="输入", ht=8.2)
    note(
        "表 9 使用各自全部有效图，置黑只改变测试输入。置黑会造成分布变化，系统部署中加入深度的实际收益应以表 7 与表 8 为准。"
    )
    block("中餐的深度数据限制")
    line(
        "DFood-TJ 未提供与这些餐照配准的实测深度。本轮也测试了中餐 RGB 照片搭配纯黑第二图，结果单列在工作簿内，仅用于考查深度缺失的影响。"
    )

if "lookup" in tab and all(
    k in {s["model"] for s in tab["food"]} for k in (look, lookraw)
):
    page(
        6,
        "逐项估重再查表，能否替代直接预测？",
        "在同一份联合训练集上，另训一组 Qwen D。模型只输出名称和克数，每项乘以营养密度后按餐求和。英文食材使用 Nutrition5k 的成分表，中餐使用 DFood-TJ 的菜品密度表。",
    )
    block("表 10  /  遮挡训练与测试，两条路线在共同有效图上的结果")
    v = []
    for site in sites:
        for k in (q, look):
            x = find(
                "lookup",
                model=k,
                site=site,
                view="遮挡" if site == cnn else "RGB",
                note="全体有效",
            )
            v.append(["直接预测" if k == q else "逐项查表", site, x["valid"]] + nums(x))
    std_table(v, [0, 2, 4], first="路线", ht=8.1)
    note(
        f"直接预测和查表路线分别选中第 {selected(q)['epoch']}、{selected(look)['epoch']} 轮。两组均以整餐五项指标的验证误差选轮。逐项查表的营养密度若未命中，使用联合训练集中各营养素总量除以总重量得到的平均值。"
    )
    block("表 11  /  名称识别与命中项估重")
    v = []
    for site in sites:
        x = find("food", model=look, site=site, view="遮挡" if site == cnn else "RGB")
        v.append(
            [site, x["valid"]]
            + [f"{x[k]:.1%}" for k in ["precision", "recall", "micro_f1", "exact"]]
            + [f"{x['matched_mae']:.2f}", f"{x['unknown']:.1%}"]
        )
    table(
        ["场景", "有效", "精确率", "召回率", "微 F1", "全对率", "估重 MAE", "表外重量"],
        v,
        [25, 14, 22, 22, 20, 22, 28, 24],
        font=9.3,
        ht=8.6,
        tone=blue,
    )
    note(
        "名称经规范化后精确匹配。精确率、召回率与 F1 合并全部命中项计算。全对率要求整餐名称集合完全一致。估重 MAE 单位为 g，仅统计命中项。表外重量是查表失败项占总预测重量的比例。"
    )
    block("表 12  /  逐项查表在中餐上的秤屏消融")
    v = []
    for k in (look, lookraw):
        for view in ["遮挡", "原图"]:
            x = find("cross_matched", model=k, view=view)
            v.append([x["train"], view, x["valid"]] + nums(x))
    std_table(v, [0], first="训练输入", second="测试输入", ht=7.8)
    note(
        "四种组合取相同图号。该模型输出整餐清单，不输出像素掩码，同名项会合并。两库标注粒度不同，名称识别指标需在各数据集内解释。"
    )
    block("两个食堂的直接预测更准，中餐差异尚不明确")
    changes = [contrast(look, q, s, "热量 kcal")["delta"] for s in sites]
    interval = contrast(look, q, cnn, "热量 kcal")
    line(
        f"查表法在第一、第二食堂的热量 MAE 分别高 {changes[0]:.2f} 和 {changes[1]:.2f} kcal。中餐低 {abs(changes[2]):.2f} kcal，按参与者抽样得到的差值区间为 [{interval['low']:.2f}, {interval['high']:.2f}] kcal，包含零。",
        9.8,
    )
if "archive" in tab and "depth" in tab and len(tab["selection"]) == 12:
    n = tab["archive"][0]["valid"]
    page(
        7,
        "历史参照与复核方法",
        f"旧版第一食堂的 649 张图中，有 90 张也在本轮的 503 张测试图内。以下各方法均在其中 {n} 张共同有效图上计算。历史结果来自保存的逐图预测，未参与本轮选轮。",
    )
    block("表 13  /  第一食堂交集子集，供历史参照")
    short = {
        rn: "ResNet-50 联合",
        q: "Qwen D 联合",
        z: "Qwen 9B 零样本",
        look: "Qwen D 逐项查表",
        r: "ResNet-50 单库",
        d: "Qwen D 单库",
    }
    v = []
    for x in tab["archive"]:
        v.append(
            [
                short.get(x["model"], x["model"]),
                "历史" if x["note"] != "本轮推理" else "本轮",
            ]
            + nums(x)
        )
    table(
        ["方法", "来源"] + labels, v, [51, 16, 18, 18, 17, 16, 16, 24], font=9.0, ht=7.7
    )
    note(
        "课程提供的 ResNet-50 发布权重采用另一套训练划分，因此本轮主实验使用从 ImageNet 初始化后重新训练的模型。历史方法的训练数据和推理配置各异，交集结果只作补充。"
    )
    block("表 14  /  用于 SD-NMAE 的训练集总体标准差")
    v = []
    for item in tab["scale"]:
        if item["note"] == "总体标准差":
            v.append(
                [item["scope"], f"{item['n']:,}"]
                + [f"{item[k]:.3f}" for k in fields[:-1]]
            )
    table(
        ["数据", "图数"] + labels[:-1],
        v,
        [38, 18, 29, 25, 22, 22, 22],
        [0],
        9.5,
        8.4,
        blue,
    )
    note(
        "每项预测与真实值的绝对差取样本平均，得到该项 MAE。分别除以上表相应标准差，再平均五项，得到标准差归一化平均绝对误差（SD-NMAE）。该指标没有单位，数值越低越好。"
    )
    block("如何复核与引用")
    line(
        "联合训练验证分对第一食堂与中餐等权，汇报用的跨场景综合分对三个测试集等权。ResNet-50 的训练目标为标准化标签的均方误差，Qwen 的训练目标为输出文本的交叉熵。两者的训练损失不能直接比较。",
        9.8,
    )
    line(
        "配对区间基于相同图片，按采集日或参与者有放回抽样 10,000 次。每种配置只使用一个训练种子，区间反映测试样本差异，未覆盖不同训练种子的波动。",
        9.8,
    )
    line(
        "配套工作簿含各轮验证分、选轮依据、每张图的真值与预测、未解析输出、配对区间和完整划分清单。",
        9.5,
        True,
        pine,
        3,
    )

path = (
    folder / "preview.docx"
    if args.partial
    else out / "NutriScan-validation-report.docx"
)
path.parent.mkdir(exist_ok=True, parents=True)
doc.core_properties.title = "NutriScan  ·  两库联合训练与验证集选轮实验"
doc.core_properties.author = "NutriScan"
doc.save(path)
print(path)
