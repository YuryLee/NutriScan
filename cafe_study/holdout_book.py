"""Format audited comparison tables for classroom use, from saved per-image predictions."""

import argparse
import json
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as col
from openpyxl.worksheet.hyperlink import Hyperlink
from openpyxl.formatting.rule import ColorScaleRule
from cohort import RUN, DATA
from holdout_tables import MAIN, TITLES

SHEETS = {
    "main": (
        "主实验",
        "联合训练时遮挡秤屏，零样本仅在推理时遮挡。各自有效图上的五项 MAE 与 SD-NMAE 均越低越好。",
    ),
    "fair_macro": (
        "主实验同图综合",
        "对三种方法都有效的同一批图，先计算分域综合误差，再对三个场景等权平均。分母仅用联合训练标签估计。",
    ),
    "matched": (
        "共同有效主实验",
        "同一测试集内，只保留主实验全部模型均可解析的图片。与各自有效结果区分。",
    ),
    "macro": (
        "三域综合分",
        "同一组模型固定权重，分别搭配遮挡和原图中餐测试。综合分对三域等权，均按联合训练集标准差归一化。",
    ),
    "selection": (
        "验证集选轮",
        "15 轮中取验证分最低者，平局取较早轮次。单库只用 Café 1，联合等权使用 Café 1 和中餐。",
    ),
    "cross": (
        "秤屏消融",
        "仅中餐 477 张。训练、验证同条件，模型选定后只更换测试图片。遮挡仅针对 476 张可定位秤屏的图。",
    ),
    "cross_matched": (
        "秤屏同图对照",
        "直接预测两模型八组、查表四组和零样本两组分别取共同有效交集，确保每个对照组用相同图号。",
    ),
    "single": (
        "单库与解冻",
        "单库仅在 Café 1 上训练和选轮。固定权重后测试三个场景。中餐测试均遮挡秤屏。",
    ),
    "tuning": (
        "视觉解冻同图比较",
        "A 至 D 按相同的第一食堂验证集选轮，每个场景仅保留四组共同有效的测试图。中餐固定遮挡秤屏。",
    ),
    "transfer": (
        "单库与联合同图比较",
        "第一食堂单库与两库联合训练在完全相同的测试图片上对比。联合训练和中餐测试均遮挡秤屏，差值区间见配对表。",
    ),
    "depth": (
        "深度与置黑",
        "实测深度仅覆盖两处食堂。置黑为同一权重的对照，中餐双图场景的第二张恒为黑图，不计入 RGB-D 结论。",
    ),
    "lookup": (
        "直接与查表",
        "同图比较。按真实食物名称数分组，单项与多项分别统计。训练和测试是否遮挡见各列。",
    ),
    "food": (
        "逐食材评测",
        "名称按规范化字符串精确匹配，跨图片汇总命中数。重量误差仅计算名称命中项，表外项使用训练集平均营养密度。",
    ),
    "diagnostics": (
        "真实总重与查表核验",
        "仅供误差分析。用真实名称与克数核对营养表，再考查对原预测提供真实总重的影响。使用真实标签的行不参加模型对比。",
    ),
    "paired": (
        "配对差与区间",
        "前一方法减后一方法，负值表示前者误差较低。按采集日或参与者做 10,000 次分组自助抽样，给出 95% 区间。",
    ),
    "archive": (
        "历史参照90图",
        "仅限 Café 1 官方测试与旧 649 张的共同部分。所有方法再取共同有效交集，公开模型仅供参考，未纳入主排名。",
    ),
    "all": (
        "所有模型全部指标",
        "各自有效图。横向比较使用联合训练集标准差。单库另列仅用第一食堂标准差计算的分数。",
    ),
    "validation": (
        "逐轮验证",
        "直接法和逐食材查表法均按各自的验证集五项 MAE 选轮，训练损失仅供同模型纵向观察。",
    ),
    "scale": (
        "归一化参数",
        "各训练清单独立计算总体标准差，ddof = 0。未用验证集或测试集拟合。",
    ),
    "invalid": (
        "无效输出",
        "解析失败单独计数。保留失败模型的回答供核查，不按零值计入均值。",
    ),
    "per_image": (
        "逐图预测",
        "每行保留一张图的一次预测。单图分数按联合训练集总体标准差计算，空单元格代表未解析出完整结果。",
    ),
    "item_raw": (
        "逐项回答",
        "保留逐食材查表的原始生成内容，以膳食表中每克营养量乘以预测克数求和。",
    ),
    "roster": (
        "固定清单",
        "本版共 5,612 张餐图。train 为训练，val 为验证，test 为测试。原图和遮挡图共用餐号。",
    ),
}
LABELS = dict(
    model="模型",
    train="训练条件",
    site="数据来源",
    view="测试输入",
    epoch="轮次",
    n="总图数",
    valid="有效图",
    calories="热量 kcal",
    mass="重量 g",
    protein="蛋白质 g",
    carb="碳水 g",
    fat="脂肪 g",
    score="SD-NMAE",
    own="本组归一化",
    note="说明",
    size="训练数",
    val_count="验证数",
    aggregate="验证综合分",
    criterion="选轮数据",
    loss="训练损失",
    scope="统计范围",
    cafe1="Café 1",
    cafe2="Café 2",
    cn="DFood-TJ",
    contrast="配对比较",
    groups="分组数",
    target="指标",
    delta="平均差值",
    low="区间下界",
    high="区间上界",
    id="餐图编号",
    status="解析状态",
    text="生成文本",
    hits="命中数",
    estimated="预测项数",
    truth="标注项数",
    precision="精确率",
    recall="召回率",
    micro_f1="微平均 F1",
    exact="整图名称全对率",
    matched_mae="命中项 MAE (g)",
    matched_median="命中项中位差 (g)",
    missing="表外项数",
    unknown="表外重量占比",
    row_score="单图分数",
    source="来源",
    split="用途",
    dish_id="餐图编号",
)
for k in ["calories", "mass", "protein", "carb", "fat"]:
    LABELS["true_" + k] = "标注 " + LABELS[k]
    LABELS["pred_" + k] = "预测 " + LABELS[k]
W = dict(
    model=29,
    note=35,
    site=18,
    view=14,
    train=15,
    epoch=9,
    n=10,
    valid=10,
    score=14,
    criterion=22,
    contrast=50,
    target=16,
    id=23,
    status=25,
    text=82,
    source=16,
    split=13,
    dish_id=23,
    scope=21,
)
pct = {"precision", "recall", "micro_f1", "exact", "unknown"}
precise = {
    "score",
    "own",
    "aggregate",
    "cafe1",
    "cafe2",
    "cn",
    "row_score",
    "loss",
    "delta",
    "low",
    "high",
}
ink = "0D332F"
pine = "136452"
blue = "255479"
orange = "A8531F"
soft = "E8F4EE"
paper = "F4F8F7"
gray = "546865"


def fill(c):
    return PatternFill("solid", fgColor=c)


def paint(
    c, color="172E2B", bg="FFFFFF", bold=False, size=10, align="left", wrap=False
):
    c.font = Font(name="Microsoft YaHei", color=color, size=size, bold=bold)
    c.fill = fill(bg)
    c.alignment = Alignment(
        horizontal=align,
        vertical="center",
        wrap_text=wrap,
        indent=1 if align == "left" else 0,
    )


def line(ws, i, first, last, value, bg=ink, color="FFFFFF", size=11, bold=False, ht=27):
    if last > first:
        ws.merge_cells(start_row=i, start_column=first, end_row=i, end_column=last)
    cell = ws.cell(i, first, value)
    paint(cell, color, bg, bold, size, wrap=True)
    ws.row_dimensions[i].height = ht
    return cell


def internal(c, t):
    c.hyperlink = Hyperlink(
        ref=c.coordinate, location="'" + t + "'!A1", display=c.value
    )


def write_table(wb, key, series):
    title, cap = SHEETS[key]
    if not series:
        return
    ws = wb.create_sheet(title)
    names = list(series[0])
    n = len(names)
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 82 if n > 10 else 93
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_title_rows = "1:3"
    color = (
        pine
        if key in ("main", "macro", "matched", "selection", "scale")
        else (
            blue
            if key
            in ("validation", "roster", "per_image", "item_raw", "all", "invalid")
            else orange
        )
    )
    ws.sheet_properties.tabColor = color
    back = line(ws, 1, 1, 1, "‹ 总览", bg=color, bold=True, ht=32)
    internal(back, "总览")
    line(ws, 1, 2, n, "NutriScan   /   " + title, bold=True, size=14, ht=32)
    line(ws, 2, 1, n, cap, soft, pine, 10, False, 43 if n < 6 else 29)
    for j, k in enumerate(names, 1):
        c = ws.cell(3, j, LABELS[k])
        paint(c, "FFFFFF", color, True, align="center")
        width = W.get(k, max(14, len(LABELS[k]) + 7))
        if k.startswith(("true_", "pred_")):
            width = 18
        if n < 6:
            width = max(width, 26)
        ws.column_dimensions[col(j)].width = width
    ws.row_dimensions[3].height = 26
    ws.freeze_panes = "B4" if n < 6 else "C4"
    ws.auto_filter.ref = "A3:" + col(n) + str(len(series) + 3)
    for i, r in enumerate(series, 4):
        assert set(r) == set(names)
        if len(series) < 1500:
            ws.row_dimensions[i].height = (
                26 if key not in ("invalid", "item_raw") else 52
            )
        for j, k in enumerate(names, 1):
            v = r[k]
            c = ws.cell(i, j)
            c.value = v
            if isinstance(v, str):
                c.data_type = "s"
            if len(series) < 1500:
                accent = k in ("score", "aggregate")
                paint(
                    c,
                    pine if accent else ink,
                    soft if accent else ("FFFFFF" if i % 2 == 0 else paper),
                    accent,
                    10,
                    "left" if isinstance(v, str) else "center",
                    k in ("text", "contrast", "note"),
                )
            if isinstance(v, float):
                c.number_format = (
                    "0.00%" if k in pct else ("0.0000" if k in precise else "0.00")
                )
    if key in ("macro", "validation"):
        j = col(names.index("score" if key == "macro" else "aggregate") + 1)
        ws.conditional_formatting.add(
            f"{j}4:{j}{3 + len(series)}",
            ColorScaleRule(
                start_type="min",
                start_color="C7ECD6",
                end_type="max",
                end_color="FDE4D6",
            ),
        )


def book(partial):
    folder = RUN / ("interim" if partial else "summary")
    tables = json.loads((folder / "tables.json").read_text())
    wb = Workbook()
    ws = wb.active
    ws.title = "总览"
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 90
    ws.sheet_properties.tabColor = ink
    for j, w in enumerate([30, 11, 14, 14, 14, 14, 14, 15], 1):
        ws.column_dimensions[col(j)].width = w
    line(
        ws,
        1,
        1,
        8,
        "NutriScan    /    新划分与验证集选轮"
        + ("     ·     阶段结果" if partial else ""),
        size=18,
        bold=True,
        ht=45,
    )
    line(
        ws,
        2,
        1,
        8,
        "3,866 张训练图     /     538 张验证图     /     1,208 张测试图     /     三个测试场景",
        pine,
        "FFFFFF",
        12,
        True,
        32,
    )
    line(
        ws,
        3,
        1,
        8,
        "主实验  /  三种方法共同有效的图片。中餐遮挡秤屏。各场景列为热量 MAE（kcal），SD-NMAE 汇总五项误差。",
        paper,
        ink,
        10,
        False,
        26,
    )
    for j, text in enumerate(
        [
            "模型",
            "选轮",
            "有效图",
            "Café 1",
            "Café 2",
            "DFood-TJ",
            "SD-NMAE",
            "图像条件",
        ],
        1,
    ):
        paint(ws.cell(5, j, text), "FFFFFF", pine, True, align="center")
    ws.row_dimensions[5].height = 26
    i = 6

    def overview_row(m, detail):
        nonlocal i
        vals = [m["model"], m["epoch"], m["valid"]]
        for s, v in [("Café 1", "RGB"), ("Café 2", "RGB"), ("DFood-TJ", m["view"])]:
            vals.append(
                next(
                    t["calories"]
                    for t in tables[detail]
                    if t["model"] == m["model"] and t["site"] == s and t["view"] == v
                )
            )
        vals.extend([m["score"], m["view"]])
        for j, v in enumerate(vals, 1):
            c = ws.cell(i, j, v)
            paint(
                c,
                pine if j == 7 else ink,
                soft if j == 7 else (paper if i % 2 == 0 else "FFFFFF"),
                j in (1, 7),
                11,
                "left" if j == 1 else "center",
            )
            if j in (4, 5, 6, 7):
                c.number_format = "0.0000" if j == 7 else "0.00"
        ws.row_dimensions[i].height = 27
        i += 1

    for m in tables["fair_macro"]:
        overview_row(dict(m, view="遮挡"), "matched")
    line(
        ws,
        i,
        1,
        8,
        "各自有效图  /  主实验、逐项查表和原图消融。分列含义同上。",
        blue,
        "FFFFFF",
        11,
        True,
    )
    i += 1
    for n in list(MAIN) + ["q_items", "r_raw", "q_raw", "q_items_raw"]:
        cand = [
            r
            for r in tables["macro"]
            if r["model"] == TITLES[n]
            and r["view"] == ("原图" if n.endswith("_raw") else "遮挡")
        ]
        if not cand:
            continue
        overview_row(cand[0], "all")
    i += 1
    line(ws, i, 1, 8, "方法与边界", ink, "FFFFFF", 12, True)
    i += 1
    notes = [
        "第一食堂有 2,417 / 324 / 503 张。官方训练侧按采集日留出验证图。第二食堂 228 张只做跨食堂测试。",
        "中餐按 71 / 10 / 10 位参与者分为 1,449 / 214 / 477 张。其中 993 / 148 / 476 张有秤屏标注，遮挡其读数区域，其余保留原图。",
        "12 组各自训练 15 轮，仅验证集选轮。联合训练的两个验证来源等权。单库和 RGB-D 仅用第一食堂验证。零样本无需选轮。",
        "综合误差以五项 MAE 除以联合训练集各自的总体标准差，先在域内平均，再对三个场景等权平均，越低越好。单库选轮只用单库标准差。",
        "表格保留全部有效输出并单列失败样本。「共同有效主实验」在完全相同的图片上重算，查询具体方法请点击下方目录。",
        "旧版实验使用过部分测试图。复现本轮需从通用预训练模型重新开始。课程发布权重只在共同留出子集作历史参照。",
    ]
    if partial:
        notes.insert(
            0,
            "此为训练期间导出的阶段记录，仅含已完成全部测试的配置，最终结果以完整工作簿为准。",
        )
    for note in notes:
        line(ws, i, 1, 8, note, paper if i % 2 == 0 else "FFFFFF", ink, 10, False, 38)
        i += 1
    line(ws, i, 1, 8, "目录    /    点击工作表名称跳转", ink, "FFFFFF", 12, True)
    i += 1
    for k, (title, details) in SHEETS.items():
        if not tables.get(k):
            continue
        c = line(ws, i, 1, 1, title, soft, pine, 10, True, 35)
        internal(c, title)
        line(
            ws, i, 2, 8, details, paper if i % 2 == 0 else "FFFFFF", gray, 10, False, 35
        )
        i += 1
        write_table(wb, k, tables[k])
    ws.freeze_panes = "B6"
    out = (
        DATA
        / "NutriScan_deliverables"
        / (
            "NutriScan-validation-progress.xlsx"
            if partial
            else "NutriScan-validation-results.xlsx"
        )
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix(".tmp.xlsx")
    wb.save(tmp)
    check = load_workbook(tmp, read_only=True, data_only=True)
    for key, (sheet, _) in SHEETS.items():
        if tables.get(key):
            assert check[sheet].max_row == 3 + len(tables[key])
    assert check["固定清单"].max_row == 5615
    print("workbook", out, len(check.sheetnames), tmp.stat().st_size)
    check.close()
    tmp.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    book(p.parse_args().partial)
