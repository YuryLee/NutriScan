"""Export the verified point estimates and denominators to a classroom-ready workbook."""
from pathlib import Path
import csv
import json
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.drawing.image import Image as XLImage
from compare import HERE, LABELS, COHORTS, OUTPUT, TARGETS

PUBLISH=HERE.parents[1]/"NutriScan_deliverables"
TEAL,GREY,INK="166459","E9F1ED","1F3438"
def fill(c):return PatternFill("solid",fgColor=c)
def setup(ws,header,widths):
    ws.append(header);ws.freeze_panes="C2";ws.sheet_view.showGridLines=False
    ws.sheet_properties.pageSetUpPr.fitToPage=True
    ws.page_setup.orientation="landscape";ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=0
    for i,w in enumerate(widths,1):ws.column_dimensions[get_column_letter(i)].width=w
    ws.row_dimensions[1].height=32
    for c in ws[1]:
        c.fill=fill(TEAL);c.font=Font(name="等线",bold=True,color="FFFFFF",size=11);c.alignment=Alignment(vertical="center",wrap_text=True)
def polish(ws):
    for n,row in enumerate(ws.iter_rows(min_row=2),2):
        ws.row_dimensions[n].height=25
        for c in row:
            c.font=Font(name="等线",size=11,color=INK);c.alignment=Alignment(vertical="center",wrap_text=True)
            if n%2==0:c.fill=fill("F0F6F4")
            if isinstance(c.value,float):c.number_format="0.00"
    ws.auto_filter.ref=ws.dimensions
def mark(c):
    c.fill=fill("CDEBDC");c.font=Font(name="等线",color="135946",bold=True,size=11)
def main():
    with (OUTPUT/"metrics.csv").open(encoding="utf-8-sig",newline="") as f:
        data=list(csv.DictReader(f))
    idx={(r["cohort"],r["scope"],r["model"]):r for r in data}
    book=Workbook();wg=book.active;wg.title="热量对比"
    setup(wg,["方法","第一食堂 MAE (kcal)","第二食堂 MAE (kcal)","DFood 原始 MAE (kcal)","DFood 去重 MAE (kcal)"],[42,22,22,27,27])
    for model,name in LABELS.items():
        wg.append([name]+[float(idx[(co,"all_six",model)]["calories_mae"]) for co in COHORTS])
    wg.append(["共同评分图数"]+[int(idx[(co,"all_six","joint")]["scored"]) for co in COHORTS])
    wg.append(["各方法尝试图数"]+[int(idx[(co,"all_six","joint")]["attempted"]) for co in COHORTS])
    polish(wg);wg.auto_filter.ref="A1:E7"
    for col in range(2,6):
        minimum=min(wg.cell(i,col).value for i in range(2,8))
        for i in range(2,8):
            if wg.cell(i,col).value==minimum:mark(wg.cell(i,col))
    labels=[("共同图像·六法","all_six"),("共同图像·直接五法","direct_five"),("各法全部有效图","per_model")]
    for title,scope in labels:
        ws=book.create_sheet(title)
        setup(ws,["测试集","方法","总图数","有效","无效","实际评分","热量 MAE (kcal)","重量 MAE (g)","蛋白质 MAE (g)","碳水 MAE (g)","脂肪 MAE (g)"],[26,42,12,12,12,14,20,18,20,18,18])
        for co,n in COHORTS.items():
            start=ws.max_row+1
            for m,label in LABELS.items():
                r=idx.get((co,scope,m))
                if r:
                    ws.append([n,label]+[int(r[k]) for k in ("attempted","valid","invalid","scored")]+[float(r[k+"_mae"]) for k in TARGETS])
            end=ws.max_row
        polish(ws)
        if scope!="per_model":
            chunk=6 if scope=="all_six" else 5
            for lo in range(2,ws.max_row+1,chunk):
                for c in range(7,12):
                    best=min(ws.cell(i,c).value for i in range(lo,lo+chunk))
                    for i in range(lo,lo+chunk):
                        if ws.cell(i,c).value==best:mark(ws.cell(i,c))
    sheet=book.create_sheet("评测口径");setup(sheet,["项目","说明"],[33,115])
    for a,b in [
        ("输入与输出","所有方法的测试输入仅含一张 RGB 餐图和适用的固定指令。整盘生成模型一次输出热量、重量、蛋白质、碳水、脂肪。分割模型先输出实例、类别和克数，再查固定成分表。"),
        ("指标","逐图平均绝对误差 MAE。热量单位 kcal，四项质量单位 g。值越低越好。彩色格为同一测试范围、同一指标的最低全精度点估计。"),
        ("相同图片","主表固定六种方法都有效的图片集合。直接五法表单独计算五种直接方法的交集。各法全部有效图可查看失败对分母的影响。没有为无效输出填零。"),
        ("第一食堂","复原课程参考作者的 2,595 训练 / 649 测试划分。按扫描编号随机划分，同盘加菜阶段可能跨区。作者基线目标标准化使用了全 3,244 份的统计量。"),
        ("第二食堂","包含另 228 个有俯拍 RGB 的餐号。整餐四个营养列原为零，因此使用官方逐食材营养和；重量采用整餐重量。"),
        ("DFood-TJ 原始评估区","沿用 v3 营养估计程序按行序后 20% 的 656 张图片（编号 002625–003280）。同一份食物可能多视角，且有图像与标签冲突。作者原代码使用这一区选权重，本次新增模型固定训练轮数。"),
        ("DFood-TJ 去重评估区","此前冻结的 2,176 份无冲突、去重代表图中，477 份图号落在后 656 张。这是原始区的子集。"),
        ("中餐训练端","原始前 2,624 张中保留 1,699 份清理后代表图，再排除所有评估区参与者及其像素，最终 1,663 份（81 名参与者）。仅图与营养标注用于直接训练。"),
        ("空掩膜","分割方法预测没有食物时，五项预测均记为 0 并照常参与 MAE。第一食堂 7 张、第二食堂 2 张，中餐原评估区 35 张、其中清理区 22 张。"),
        ("作者基线","课程 ResNet-50 发布权重，在 Nutrition5k 上训练。另一个 ResNet 从这份权重开始，仅用中餐训练图全参数微调 15 轮。"),
        ("整盘 Qwen","Qwen3.5-9B 公开权重直接零样本、仅用第一食堂训练 2,595 份的 LoRA、两库合计 4,258 份从同一公开权重独立训练的 LoRA。两种 LoRA 都用 2 轮，联合模型训练图更多。"),
        ("分割与查表","使用冻结的完整 Qwen3.5-9B 视觉特征和语言末层图像 token，训练实例掩膜、食物类别与克数任务头。逐个预测区域用 DFoodTJ-Nutr 的公开每克营养值换算，汇总一张图的五项指标。"),
        ("中餐迁移","中餐图包括单道成品菜和拼盘，一张图可能只是一次用餐的一部分。原图有时能看到厨房秤读数，适用场景应据此解释。"),
        ("数据来源","Nutrition5k（Google Research）、课程参考作者训练 Notebook、DFood-TJ v3（Science Data Bank）。逐图模型输出和可复算汇总脚本见同一项目。")]:
        sheet.append([a,b])
    polish(sheet);sheet.freeze_panes="A2"
    for i in range(2,sheet.max_row+1):sheet.row_dimensions[i].height=45
    seg=HERE/"seg_weight"
    spatial=json.loads((seg/"metrics.json").read_text())
    audit=json.loads((seg/"alignment_audit.json").read_text())
    loc=spatial["spatial"]
    q=book.create_sheet("分割与估重");setup(q,["检验项目","结果","范围或解释"],[37,23,95])
    stage_rows=[
        ("完整模型","Qwen3.5-9B","冻结视觉与语言主干，抽取语言末层图像 token 和视觉 token，训练实例分割、类别与克数任务头。"),
        ("估重训练图数",audit["weight_train_after_seg_holdout"],"来自患者隔离的 DFood 前段。另留含真掩膜的参与者做分割测试。"),
        ("像素对齐的掩膜训练图",audit["mask_train"],"分割库和营养库按图像内容相同匹配，使用发布的真实掩膜。"),
        ("掩膜留出图数",loc["n_images"],f'来自 {loc["n_people"]} 位不参加分割模型训练的参与者。'),
        ("食物前景 IoU（合并像素）",loc["micro_fg_iou"],"食物前景交集像素 / 并集像素；不区分类别或实例。"),
        ("食物前景 Dice（合并像素）",loc["micro_fg_dice"],"两倍交集像素除以预测与真实前景像素数之和。"),
        ("配对实例 IoU",loc["matched_instance_iou"],"每图最大化实例 IoU 一一匹配；分母为每图真实/预测实例数较大者之和，漏检及多检为零。"),
        ("实例召回（IoU ≥ 0.5）",loc["instance_recall_at_iou50"],"通过阈值的匹配实例数 / 真实实例数。"),
        ("实例精确率（IoU ≥ 0.5）",loc["instance_precision_at_iou50"],"通过阈值的匹配实例数 / 预测实例数。"),
    ]
    for n,which in [("原始656","dfood_raw"),("去重477","dfood_clean")]:
        near=spatial["nutrition"][which]["food_id_and_mass"]
        stage_rows.extend([
            (n+" 菜品ID召回率",near["recall"],"按图将同一类别合并，计算预测命中的真实菜品ID占比。"),
            (n+" 菜品ID精确率",near["precision"],"按图合并同类后，预测类别中命中真实菜品的比例。"),
            (n+" 识别正确的估重 MAE (g)",near["mae_grams_correctly_named"],"同图同菜名的克数相加后，仅统计匹配成功的菜品。"),
            (n+" 全部真实菜品估重 MAE (g)",near["mae_grams_all_true_foods_missing_as_zero"],"按全部真实菜品计，漏掉的菜以预测 0 g 计；多报菜另由精确率体现。")])
    for row in stage_rows:q.append(row)
    polish(q)
    for i in range(2,q.max_row+1):
        q.row_dimensions[i].height=35
        if isinstance(q.cell(i,2).value,float) and q.cell(i,2).value<=1:q.cell(i,2).number_format="0.0%"
    q.freeze_panes="B2"
    if (OUTPUT/"dfood_002629.png").is_file():
        case=book.create_sheet("实例示意");case.sheet_view.showGridLines=False
        case.add_image(XLImage(str(OUTPUT/"dfood_002629.png")),"A1")
    occ=HERE/"joint_direct/scale_occlusion/batch24/metrics.json"
    if occ.is_file():
        oc=json.loads(occ.read_text())
        diag=book.create_sheet("秤面遮挡复核");setup(diag,["同图处理","照片数","重量 MAE (g)","逐克命中","热量 MAE (kcal)"],[40,15,24,19,25])
        for k,title in [("original","原图"),("screen","遮住秤面读数"),("background","遮同面积的背景")]:
            v=oc[k];diag.append([title,v["valid"],v["mae"]["mass_g"],v["mass_exact"],v["mae"]["calories_kcal"]])
        polish(diag);diag.freeze_panes="B2"
        diag.merge_cells("A6:E6")
        diag["A6"].value="21 张均为秤面清楚的单菜照片（108–217 g）；原图复跑完全复现主实验五项输出。同批量、同图同面积比较，逐张检查未遮食物。"
        diag["A5"].value=None;diag["A6"].alignment=Alignment(wrap_text=True);diag.row_dimensions[6].height=37
    PUBLISH.mkdir(exist_ok=True)
    path=PUBLISH/"NutriScan_三测试集对比.xlsx";book.save(path)
    print(path)
if __name__=="__main__":main()
