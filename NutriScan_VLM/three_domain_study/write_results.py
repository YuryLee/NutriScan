"""Write a readable result table from the same verified metric rows used by Excel."""
import csv
import json
from compare import HERE,COHORTS,OUTPUT,LABELS,TARGETS
def main():
    with (OUTPUT/"metrics.csv").open(encoding="utf-8-sig") as f:
        idx={(r["cohort"],r["scope"],r["model"]):r for r in csv.DictReader(f)}
    def row(c,m,s="all_six"):return idx[c,s,m]
    def fmt(c,m,k="calories",s="all_six"):return f"{float(row(c,m,s)[k+'_mae']):.2f}"
    headers=['热量 MAE（kcal）','重量 MAE（g）','蛋白质 MAE（g）','碳水 MAE（g）','脂肪 MAE（g）']
    summary=['# NutriScan 三个测试集的比较','',
      '每种方法收到相同的单张 RGB 餐图。前五种方法直接输出整盘五项数值；第六种使用预测的分割区域、菜品类别和克数查表求和。以下数字均为逐图平均绝对误差（MAE），越低越好。','',
      '## 热量对比','', '| 方法 | 第一食堂 | 第二食堂 | DFood-TJ 作者评估区 | DFood-TJ 去重子集 |','|---|---:|---:|---:|---:|']
    for m,n in LABELS.items():summary.append('| '+n+' | '+' | '.join(fmt(c,m) for c in COHORTS)+' |')
    summary.extend(['| 共同评分张数 / 输入张数 | '+' | '.join(f'{row(c,"zero")["scored"]} / {row(c,"zero")["attempted"]}' for c in COHORTS)+' |','',
        '主表按六种方法的有效图号取交集。DFood-TJ 原始评估区含后 656 张图；去重口径中的 477 个代表图都属于这 656 张。[各方法自己的有效分母和五项 MAE](comparison/metrics.csv)'])
    for c,domain in COHORTS.items():
        summary.extend(['',f'## {domain}的五项误差','', '| 方法 | '+' | '.join(headers)+' | 无效 / 尝试 |','|---|---:|---:|---:|---:|---:|---:|'])
        for m,n in LABELS.items():
            r=row(c,m)
            summary.append('| '+n+' | '+' | '.join(fmt(c,m,k) for k in TARGETS)+f' | {r["invalid"]}/{r["attempted"]} |')
    summary.extend(['','## 数据与训练','',
        '- 第一食堂使用参考作者划分重建，训练 2,595，测试 649；参考作者的营养目标标准化使用过全部 3,244 行。第二食堂取全部有俯拍 RGB 的 228 餐，营养由原始逐项标签相加得到。[参考作者复现证据](../../NutriScan_baseline/reference/AUTHOR_SPLIT.md) · [第二食堂标签](../external_holdout/README.md)',
        '- DFood-TJ 的后 656 张是作者训练中用于验证并在 eval 中复用的编号段。原始前 2,624 张经去重、排除冲突图、排除全部评估区参与者及其图像后，训练使用 81 人的 1,663 张；原始评估区有重复视角或相同图像冲突标签，另列清理集作敏感性分析。训练图片与三个测试域的输入文件无相同原始字节或相同解码像素。[划分清单](manifests/split_audit.json) · [独立图像核查](integrity/image_audit.json) · [DFood-TJ v3](https://doi.org/10.57760/sciencedb.28012)',
        '- 两个 ResNet 均始于课程作者的 Nutrition5k 权重，后者用中餐样本全参微调 15 个固定轮次。三个直接估计的 Qwen3.5-9B 条件分别使用原始权重、仅第一食堂的 LoRA、两库合计 4,258 张的新 LoRA。两个适配器都从同一公开 9B 权重独立训练 2 轮，全局批量 16、秩 16、缩放 32，联合训练更新 534 步。推理用同一固定五字段指令和贪心解码。生成格式允许剥除单层 Markdown 围栏。[中餐 ResNet](resnet_dfood/README.md) · [联合 LoRA 配置与核验](joint_direct/verified.json)',
        '- DFood-TJ 原图可能拍到厨房秤。联合 9B 在原始评估区的 354/656 张上预测重量逐克一致。此前固定盲审抽查与评估区的交集有 27 张；21 张秤面清楚的照片全部逐克匹配。该样本中没有明确看不到秤面的一组，不能由此推算日常无秤餐图精度。[秤面核查](joint_direct/scale_sensitivity.csv)'])
    seg=HERE/'seg_weight'
    nums=json.loads((seg/'metrics.json').read_text());a=json.loads((seg/'alignment_audit.json').read_text());sp=nums['spatial'];w=nums['nutrition']['dfood_raw']['food_id_and_mass']
    summary.extend(['','## 分割、逐菜估重与查表','',
        f'模型用完整冻结的 Qwen3.5-9B 视觉特征和最后一层语言图像 token，训练区域分割、菜品分类与克数预测头。匹配两套官方发布文件的解码像素，获得真实掩膜与称重照片的对应。分割模型训练使用 {a["weight_train_after_seg_holdout"]} 张带逐菜克数的中餐图，其中 {a["mask_train"]} 张有真掩膜。每个预测区域匹配一个训练中见过的中餐菜品 ID，按作者 DFoodTJ-Nutr 表中的每克热量和营养密度分别乘以估计重量，再按图求和。来自两家 Nutrition5k 食堂的照片也使用同一中餐表。',
        '',f'另留 {sp["n_people"]} 位参与者的 {sp["n_images"]} 张真掩膜图测定位，他们的所有图均从这一方法的训练目标中移除。原始后 656 张中，与分割库像素完全匹配的图有 {a["raw_656_with_pixel_match"]} 张。以下空间指标按独立掩膜留出集计算。','',
        '| 中间环节 | 实测结果 | 口径 |','|---|---:|---|',
        f'| 食物前景 IoU / Dice | {sp["micro_fg_iou"]:.1%} / {sp["micro_fg_dice"]:.1%} | 合并全体像素，区分食物与背景 |',
        f'| 配对的实例 IoU | {sp["matched_instance_iou"]:.1%} | 按图一对一匹配，未匹配记 0 |',
        f'| 实例精确率 / 召回率 | {sp["instance_precision_at_iou50"]:.1%} / {sp["instance_recall_at_iou50"]:.1%} | IoU 至少 0.50 |',
        f'| 中餐菜品 ID 精确率 / 召回率 | {w["precision"]:.1%} / {w["recall"]:.1%} | 原始中餐 656 张，同图同类合并 |',
        f'| 识别对的菜品估重 MAE | {w["mae_grams_correctly_named"]:.2f} g | 仅计匹配的菜品类别 |',
        f'| 全部真实菜品估重 MAE | {w["mae_grams_all_true_foods_missing_as_zero"]:.2f} g | 漏掉的菜按 0 g 计 |','',
        '未预测到食物的图片按五项为零照常计入误差（第一食堂 7 张、第二食堂 2 张、中餐原始评估区 35 张）。官方掩膜给出了独立实例；营养表按图给出菜名及其克数。二者没有逐实例菜名的公开映射，所以前景和实例分割按空间位置评分，菜名和对应克数按一张图中各类别评分。固定取第一个多菜清理样本展示预测，无须挑选预测成功的餐图。','',
        '![中餐多菜实例](comparison/dfood_002629.png)','',
        '[原始逐菜输出](seg_weight/portions.jsonl) · [分割与估重的全项指标](seg_weight/metrics.json) · [数据对齐核查](seg_weight/alignment_audit.json)','',
        '## 复算','',
        '在本目录执行 python compare.py，可从各模型原始输出重新构建同图比较、各方法自有分母及逐图误差来源。comparison/predictions.csv 保留每张图的五个真值和预测；comparison/common_ids.json 保存各项比较的准确图号。',
        ''])
    occ=HERE/'joint_direct/scale_occlusion/batch24/metrics.json'
    if occ.is_file():
        o=json.loads(occ.read_text())
        def diag(k):
            v=o[k];return f'{v["mae"]["mass_g"]:.2f} g（逐克命中 {v["mass_exact"]}/{v["valid"]}）'
        summary.extend(['','## 同一张测试照片遮住秤面以后','',
            f'对 21 张此前盲审判为秤面可读的照片，仅改变一块图像区域，用同一联合 9B 复测。重量 MAE 分别为：原图 {diag("original")}，遮显示屏 {diag("screen")}，遮同面积背景 {diag("background")}。此干预检验这些照片的秤面线索，同尺寸批次下原图五项均逐字复现主评测。21 张都是单菜，真实重量 108–217 g；日常无秤餐图仍需另外采样验证。[逐图坐标与遮挡结果](joint_direct/scale_occlusion/batch24/metrics.json)',''])
    (HERE/'README.md').write_text('\n'.join(summary))
if __name__=="__main__":main()
