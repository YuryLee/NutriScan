from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
def read(n):return json.loads((ROOT/n).read_text())
a=read('alignment_audit.json');m=read('metrics.json');cfg=read('config.json')
mt=m['spatial'];s=m['nutrition']
paragraph=f'''# Qwen3.5-9B 从食物区域估重量、查表算营养

在测试时提供一张 RGB 餐图。程序从同一张图预测食物区域、菜名、每份克数，再以作者公开中餐密度表计算五项营养。每一项的菜品 ID、克数、热量、营养素和对应掩膜编号都在 [portions.jsonl](portions.jsonl) 中。对齐用的 112 × 112 图像保留整图并补边。所有掩膜的非零值对应逐项记录中的 mask_id。

## 训练数据与空间证据

DFoodTJ-Seg 发布 3,932 张分割图和同编号掩膜。作者生成程序依次给每道形状赋整数编号；一个掩膜内相同整数代表同一实例。掩膜整数的菜名没有随该文件提供。我们用附宽高的 EXIF 正向 RGB 像素 SHA-256 匹配 DFoodTJ-F-Nutr 图片，在两份数据之间有 {a["food_photos_with_pixel_match"]} 个营养图号和 {a["matched_seg_files"]} 个分割图号存在完全相同像素。官方最后 656 个营养图号中有 {a["raw_656_with_pixel_match"]} 个精确像素匹配。由此仅用训练侧 {a["patient_safe_train_with_masks"]} 张清理代表图和可核验的作者掩膜建立配对，避免凭两个压缩包中的同名编号猜测对应关系。[数据对齐审计](alignment_audit.json) · [项目营养数据来源](../../chinese_external/DATA.md)

从营养训练侧对有掩膜的参与者按固定哈希顺序选择 {a["holdout_participants"]} 人作为空间评估。他们的全部图片均从两种训练损失中移除。其余 {a["weight_train_after_seg_holdout"]} 张用于监督逐菜类别与真实克数，其中 {a["mask_train"]} 张有真实实例掩膜。另留的 {a["mask_holdout"]} 张只做分割评估。中餐营养评测使用不同的官方后段人群，三域营养测试图均未参与此模型训练。[训练及留出清单](split.json)

## 模型和评分

完整运行 Qwen3.5-9B 的视觉编码器与所有语言层。448 × 448 图像产生 28 × 28 个合并前视觉 token 和 14 × 14 个带最终语言上下文的图像 token。在固定随机投影前分别做逐 token 层归一化。基础模型冻结，任务适配通过 {cfg["trainable_parameters"]:,} 个可学习参数的区域解码头完成。解码器使用 12 个候选区域、两层交叉注意力、像素掩膜和前景置信度。估重模块读取区域的掩膜加权特征、面积与质心。模型预测食物数量、每区食物 ID、相对该菜训练中位克数的对数偏移。区域互斥栅格经概率阈值 0.5 得到；无预测像素的区域不计入总量。本实验采用任务头微调；Qwen 基础权重没有更新。

空间损失将预测掩膜与当图的真实实例掩膜作匈牙利匹配，结合 BCE、Dice 和目标存在损失。营养训练的另一项匈牙利匹配基于整图食物 ID、克数集合；多个空间实例与某一菜名之间没有强制套用原表顺序。外部每克热量与三项营养密度来自 DFoodTJ-Nutr V3 的 351 行 density.xlsx；每项营养等于模型预测克数乘以该项对应密度。模型输入不含菜名、称重和营养记录。训练固定 30 轮，未用这三个营养测试集或空间留出集选轮次。[头部权重](head.pt) · [参数](config.json) · [作者密度表发布页](https://doi.org/10.57760/sciencedb.28012)

| 评测范围 | 图数 | 热量 MAE（kcal） | 重量 MAE（g） | 蛋白质 MAE（g） | 碳水 MAE（g） | 脂肪 MAE（g） |
|---|---:|---:|---:|---:|---:|---:|
'''
for n,label in [('cafe1','第一食堂'),('cafe2','第二食堂'),('dfood_clean','中餐作者评估区清理后'),('dfood_raw','中餐作者评估区全部原图')]:
 r=s[n];met=r['mae'];paragraph+='| '+label+' | '+str(r['n'])+' | '+' | '.join(f'{met[k]:.2f}' for k in ('calories','mass','protein','carb','fat'))+' |\n'
w=s['dfood_clean']['food_id_and_mass']
paragraph+=f'''
空间留出集的整体前景像素 IoU 为 {mt["micro_fg_iou"]:.3f}，Dice 为 {mt["micro_fg_dice"]:.3f}。按每图实例 IoU 最大和配对并对漏检、多检计零，实例 IoU 为 {mt["matched_instance_iou"]:.3f}。以 IoU ≥ 0.5 判定配对命中，实例精确率为 {mt["instance_precision_at_iou50"]:.1%}，召回率为 {mt["instance_recall_at_iou50"]:.1%}。空间指标来自 {mt["n_images"]} 张拥有官方掩膜的独立参与者图，原始营养评估区 656 张上没有精确匹配的真掩膜。这些指标没有给实例赋予真实菜名。[逐图空间指标](segmentation_per_image.csv) · [分割实例图](segmentation_examples.jpg)

在 DFood 清理评估区的 477 张图上，按作者食物 ID 合并同一道菜，名称精确率 {w["precision"]:.1%}，召回率 {w["recall"]:.1%}。命中名称的 {w["exact_id_hits"]} 项克数 MAE 为 {w["mae_grams_correctly_named"]:.2f} g。以全部 {w["true_items"]} 个真实食物项为分母，漏识别的真实食物计预测 0 g，MAE 为 {w["mae_grams_all_true_foods_missing_as_zero"]:.2f} g。整餐五项 MAE 则包含全部已预测的条目和漏项，分母为相应测试集全部图数。跨食堂预测仍沿用中餐训练学到的菜品词表及中餐密度表。[营养与空间指标](metrics.json) · [三个域逐图预测](predictions.csv)

## 复算

在项目内本目录运行。环境使用 PyTorch、Transformers 5.3、SciPy、Pillow、NumPy 和 openpyxl。
1. 运行 python fetch_seg.py，将 2.71 GB 的官方分割包下载至 /tmp/nutri_seg_v3 并核验 MD5；从 DFood-TJ v3 下载 DFoodTJ-Nutr.zip 并放入本实验目录。
2. 运行 python data.py，按已经冻结的三域训练清单生成监督与留出。完整模型权重沿用 ../../ingredient_qwen35/base_model。
3. 将 PYTHONPATH 指向 ../../ingredient_qwen35/runtime。给两个独立 GPU 各执行一次 python features.py --rank 0 和 python features.py --rank 1，分别缓存冻结的 Qwen 完整前向表征。在单卡使用 --workers 1 --rank 0。
4. 依次运行 python fit.py、python score.py、python visualize.py、python report.py。已有头部权重和缓存时可直接从 score.py 开始。
'''
(ROOT/'README.md').write_text(paragraph)
