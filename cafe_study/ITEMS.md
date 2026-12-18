# 拓展实验 · Qwen D 逐食物估重与营养查表

[报告第 5.3 节](../NutriScan_deliverables/NutriScan-report.pdf#page=12) · [同图结果](metrics/matched.csv) · [完整训练配置和提示词](metrics/config.json) · [选轮记录](metrics/selected.json) · [视觉层更新核查](metrics/weight_audit.json)

本实验保持联合训练的 4,258 张原始 RGB 图、D 组可训练范围及 15 轮预算，用食物名和可食重量替换整餐五项监督。该模型从通用 Qwen3.5-9B 基座独立微调。输入不包含菜名、标准重量、菜单或食物框。模型生成从重到轻的 JSON 清单，营养计算由程序完成。

## 1　试算与检查

```bash
python cafe_study/predict_items.py --run cafe_study/metrics --items '{"杂粮饭":236}'
```

该命令无需 GPU。236 g 杂粮饭对应 277.30 kcal、蛋白质 7.5992 g、碳水 71.744 g 和脂肪 1.6756 g。在[工作簿](../NutriScan_deliverables/NutriScan-results.xlsx)的“改克数试算”页也可以手动改动单项重量。

1. 先按 Unicode NFKC、大小写及空白规则规范名称。重复名称的克数相加，拒绝负值、非有限值和不能解析的回答。
2. 按规范名称查询[每克营养表](metrics/densities.json)。表中有 Nutrition5k 的 555 项和 DFood-TJ 的 351 项，数据来自两库的食材元数据和菜品密度表。来源与下载见[数据准备](../RUNNING.md)。
3. 各项热量、蛋白质、碳水和脂肪分别由克数乘以每克密度，整餐值取和。失配名称保留克数，并按联合训练集的营养总量与总重量之比回退，输出 `used_train_mean=true`。不按测试集拟合密度或按图号纠正预测。

## 2　准备与微调

先完成[实验指南第 2 节](README.md)，生成划分和固定 D 策略。额外准备 DFood-TJ 的 `DFoodTJ-Nutr.zip` 和 `DFoodTJ-F-Nutr.zip`，位置见[运行说明](../RUNNING.md)。`--items-only` 会跳过分割任务。以下命令可在没有联合直接法权重和遮挡模型的情况下独立运行。

```bash
export NUTRI_DATA="$PWD" NUTRI_RUN="$PWD/cafe_runs"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset NUTRI_MASK_STUDY NUTRI_AUX_CACHE
export NUTRI_CKPT_DIR="$NUTRI_RUN/checkpoints"
python NutriScan_VLM/three_domain_study/seg_weight/data.py --items-only
NUTRI_MASK_STUDY=1 python cafe_study/masked_inputs.py
python cafe_study/vision.py --pixels
python cafe_study/extra_views.py --tasks joint
python cafe_study/items_protocol.py --cache
torchrun --standalone --nproc-per-node=3 cafe_study/train_qwen.py --task joint --items --microbatch 11
```

`masked_inputs.py` 只在该条命令中启用遮挡设置，以创建统一的合并测试清单和坐标记录。后续训练和主评测都读取原图。已有两套正确的像素缓存时可跳过 `vision.py` 和 `extra_views.py`。训练采用三卡、有效批量 32。语言 LoRA 学习率为 1e-4、连接层为 1e-5、视觉编码器为 2e-6。指令要求同名合并，克数精确到 0.1 g。

## 3　评测与选轮

```bash
python cafe_study/eval_items.py --shard 0 --batch 60
python cafe_study/eval_items.py --shard 1 --batch 60
python cafe_study/score_items.py --reference-workbook NutriScan_deliverables/NutriScan-results.xlsx
python cafe_study/keep_items.py
NUTRI_MASK_STUDY=1 python cafe_study/check_items_mask.py
```

- 两个推理分片互斥，合计 1,354 张。每轮先按三个测试集等权计算 SD-NMAE，各集无效率均不超过 5% 的轮次入围，取分数最低轮。测试集参加选择，误差可能偏乐观。
- `--reference-workbook` 在选轮后按图号和五项真值校验工作簿中的直接法，仅用于配对分析。若已跑完[交叉推理](MASKED.md)，可省略参数，使用本次生成的 `masked_to_visible/cross_predictions.csv`。
- `keep_items.py` 核对权重并将选中轮和末轮复制到 `$NUTRI_RUN/joint_items`。最后一条命令使用选中轮，固定权重、只遮挡测试图，结果写入 `eval/masked_check.json`。
- `eval/metrics.csv` 为逐轮分项指标，`eval/per_meal.csv` 保存原始生成、标注、查表和直接法总量，`eval/paired.csv` 为按采集日或参与者重抽样的同图差异。名称 F1 使用精确匹配，克数 MAE 仅统计名称命中项。

## 4　新照片推理

```bash
python cafe_study/predict_items.py --run "$NUTRI_RUN/joint_items" --image path/to/meal.jpg
```

运行时需本地基座、选中轮检查点、`config.json`、`selected.json` 与 `densities.json`。本版发布了后三个文件，模型参数需按上面的流程生成。单图和批量推理可能因 BF16 运算顺序不同而生成不同文本。网页中的 YOLOv8 区域分配和早期分割监督方案属于独立实验。
