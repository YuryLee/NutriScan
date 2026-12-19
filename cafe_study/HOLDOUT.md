# NutriScan 新划分实验

这一组实验独立于旧的合并选轮结果。使用 [5,612 张图的清单](holdout_data/roster.csv)，按清单重建全部训练、验证、测试和配对验证数据。请为本轮使用单独的输出目录。

| 数据来源 | 训练 | 验证 | 测试 | 分组依据 |
|---|---:|---:|---:|---|
| 第一食堂 | 2,417 | 324 | 503 | 3,244 张与 Nutrition5k 官方俯拍名单取交集，在官方训练侧按采集日分组 |
| 第二食堂 | 0 | 0 | 228 | 只做跨食堂测试 |
| DFood-TJ | 1,449 | 214 | 477 | 71、10、10 位参与者，三组互斥 |
| 总计 | 3,866 | 538 | 1,208 | 训练侧之外的数据不参与参数更新和标准化 |

第一食堂的官方训练侧包含 2,741 张，503 张测试图对应原始 507 张官方俯拍测试图与当前图像范围的交集。训练和验证各含 69 天和 10 天，日期彼此互斥。官方测试侧可能与训练侧同日。中餐保留之前清洗的 477 张测试图。验证集从训练侧按组抽样，Python 的 random.Random(42) 分别对排序后的日期或参与者做 sample，组数均为 10。接受首个图数满足上表、验证侧的多项标注比例与原训练侧相差不超过 3 个百分点的划分，中餐还同时检查有秤屏标注的比例。完整划分以清单为准。

[完整报告](../NutriScan_deliverables/NutriScan-report.pdf) · [原始精度汇总表](holdout_results/) · [逐图工作簿](../NutriScan_deliverables/NutriScan-results.xlsx)

## 评价规则

- 15 个训练轮次，Adam，有效批量 32。所有联合训练组从通用预训练权重重新开始。ResNet-50 使用 ImageNet-1K V2 和新回归头。Qwen3.5-9B 使用新的语言 LoRA，D 组还更新完整视觉编码器和连接层。
- 主实验遮挡中餐的电子秤读数区域。按相同的百分比坐标将原生分辨率图片的对应区域填为 RGB (128, 128, 128)。能定位秤屏的图片数量依次为 993、148、476。其他图片保留原图，不能等同于在自然无秤环境中拍摄。
- 各训练组按自身验证集的 SD-NMAE 最小值选轮，平局取较早轮次。热量、重量、蛋白质、碳水、脂肪的 MAE 各自除以训练侧对应标签的总体标准差，再对五项取等权平均。联合训练两组验证分各占一半。单库只看第一食堂。原图训练用原图验证，遮挡训练用遮挡验证。测试时锁定权重，分别测中餐原图和遮挡图。
- 横向展示统一以联合训练侧的标准差为参考，三域分等权。单库的选轮分母只使用第一食堂训练标签。零样本指标按联合训练侧分母换算，不做训练或选轮。失败回答保留，分别按各自有效图及共同有效图统计。
- 实测深度只适用于第一、第二食堂。验证图 dish_1564159636 缺少有效深度，故深度实验及对应 RGB 比较使用完全相同的 323 张验证图。中餐的双图模型只运行空白深度压力测试，不能解释为实测 RGB-D 结果。
- 此前的探索性实验使用过部分测试图。本轮模型不继承旧餐食权重。旧公开权重与历史方法仅在可核实的交集子集列示，旧划分上的分数不参与选轮。

## 运行

使用 [原环境要求和数据准备](../RUNNING.md)。以下路径以仓库根目录为例。NUTRI_DATA 下需有 NutriScan_baseline 和 NutriScan_VLM，包含对应标注、图像、权重、密度表、three_domain_study/manifests、groups_verified.csv 和本地 Qwen 基座。保存完整中间权重占用较大，可把 NUTRI_SCRATCH 设为独立的临时文件目录，保留足够空间。

```bash
export NUTRI_DATA="$PWD" NUTRI_RUN="$PWD/validation_runs"
export NUTRI_SCRATCH="$NUTRI_RUN/scratch"
export PYTHONPATH="$PWD:$PWD/cafe_study:$NUTRI_DATA/NutriScan_VLM/ingredient_qwen35/runtime"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset NUTRI_MASK_STUDY
python cafe_study/holdout.py cafe_study/holdout_data/roster.csv
python cafe_study/holdout_cache.py rgb mask raw sensor
python cafe_study/holdout_eval.py prepare
python cafe_study/holdout_resnet.py r_mask r_raw r_rgb
python cafe_study/holdout_eval.py q_zero --batch 34
```

在不同 GPU 上可独立安排各组。下面的命令是串行顺序。评估脚本扫描已生成的权重，也可在另一张卡上同步运行。启动一次评估进程时指定一组模型。NUTRI_COMPACT_EMBEDDINGS=1 只缓存训练文本出现的冻结输入嵌入，保留全部输出词表。通过微批量和梯度累积调整显存占用，有效批量始终为 32。

```bash
export NUTRI_COMPACT_EMBEDDINGS=1
for m in q_mask q_raw q_a q_b q_c q_d q_depth q_items q_items_raw
do
    mask=0
    if [ "$m" = q_mask ] || [ "$m" = q_items ]; then mask=1; fi
    NUTRI_MASK_STUDY="$mask" python cafe_study/holdout_train.py "$m" --microbatch 8
    python cafe_study/holdout_eval.py "$m" --batch 28
done
python cafe_study/holdout_pair.py --batch 34
python cafe_study/holdout_tables.py
python cafe_study/holdout_verify.py "$NUTRI_RUN"
python cafe_study/holdout_book.py
python cafe_study/holdout_plot.py
python cafe_study/holdout_report.py
```

配置文件记录每组实际的微批量、梯度检查点和卡数。批大小、显卡和 CUDA 归约顺序可能影响数值。详细的原始回答、逐轮验证记录和已选模型的测试输出保存在 NUTRI_RUN/models，验证与测试分目录存储。holdout_tables.py 从逐图结果复算并校验所选轮次和指标，汇总至 NUTRI_RUN/summary。完整工作簿输出到 NUTRI_DATA/NutriScan_deliverables。

## 汇总与复核

- 复核只需要 Python 3.10 或更新版本的标准库。运行 `python cafe_study/holdout_verify.py "$NUTRI_RUN"` 校验划分哈希、选轮、遮挡状态、验证和测试图号、每个评测文件的五项 MAE 及主实验共同有效图上的综合分。
- 导出工作簿、训练曲线、实验报告分别使用 openpyxl、matplotlib 和 python-docx。转换 PDF 时请确保本机有完整的中文字体。报告脚本用于本次实验的结果说明，换一批权重或标签后需重新核对文中的定性结论。
- 逐食材诊断单独提供真实名称与克数查表，以及用真实总重校正估计克数的结果。上述两种诊断只评估误差来源，未用于模型选择和主实验排名。旧版试验的交集对照从已保存的 per_meal.csv 读取。
- 所选 ResNet 权重文件为 `models/r_*/best.pt`，Qwen 可训练部分的权重可通过 `python cafe_study/holdout_keep.py "$NUTRI_RUN/selected_weights" q_mask q_raw q_a q_b q_c q_d q_depth q_items q_items_raw` 归档。每个 Qwen 文件只包含该组实际更新的参数，加载时需使用相同的 Qwen3.5-9B 基座和模型配置。
