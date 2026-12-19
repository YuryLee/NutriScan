# 历史实验 · 合并选轮的两库联合训练

> 当前实验采用独立验证集选轮，见[复现说明](HOLDOUT.md)和[现版报告](../REPORT.md)。以下命令和[旧版指标](metrics/)对应 [showcase-v2](https://github.com/YuryLee/NutriScan/releases/tag/showcase-v2)。

所有命令从仓库根目录运行。只查看汇总可直接读 CSV。第 1 节可以在没有图片、GPU 和模型的电脑上运行。第 2 节以后用于重新训练，需要数据集和相应硬件。

## 1　复核已发布结果

```bash
python -m pip install openpyxl
python cafe_study/export_metrics.py
python cafe_study/predict_items.py --run cafe_study/metrics --items '{"杂粮饭":236}'
```

第一条 Python 脚本读取工作簿，核对 1,354 张测试图的编号和数量，从模型回答重建查表结果，再按逐图预测复算两组联合模型、零样本及查表模型的五项 MAE、SD-NMAE 和 27 行同图对照。最后逐表比对 11 份 CSV。其余历史基线、遮挡和消融只核对工作簿与 CSV 的一致性。要从工作簿重新导出 CSV，可给脚本传 `--write`。第二条脚本只用标准库，直接试算每种食物和整餐的营养值。

| 内容 | 入口 |
|---|---|
| 全部原图结果、同图对照、配对不确定性 | [各自有效](metrics/overall.csv) · [共同有效](metrics/matched.csv) · [分组重抽样](metrics/paired.csv) |
| 原图训练过程和遮挡交叉实验 | [15 轮轨迹](metrics/epochs.csv) · [训练和测试秤屏四组合](metrics/display.csv) |
| 拓展实验 | [食物与克数](metrics/foods.csv) · [逐轮结果](metrics/lookup_epochs.csv) · [单项与多项](metrics/meal_size.csv) · [测试遮挡](metrics/lookup_display.csv) |
| 单库与深度、不同微调范围、公开对照 | [子集消融](metrics/ablations.csv) · [早期基线](metrics/earlier_methods.csv) |

### 同步展示页

运行 `python cafe_study/site_data.py` 从本版工作簿生成网页数据与指标 CSV。发布前运行 `python cafe_study/site_data.py --check` 检查是否同步。主实验和作者参照使用各自的有效图，拓展实验使用共同有效图，分别对应表 7 和表 11。样例与猜热量使用“逐图预测”，估重明细使用“逐项贡献”。秤屏分析的单张示例来自交叉推理记录，整体误差来自“秤屏四组合”。深度对照使用表 16 的单库子集。

## 2　准备数据与训练环境

按[环境与权重、生成数据清单](../RUNNING.md)准备 Nutrition5k、DFood-TJ、固定版本 Qwen3.5-9B 和依赖。训练 ResNet-50 用 torchvision 的 ImageNet-1K V2 初始化。仅复跑联合训练不需要发布的餐食回归权重。使用 Python 3.10、PyTorch 2.10.0 和 Transformers 5.3.0，训练 Qwen 需要支持 BF16 的 CUDA 设备。每个 D 组单轮可训练参数检查点约 1.86 GiB，请预留 15 轮文件、恢复状态、像素缓存与基座空间。

```bash
export NUTRI_DATA="$PWD" NUTRI_RUN="$PWD/cafe_runs"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset NUTRI_MASK_STUDY NUTRI_CKPT_DIR NUTRI_AUX_CACHE
mkdir -p "$NUTRI_RUN"
python NutriScan_baseline/rgbd/fetch_depth.py --data-root NutriScan_baseline/data/nutrition5k_dataset --index "$NUTRI_RUN/depth_index.json"
python cafe_study/extensions.py --fixed-d
python cafe_study/audit.py --only images
```

`extensions.py` 核对原图、深度文件和 DFood-TJ 参与者信息。划分脚本同时生成 RGB-D 的配对清单，所以此处会检查深度，主实验仅输入 RGB。`balanced/split` 保存历史的六个留出分片，用于固定推理批次。`masked_inputs.py` 在 `masked_joint/split` 生成合并后的三个测试清单，原图组和遮挡组都用它们。

## 3　主实验 · 固定 D 策略，直接预测整餐

```bash
python cafe_study/joint_resnet.py --task joint
python cafe_study/vision.py --pixels
python cafe_study/extra_views.py --tasks joint
torchrun --standalone --nproc-per-node=2 cafe_study/train_qwen.py --task joint --microbatch 8 --rank0-adam
python cafe_study/evaluate_qwen.py --task joint --both-folds --batch 42
python cafe_study/masked_compare.py --visible-only
```

本段用于新的结果目录，直接指定已选出的 D 策略。若要从头比较 A、B、C、D 及 RGB-D，请改走[分组消融与原图训练](BALANCED.md)的完整流程，保留其生成的 `strategy.json`。两种路径都需保留各轮预测。最后一条命令根据原图组的逐轮输出独立完成合并选轮，结果在 `visible_joint`。训练脚本会跳过已有结束标志的任务，独立重训请使用新的 `NUTRI_RUN`。

## 4　合并选轮、遮挡与拓展实验

- [合并评测和遮挡实验](MASKED.md)说明如何按照同一份 4,258 张训练图重新训练遮挡组，重算原图组分数，执行四种训练/测试组合。单独存储的旧分片结果不直接取平均。先合并图像，再计算 Café 1 的 649 张、Café 2 的 228 张和 DFood-TJ 的 477 张上的各项误差。
- 对每个来源分别计算五项 MAE 与对应训练集总体标准差的比值，取平均，最后对三个来源等权平均。选分数最低的一轮，平局取早。**合并测试集参与选轮，分数用于探索性比较。** 本次原图 ResNet-50 取第 8 轮，Qwen D 取第 11 轮。单库消融和深度实验仅用两个食堂选轮。
- [逐食物估重与查表](ITEMS.md)可复用本版工作簿中的直接法作为参照，单独重跑拓展实验。公开仓库提供代码、汇总指标、坐标标注与密度表。原图、完整权重与训练缓存由运行环境提供。
