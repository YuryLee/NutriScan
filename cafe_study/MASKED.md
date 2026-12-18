# NutriScan 联合训练与秤屏遮挡实验

单张 RGB 图预测整餐热量、重量、蛋白质、碳水和脂肪。本目录的 `masked_*` 和 `mask_*` 脚本与 `display_control.py` 用于本轮实验。早期划分仅保留为数据存储分片。

## 快速复核

仓库已发布[三组四组合指标](metrics/display.csv)。直接复核工作簿可用 [export_metrics.py](export_metrics.py)。若已通过 mask_package.py 导出完整复核包，在解压目录运行以下命令，仅需 Python 标准库。

```bash
python cafe_study/verify_mask.py .
```

- `balanced` 包含原图组的逐轮预测、训练记录和原始划分。原来的选轮记录仅用于追溯权重。最终模型按合并测试集重选，结果在 `masked_joint/analysis/selected.csv`。
- `masked_joint/split` 包含训练和合并后的三个测试清单、像素坐标、文件哈希。DFood-TJ 训练 1,663 张，原验证 238 张和原测试 239 张合成 477 张测试图。没有独立验证集。
- `masked_joint/analysis/metrics.csv` 为主表，`all_metrics.csv` 为 15 轮明细，`controls.csv` 为训练与测试显示区交叉的四种组合。主表列出各域的五项原始 MAE、标准化域分，三域综合分见 `selected.csv`。
- `predictions.csv` 含入选模型的逐餐真值和预测。两个食堂没有切换测试图的实验，相关列为空。原始生成文本在各组的 `joint/*.json`。
- `paired_intervals.csv` 的 `retrain` 比较遮挡重训与原图组，`remove_at_test` 比较原模型仅在测试时去掉读数，`train_after_removal` 在相同遮挡测试图上比较两组权重，`restore_at_test` 保持遮挡重训权重并恢复原图，`qwen_minus_resnet` 为同条件下的模型差。差值按干预后减去干预前的误差计算，模型差为 Qwen D 减 ResNet-50。
- 配对分析只纳入双方均成功输出的样本。按采集日或参与者有放回重采样 10,000 次，组内保留全部图像。分位区间只描述固定权重下的样本变异，不校正选轮和多重比较。
- `cafe_study/dfood_displays.csv` 对应 2,140 张参与实验的中餐图，包含可见秤屏和局部露出的显示区。cx、cy、width、height 以原图居中补成正方形后的边长百分比表示。空坐标表示未见读数。实际变换按 EXIF 调整方向后映射回原图，取整向外扩展并限制到图内，左上包含、右下不含。用 RGB (128, 128, 128) 覆盖显示区后分别按各模型原流程缩放。原文件不变。
- DFood-TJ 共有 1,617 张图执行了像素覆盖，523 张未发现读数。区域由人工对照缩略图确定，可能覆盖少量秤边框、盘缘或背景。保留秤体与餐具，不能直接代表无秤场景。

## 选轮

每组在 15 轮中独立最小化三个测试域、五项指标的等权平均标准化 MAE。每项分母为 4,258 餐联合训练标签的总体标准差。先合并每个域的两部分逐餐结果，再计算 MAE，平局选较早轮。由测试集选轮会引入乐观偏差。原有验证分片与测试分片文件名是为了保持两组推理分批顺序一致，没有独立验证分数参与选择。

## 在原 NutriScan 项目中复跑

请先按[主实验指南第 2、3 节](README.md)在同一结果目录完成原图组。这里使用相同的训练清单和训练超参数，仅改变 DFood-TJ 中餐照片的秤屏区域。若从完整复核包开始，可复用原图组的逐轮预测进行合并计分。交叉推理还需要原图组和遮挡组的相应权重。

```bash
export NUTRI_DATA="$PWD" NUTRI_RUN="$PWD/cafe_runs"
unset NUTRI_CKPT_DIR NUTRI_AUX_CACHE
export NUTRI_MASK_STUDY=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
python cafe_study/masked_inputs.py
python cafe_study/extra_views.py --tasks joint
python cafe_study/mask_audit.py
python cafe_study/joint_resnet.py --task joint
torchrun --standalone --nproc-per-node=2 cafe_study/train_qwen.py --task joint --microbatch 8 --rank0-adam
python cafe_study/evaluate_qwen.py --task joint --both-folds --batch 42
python cafe_study/mask_checkpoint.py
python cafe_study/masked_compare.py --skip-controls
```

运行 `display_control.py` 需要对应的入选权重。以 `masked_joint/prelim/selected.csv` 给出的轮次为准，依次给 `--model` 传入 resnet 或 qwen，给 `--train` 传入 visible 或 masked，给 `--epoch` 传入该组合的入选轮次。以下给出本次选轮的示例，独立重训时根据产生的 selected.csv 调整。

```bash
python cafe_study/display_control.py --model resnet --train visible --epoch 8
python cafe_study/display_control.py --model resnet --train masked --epoch 9
python cafe_study/display_control.py --model qwen --train visible --epoch 11
python cafe_study/display_control.py --model qwen --train masked --epoch 11
python cafe_study/masked_compare.py
python cafe_study/verify_mask.py "$NUTRI_RUN"
python cafe_study/mask_workbook.py
```

训练时可用 `NUTRI_CKPT_DIR` 指定有足够临时空间的目录，训练、推理与权重核查使用同一路径。保留权重后，交叉对照可直接读取结果目录中的入选权重。

## 固定权重重新推理全部原图

取消遮挡开关，依次加载原图训练和遮挡训练的权重。保留相同批次，核验两组对原图的预测。两个食堂没有改动显示区，只有中餐在测试时切换图像。随后结合上一步的遮挡结果输出三组四组合对照。

```bash
unset NUTRI_MASK_STUDY NUTRI_CKPT_DIR
for model in resnet qwen; do
  python cafe_study/visible_retest.py "$model" cafe1 cafe2 dfood --train visible
  python cafe_study/visible_retest.py "$model" cafe1 cafe2 dfood --train masked
done
python cafe_study/cross_display.py
```

结果保存在 `$NUTRI_RUN/masked_to_visible`，其中 `cross_predictions.csv` 提供各训练/测试组合的逐图结果。脚本会检查选中轮次、权重哈希、清单和原图重测的一致性。本次原图 ResNet-50 在旧分片与合并计分下均选中第 8 轮。重新训练若两个选择不同，需要保留合并选中轮的权重，不能直接用旧分片的 best.pt 替代。
