# DFood-TJ 估计相对深度的 LoRA 对照

这个实验检验同一张中餐 RGB 照片经过单目深度模型处理后，提供第二张图能否改善 Qwen3.5-9B 的餐食营养估算。两组从同一个 Nutrition5k 与 DFood-TJ 联合训练的 RGB LoRA 出发，在同样 1,663 张中餐图上再训练一轮。第一张图为 RGB，第二张分别为估计的相对深度或恒定黑图。适配器在训练和测试时使用同一类型的第二张图。DFood-TJ 这个营养数据包没有传感器距离；第二视图由第一张照片生成，单图亮暗只表示远近先后。[推理与深度编码](../rgbd_chinese/inference.py) · [深度图生成](../rgbd_chinese/make_depth.py)

## 结果

原始评估区全部 656 张两组均有有效输出，去重的 477 张直接从同批预测中选取。下表给出平均绝对误差，热量为 kcal，另四项为 g。

| 评估图片 | 第二视图 | 热量 | 重量 | 蛋白质 | 碳水 | 脂肪 |
|---|---|---:|---:|---:|---:|---:|
| 原始 656 | 恒定黑图 | 47.21 | 8.87 | 2.49 | 3.41 | 4.17 |
| 原始 656 | 估计相对深度 | 47.28 | 9.15 | 2.46 | 3.37 | 4.19 |
| 去重 477 | 恒定黑图 | 43.45 | 7.17 | 2.29 | 2.81 | 3.81 |
| 去重 477 | 估计相对深度 | 43.87 | 7.54 | 2.28 | 2.90 | 3.86 |

加入估计相对深度后，原始评估区的热量 MAE 变化为 +0.08 kcal（按参与者配对的 95% 区间 −0.91 至 +1.25），去重子集为 +0.42 kcal（−0.58 至 +1.58）。两个区间均含零。两者都覆盖相同的 10 名评估参与者，去重后的结果属于子集分析。[完整精度和区间](metrics.json)

## 划分和评测

1,663 张训练照片来自原始前 2,624 个编号的去重样本，并排除了评估参与者及对应重复像素。原始评估区有 656 张图，其中 477 张组成去重子集。评分程序用作者工作簿和像素指纹复核训练与测试的参与者、餐图编号、像素均无交集。深度模型、LoRA 训练及推理只读取餐图；工作簿中的参与者编号仅在本地用于划分复核和误差区间，不会输入模型。

每个适配器使用随机种子 42，以相同顺序将全部训练餐各使用一次。每张输入图 100 个视觉 token；两图共 200 个。监督目标是单个 JSON 的五个整餐数值，保留一位小数，仅助手答案和结束 token 参与损失。冻结基座和视觉编码器，更新原有 43,278,336 个语言层 LoRA 参数。AdamW 使用 5% 线性预热与余弦衰减、峰值学习率 0.00005、权重衰减 0.01、梯度裁剪 1.0。有效批大小 16，微批 4，最后一批 15 个样本，一轮共 104 步。两组均取最后一步权重。

推理关闭思考、使用贪心解码、最多生成 192 个新 token。每张原始测试图只对每个条件生成一次，去重子集从原评估输出中按编号选取。按两组都产生有效五项数值的餐图计算 MAE，并按参与者成组、保持每图等权地进行 10,000 次配对 bootstrap。区间表示测试参与者变动；训练使用一个固定种子。

## 运行

先按 DFood-TJ 数据准备流程生成清单，并从已有训练得到两库联合 RGB LoRA。按深度实验生成训练和测试各图的相对深度 PNG。以下命令从仓库根目录运行，图片路径来自本机生成的清单。

```bash
V=NutriScan_VLM
M="$V/three_domain_study/manifests"
OUT="$V/rgbd_chinese_lora_runs"
for mode in blank relative; do
  python "$V/rgbd_chinese_lora/run.py" \
    --model "$V/ingredient_qwen35/base_model" \
    --adapter "$V/three_domain_study/joint_direct/adapter" \
    --manifests "$M" --depth "$V/rgbd_chinese_runs/depth" \
    --mode "$mode" --out "$OUT/$mode"
done
python "$V/rgbd_chinese_lora/score.py" \
  --runs "$OUT" --manifests "$M" \
  --depth-config "$V/rgbd_chinese_runs/depth/depth_config.json" \
  --source "$V/chinese_external/source/DFoodTJ-F-Nutr.zip" \
  --fingerprints "$V/chinese_external/image_fingerprints.csv" \
  --out "$V/rgbd_chinese_lora/metrics.json"
```

本地运行目录保存两组适配器、训练步日志、原始回答和逐图误差来源。
