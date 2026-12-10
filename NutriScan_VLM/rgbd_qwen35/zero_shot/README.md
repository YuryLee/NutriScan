# Qwen3.5-9B 零样本 RGB-D 实验

使用原始 Qwen3.5-9B，基座和解码参数与既有整盘零样本实验一致。模型在这次实验中不加载 LoRA，不进行训练。RGB 参照复用同一基座保存的单图输出来评分，新推理分别在同一餐图后插入全黑图或该餐的 RealSense 实测深度图。双图两组使用相同的深度说明、图像位置和 200 个视觉 token。真实深度由原始 16 位测距按固定的 20–50 cm 刻度线性映射为亮到暗的灰度，缺测像素填黑。[深度预处理与双图协议](../README.md)

两组新增推理均使用 A100、BF16、SDPA、贪心解码和 192 个最大新 token。归档的 RGB 单图参考来自单独运行，第一食堂为 A800、第二食堂为 A100；两组双图对照固定了硬件和文本。评分核对三个条件的基座配置与权重索引指纹，并检查适配器为空。

第一食堂有 648 份有效配对（649 个原测试餐中的一个官方深度对象为零字节），第二食堂有 228 份。评分先按原五字段 JSON 协议检查各组的有效预测，再在三组均有效的餐上计算 MAE。期望热量单位为 kcal，重量和三种营养素为 g。与 RGB 训练的 LoRA 比较时进一步取六个条件共同有效的餐。配对区间按当地采集日整体重采样 10,000 次，差值定义为实测深度的 MAE 减去对照的 MAE。

## 结果

| 测试集 | 零样本输入 | 有效 / 尝试 | 共同评分 | 热量 MAE | 重量 MAE | 蛋白质 MAE | 碳水 MAE | 脂肪 MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 第一食堂 | RGB | 645 / 648 | 645 | 99.16 | 69.66 | 8.68 | 11.02 | 6.88 |
| 第一食堂 | RGB + 恒定图 | 648 / 648 | 645 | 111.59 | 72.06 | 8.08 | 13.84 | 7.50 |
| 第一食堂 | RGB + 实测深度 | 648 / 648 | 645 | 111.65 | 70.36 | 8.09 | 13.16 | 7.54 |
| 第二食堂 | RGB | 226 / 228 | 226 | 108.79 | 68.93 | 7.36 | 15.73 | 6.83 |
| 第二食堂 | RGB + 恒定图 | 228 / 228 | 226 | 144.67 | 97.54 | 7.38 | 20.81 | 8.77 |
| 第二食堂 | RGB + 实测深度 | 228 / 228 | 226 | 144.12 | 92.19 | 7.44 | 19.63 | 8.81 |

真实深度双图相对原单 RGB 的热量 MAE 在第一食堂增大 12.49 kcal（95% 区间 6.42 至 18.90），第二食堂增大 35.33 kcal（25.48 至 44.62）。固定双图提示、将恒定图像换为真实深度后，热量差分别为 +0.06 kcal（−2.29 至 2.73）和 −0.55 kcal（−3.72 至 2.57）。第二食堂的真实深度比恒定图降低重量 MAE 5.35 g（差值区间 −7.64 至 −3.32 g）；单 RGB 的重量 MAE 仍最低。

只有历史 RGB 发生五字段解析失败（第一食堂 3 张、第二食堂 2 张）。两组新增推理共 1,752 个回答，全部正常结束并可解析。与仅用 Nutrition5k RGB 训练的 LoRA 在同样的 645 / 226 张图上比较，LoRA 的纯 RGB 热量 MAE 分别为 60.16 / 84.58 kcal，加实测深度后的热量 MAE 为 64.92 / 86.85 kcal。[五项指标](metrics.csv) · [按采集日配对的置信区间](paired_effects.csv) · [六条件相同图片的指标](weights_comparison.csv)

## 复现

准备数据、基础权重和历史 RGB 输出的方法见[上级运行说明](../README.md)。从仓库根目录执行下列命令。已有 LoRA 逐餐评分文件时，可用最后一条命令生成相同样本上的六条件指标。

```bash
V=NutriScan_VLM
D="$V/rgbd_qwen35"
M="$V/three_domain_study/manifests"
R=local-runs/zero-shot-rgbd

CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 "$D/predict.py" \
  --zero-shot --model "$V/ingredient_qwen35/base_model" --manifests "$M" \
  --images NutriScan_baseline/data/nutrition5k_dataset/imagery/realsense_overhead \
  --batch-size 24 --out "$R"

python "$D/score.py" --manifests "$M" --run "$R" \
  --rgb-cafe1 "$V/direct_qwen35/results/direct_zeroshot_raw.jsonl" \
  --rgb-cafe2 "$V/external_holdout/direct9b_zero/raw.jsonl" --summary "$R/summary"

python "$D/zero_shot/compare_weights.py" --base "$R/per_meal.csv" \
  --lora local-runs/qwen-rgbd/per_meal.csv --out "$R/summary/weights_comparison.csv"
```
