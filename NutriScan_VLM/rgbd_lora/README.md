# Qwen3.5-9B 双图 LoRA 的深度对照

两组使用同一个在 Nutrition5k 第一食堂 2,595 餐上完成两轮训练的整盘 RGB LoRA。随后各用原训练集追加一轮监督训练。第一张输入都是 RGB；第二张分别是该餐的真实传感器深度图和全黑图。每个适配器在测试时沿用各自的训练条件。固定双图提示、输入尺寸、视觉 token 数和参数量使两组可以直接配对比较。[双图提示与深度编码](../rgbd_qwen35/predict.py)

## 实测结果

两种条件均对 876 餐输出了完整五项数值。下表给出平均绝对误差，热量单位为 kcal，其他四项单位为 g。

| 测试集 | 训练和推理时的第二张图 | 热量 | 重量 | 蛋白质 | 碳水 | 脂肪 |
|---|---|---:|---:|---:|---:|---:|
| 第一食堂 · 648 餐 | 恒定黑图 | 57.14 | 34.45 | 4.82 | 4.85 | 4.40 |
| 第一食堂 · 648 餐 | 真实深度 | 56.69 | 34.10 | 4.88 | 4.82 | 4.33 |
| 第二食堂 · 228 餐 | 恒定黑图 | 82.09 | 35.80 | 6.61 | 8.72 | 5.98 |
| 第二食堂 · 228 餐 | 真实深度 | 83.11 | 35.66 | 6.46 | 8.76 | 6.01 |

加入深度后，热量 MAE 在第一食堂降低 0.45 kcal（按采集日配对的 95% 区间 −1.81 至 +1.04），在第二食堂增加 1.02 kcal（−0.84 至 +3.15）。两处区间均包含零。重量的点估计在两地分别降低 0.35 g 和 0.14 g，两处区间也均包含零。[完整精度、样本数和区间](metrics.json)

## 训练与评估

- 每张 RGB 和深度图各有 100 个视觉 token。编码使用 20–50 cm 的固定近亮远暗灰度范围，测量无效的像素为黑色。全黑对照的第二张图在每个样本上恒定。两组监督答案均为热量、重量、蛋白质、碳水和脂肪的单个 JSON，训练答案保留一位小数。监督范围为助手 JSON 和结束 token。
- 训练顺序由随机种子 42 固定；2,595 个餐号各使用一次，和两个测试清单的餐号互斥。更新已有的 43,278,336 个语言层 LoRA 参数，视觉编码器与基座冻结。训练使用 BF16、AdamW、权重衰减 0.01、峰值学习率 0.00005、5% 线性预热和余弦衰减。有效批量 16，微批量 4，最后一批 3 个样本，总计 163 步。两臂都使用最后一步权重。
- 测试采用相同的双图提示、贪心解码和 192 个新 token 上限。第一食堂 649 个测试对象中，餐号 `dish_1564159636` 的官方深度文件是 0 字节，所以两组均在余下 648 张上运行。第二食堂 228 张都有真实深度。评分使用两组都输出有效数字的相同餐号。按洛杉矶时区采集日做 10,000 次配对 bootstrap，区间针对测试日变动。训练只运行了这一组固定顺序。

## 复现

先准备基础模型、已有的 RGB LoRA、单餐深度图及三个清单。以下命令在仓库根目录运行。`OUT` 是本地生成的训练记录、权重和原始预测目录。训练后的适配器和图片仅保存在本地。若模型与清单在独立数据目录中，在命令中替换相应路径。

```bash
BASE=NutriScan_baseline
VLM=NutriScan_VLM
OUT="$VLM/rgbd_lora_runs"
for mode in blank measured; do
  python "$VLM/rgbd_lora/run.py" \
    --model "$VLM/ingredient_qwen35/base_model" \
    --adapter "$VLM/direct_qwen35/adapters/nutrition_lora" \
    --train "$BASE/manifests/author_train_candidate.csv" \
    --manifests "$VLM/three_domain_study/manifests" \
    --images "$BASE/data/nutrition5k_dataset/imagery/realsense_overhead" \
    --mode "$mode" --out "$OUT/$mode"
done
python "$VLM/rgbd_lora/score.py" \
  --manifests "$VLM/three_domain_study/manifests" \
  --runs "$OUT" --out "$VLM/rgbd_lora/metrics.json"
```

`metrics.json` 记录适配器指纹、监督 token 数、各条件有效率、五项 MAE 和逐项配对区间。本地运行目录保存训练顺序指纹、逐步损失，以及按餐号展开的两组预测和真值。
