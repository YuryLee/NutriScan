# Qwen3.5-9B 整盘 LoRA 的深度输入实验

本实验沿用只在 Nutrition5k 第一食堂训练的整盘 LoRA，在两食堂的相同测试餐上比较三种输入。模型权重在评测期间冻结。

| 条件 | 输入 |
|---|---|
| RGB | 一张餐图，沿用原单图指令和该适配器的已保存输出 |
| RGB + 恒定图 | 餐图加全黑图。第二张图的尺寸、视觉 token 数和深度说明与实测深度组相同 |
| RGB + 实测深度 | 餐图加同一餐号的 RealSense 原始深度图，使用相同的双图指令 |

原始 16 位图的 10,000 个单位对应 1 米。所有餐采用相同距离刻度，20 cm 及以内编码为灰度 255，50 cm 及以外编码为 1，中间线性映射，传感器缺测编码为 0。第二张图传给常规 Qwen 视觉处理器时将灰度复制为三个通道。每张输入图先等比补边为 336 × 336，再由处理器生成 100 个视觉 token。深度实测和恒定图条件只改变第二张图的像素。第一食堂 649 个测试餐号中，dish_1564159636 的官方深度对象为零字节，三组统一排除，实际配对 648 餐；第二食堂全部 228 餐可配对。数据与深度编码可对照[官方数据说明](https://github.com/google-research-datasets/Nutrition5k)。

模型生成热量、总重、蛋白质、碳水化合物和脂肪的 JSON。沿用原解析器；三条件主表只含三者都可解析的图，并同时给出各条件自己的有效数。差值定义为实测深度 MAE 减去对照 MAE。区间采用按同一食堂当地采集日成组的 10,000 次配对 bootstrap，每次对抽到日期包含的所有餐一起重采样，最后按餐数算 MAE。

## 结果

热量用 kcal，其余四项用 g。每一格为等权逐餐 MAE，越低越好。两组新推理的全部 1,752 个回答均正常结束并解析出五项数值，历史 RGB 结果在这些餐上也全部可解析。

| 测试集 | 输入 | 张数 | 热量 | 重量 | 蛋白质 | 碳水 | 脂肪 |
|---|---|---:|---:|---:|---:|---:|---:|
| 第一食堂 | RGB | 648 | 60.55 | 36.40 | 5.25 | 5.19 | 4.55 |
| 第一食堂 | RGB + 恒定图 | 648 | 63.75 | 42.84 | 5.29 | 5.40 | 4.77 |
| 第一食堂 | RGB + 实测深度 | 648 | 65.23 | 45.21 | 5.34 | 5.45 | 4.86 |
| 第二食堂 | RGB | 228 | 84.80 | 36.75 | 6.48 | 8.83 | 6.07 |
| 第二食堂 | RGB + 恒定图 | 228 | 86.96 | 39.58 | 6.79 | 8.97 | 6.14 |
| 第二食堂 | RGB + 实测深度 | 228 | 86.92 | 41.06 | 6.68 | 8.84 | 6.31 |

对这份仅用 RGB 训练的 LoRA，推理时额外加入实测深度图后，两食堂的热量和重量 MAE 都增大。第一食堂热量比历史 RGB 高 4.69 kcal（按 80 个采集日的配对 95% 区间 2.88 至 6.60），第二食堂高 2.12 kcal（32 天，−1.56 至 6.66）。进一步固定双图提示后，实测深度相对恒定图的热量差分别为 +1.48 kcal（0.56 至 2.45）和 −0.04 kcal（−2.06 至 2.34）。该结论的适用范围是本适配器、深度灰度编码与提示组合。继续训练的结果见[配对 LoRA 实验](../rgbd_lora/README.md)。所有区间均为逐项区间。[完整指标](metrics.csv) · [五项配对差及区间](paired_effects.csv)

## 复现

以下示例从仓库根目录运行。先按项目运行说明准备 Nutrition5k、9B 基座、整盘 Nutrition5k LoRA 和原有 RGB 推理输出，然后在同一影像根目录放入已校验的 `depth_raw.png`。脚本通过 `LOCAL_RANK` 分配批次，每张卡顺序评测两个双图条件。运行配置和原始回答保存在本地输出目录，完整批次可复用。

```bash
V=NutriScan_VLM
B=NutriScan_baseline
M="$B/results/rgbd/manifests"
python "$V/external_holdout/prepare_manifest.py" --test-manifests "$M"
R=local-runs/qwen-rgbd

CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc-per-node=3 "$V/rgbd_qwen35/predict.py" \
  --model "$V/ingredient_qwen35/base_model" \
  --adapter "$V/direct_qwen35/adapters/nutrition_lora" \
  --manifests "$M" --images "$B/data/nutrition5k_dataset/imagery/realsense_overhead" \
  --batch-size 24 --out "$R"

python "$V/rgbd_qwen35/score.py" --manifests "$M" --run "$R" \
  --rgb-cafe1 "$V/direct_qwen35/results/direct_lora_raw.jsonl" \
  --rgb-cafe2 "$V/external_holdout/direct9b/direct_lora_raw.jsonl" --summary "$R/summary"
```
