# 中餐 ResNet-50 的相对深度对照

从既有 DFood-TJ 微调的 ResNet-50 检查点出发，两组都在第一阶段相同的 1,663 张训练图上再微调 5 轮，三个配对随机种子为 17、42、73。原始测试区的 656 个图号都没有参与训练；477 个去重图号是这 656 个图号的子集，两个评估口径代表相同的 10 名测试参与者。

复用 Nutrition5k 实验的四通道输入层、训练循环、优化器和批次策略。RGB 按 EXIF 定向后缩放为 224×224。对照组第四通道恒为 0；实验组将由同一彩色照片估计的相对图对齐、缩放，按 `(gray - 128)/127` 映射为第四通道。ResNet 两组的彩色像素完全相同。RGB-D 训练组额外做了测试时将第四通道置零的诊断。五项 MAE 先在图和种子上取平均，误差差值的 95% 区间按参与者整组重采样 10,000 次。仅有 10 个参与者簇，区间的泛化解释应限于本次数据。[相对深度生成](../../NutriScan_VLM/rgbd_chinese/DEPTH.md) · [各种子误差和区间](metrics.json)

在仓库根目录准备好中餐 RGB、训练和测试清单、已有中餐 ResNet 检查点以及相对深度图后运行。

```bash
V=NutriScan_VLM
M="$V/three_domain_study/manifests"
R=NutriScan_baseline/rgbd_chinese
O=local-runs/resnet-chinese-depth
for mode in rgb rgbd; do
  python "$R/run.py" --mode "$mode" --manifests "$M" --checkpoint "$V/three_domain_study/resnet_dfood/resnet50_dfood.pt" --depth local-runs/chinese-depth/maps --output "$O"
done
python "$R/score.py" --runs "$O" --manifests "$M" --source-zip "$V/chinese_external/source/DFoodTJ-F-Nutr.zip" --out "$R/metrics.json"
```
