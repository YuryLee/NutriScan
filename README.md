# NutriScan 餐食营养估算

一张餐照能估准多少热量？我们在 Nutrition5k 和 DFood-TJ 上联合训练 ResNet-50 与 Qwen3.5-9B，用 1,354 张餐图评估整餐的热量、重量、蛋白质、碳水化合物和脂肪。**主实验直接预测五项总量，拓展实验先列出食物和克数，再查营养表。**

**[技术报告 PDF · 25 页](NutriScan_deliverables/NutriScan-report.pdf) · [下载 Word](https://raw.githubusercontent.com/YuryLee/NutriScan/main/NutriScan_deliverables/NutriScan-report.docx) · [下载 Excel · 20 张表](https://raw.githubusercontent.com/YuryLee/NutriScan/main/NutriScan_deliverables/NutriScan-results.xlsx) · [在线读结果](REPORT.md) · [展示网页](https://yurylee.github.io/NutriScan/)**

## 主实验 · 两库联合训练

表中前三列为热量 MAE（kcal）。SD-NMAE 先将各项 MAE 除以该项的联合训练集标准差，再对五项和三个测试集分别等权平均。各列均越低越好。

| 单张 RGB 输入 | 第一食堂 | 第二食堂 | DFood-TJ | SD-NMAE |
|---|---:|---:|---:|---:|
| Qwen3.5-9B 零样本 | 99.22 | 108.79 | 121.89 | 0.4951 |
| ResNet-50 联合训练 | 52.21 | 97.47 | 56.92 | 0.2809 |
| **Qwen3.5-9B D 联合微调** | **43.80** | **77.73** | **37.17** | **0.2065** |

两组联合模型从通用预训练参数独立开始，训练图为第一食堂 2,595 张和中餐 1,663 张。D 组更新完整视觉编码器、连接层和语言 LoRA。与联合 ResNet-50 相比，D 组在三组的全部 15 项 MAE 上更低，综合误差下降 **26.5%**。

> 两组联合模型均有 649、228、477 张有效输出。零样本各有 646、226、472 张。原验证集已并回测试集，三个测试集都参与选轮，结果有乐观偏差。中餐照片还可能露出电子秤读数。[同图比较](cafe_study/metrics/matched.csv) · [秤屏四组合](cafe_study/metrics/display.csv)

## 拓展实验 · 识别食物、估重和查表

我们用同一批训练图微调另一份 Qwen D，让模型生成名称和克数。程序按每克营养密度求和，便于查看和修正单项贡献。查表法与直接法在 **1,353 张共同有效图**上的 SD-NMAE 分别为 **0.2282 和 0.2065**。

中餐的区别和菜品数量有关。按标注划分，384 张单菜图的热量 MAE 从 24.18 降至 13.72 kcal，93 张多菜图则从 90.79 升至 103.05 kcal。[方法与命令](cafe_study/ITEMS.md) · [分项指标](cafe_study/metrics/foods.csv) · [分组对照](cafe_study/metrics/meal_size.csv)

从仓库根目录执行以下命令，只需 Python 标准库即可试算一份食物清单。图像推理另需训练权重。

```bash
python cafe_study/predict_items.py --run cafe_study/metrics --items '{"杂粮饭":236}'
```

## 查看与复现实验

- [结果汇总](REPORT.md)列出全部五项误差、同图对照与局限。[实验指南](cafe_study/README.md)包含数据准备、训练、选轮和复核步骤。
- [工作簿](NutriScan_deliverables/NutriScan-results.xlsx)保留本版逐图结果、逐项贡献和原始回答。修改“改克数试算”页的黄色单元格可查看估算变化。
- [本地网页](nutriscan/)支持上传新照片。默认使用作者发布的 ResNet-50，逐菜框选使用 YOLOv8。网页里的分项分配和第 5.3 节 Qwen 查表是两套流程。
- 原始数据、训练缓存、完整推理日志和模型权重需按[运行说明](RUNNING.md)自行准备或生成。

## 演示与早期实验

[![NutriScan 项目短片封面，点击下载 1080p 视频](NutriScan_deliverables/NutriScan-cover.jpg)](https://github.com/YuryLee/NutriScan/releases/download/showcase-v1/NutriScan-intro-1080p.mp4)

**[下载单文件网页](https://github.com/YuryLee/NutriScan/releases/download/showcase-v1/NutriScan.html) · [1080p 短片（76 秒）](https://github.com/YuryLee/NutriScan/releases/download/showcase-v1/NutriScan-intro-1080p.mp4) · [网页源码](docs/) · [全部下载与剪辑素材](https://github.com/YuryLee/NutriScan/releases/tag/showcase-v1)**

[在线展示页](https://yurylee.github.io/NutriScan/)的样例与交互图表来自本版工作簿。上方 showcase-v1 离线单页与短片保留早期六种方法的结果。旧实验使用过 656 张中餐图的原始评估区，当前主实验只采用其中 477 张去重图。[早期报告](REPORT-early.md) · [早期深度实验](RGBD.md) · [早期三域指标](NutriScan_VLM/three_domain_study/comparison/metrics.csv)

| 要查看的实验 | 代码与结果 |
|---|---|
| 复现作者 ResNet-50，在中餐上微调该权重 | [作者权重推理](NutriScan_baseline/scripts/eval_released.py) · [中餐微调](NutriScan_VLM/three_domain_study/resnet_dfood/run.py) |
| 3B 与 9B 整盘估算、零样本与 LoRA | [Qwen2.5-VL-3B](NutriScan_VLM/scripts) · [Qwen3.5-9B](NutriScan_VLM/direct_qwen35) · [两库联合 LoRA](NutriScan_VLM/three_domain_study/joint_direct) |
| 先给食材名和克数再查表，直接估每种食材的热量 | [3B 与查表规则](NutriScan_VLM/ingredient_pipeline) · [9B 食材估重](NutriScan_VLM/ingredient_qwen35) · [9B 逐项热量](NutriScan_VLM/item_kcal_qwen35) |
| 分割食物、估计各份克数、查表加总 | [数据对齐、冻结 Qwen 特征、任务头训练与评分](NutriScan_VLM/three_domain_study/seg_weight) |
| FoodLMM、NutriVisRAG、两步估算、CalorieLLaVA 相关对照、DietAI24 本地移植 | [五条路线及各自的复现条件](NutriScan_VLM/published_inference/README.md) · [指标 CSV](NutriScan_VLM/published_inference/comparison/metrics.csv) |
| 历史 3B、逐食材及跨域结果 | [配对指标](NutriScan_deliverables/evidence/metrics.csv) · [复算脚本](NutriScan_deliverables/evidence/build_metrics.py) |
