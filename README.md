# NutriScan-VL · 基于视觉语言模型的单图餐食营养估算

[在线体验估算](http://211.71.15.34:8786/#analysis) · [交互网页](https://yurylee.github.io/NutriScan/) · [观看 95 秒项目短片](https://yurylee.github.io/NutriScan/?v=intro-v4#film) · [完整报告 PDF](NutriScan_deliverables/NutriScan-report.pdf) · [Word](NutriScan_deliverables/NutriScan-report.docx) · [实验工作簿](NutriScan_deliverables/NutriScan-results.xlsx)

NutriScan-VL 从一张 RGB 餐照估算热量、重量、蛋白质、碳水化合物和脂肪。我们在 Nutrition5k 和 DFood-TJ 上对比了 Qwen3.5-9B 与 ResNet-50，并测试了逐食材估重查表的方法。展示页提供 5 张测试餐图，可切换 4 种方法查看预测与标注的差异。

点击展示页「体验估算」可直接进入餐食分析。在线版通过 HTTP 将餐照发往演示服务器，建议使用内置样例或不含个人信息的照片。估算后可下载 TXT 或带原图、NutriScan 标志及营养数据的 PNG。若网络无法访问演示服务器，仍可浏览[样例体验](https://yurylee.github.io/NutriScan/#explore)或使用本地版。

**用自己的餐照试一试**　[下载本地版 ZIP](https://github.com/YuryLee/NutriScan/raw/refs/heads/main/docs/files/NutriScan-Local.zip) · [安装与启动](nutriscan/README.md) · [操作指南](nutriscan/GUIDE.md) · [Hugging Face 自训权重](https://huggingface.co/Lemma456/NutriScan)。解压后运行 `python start.py`，首次自动下载模型。普通电脑可用 CPU 跑两种 ResNet-50，有足够显存的 Linux 电脑可用 `python start.py --full` 启用全部五种模型。

[![NutriScan-VL 项目短片，一张餐照能估出多少热量？点击观看](NutriScan_deliverables/NutriScan-cover.jpg)](https://yurylee.github.io/NutriScan/?v=intro-v4#film)

## 验证集选轮版

| 数据来源 | 训练 | 验证 | 测试 | 主实验共同有效 |
|---|---:|---:|---:|---:|
| Nutrition5k 第一食堂 | 2,417 | 324 | 503 | 500 |
| Nutrition5k 第二食堂 | 0 | 0 | 228 | 227 |
| DFood-TJ 中餐 | 1,449 | 214 | 477 | 475 |
| 合计 | 3,866 | 538 | 1,208 | 1,202 |

第一食堂取官方俯拍测试清单与可用图像的交集，验证图按采集日从训练侧留出。第二食堂只做外部测试。中餐按参与者划分，主实验遮挡可定位的电子秤读数，保留原图作为消融。

两种联合模型从通用权重开始，均按两组验证集的平均 SD-NMAE 选择第 13 轮。零样本没有训练和选轮。早期探索使用过部分测试照片。这一版不使用测试结果选轮。

## 主实验

下表在三种模型都有效的同一批 1,202 张图上比较。前三列数值是热量 MAE，单位为 kcal。最后一列是三个场景等权的五项标准化误差，越小越好。

| 模型 | 第一食堂 | 第二食堂 | 中餐 | SD-NMAE |
|---|---:|---:|---:|---:|
| Qwen3.5-9B 零样本 | 95.88 | 108.92 | 94.02 | 0.4388 |
| ResNet-50 联合 | 61.00 | 86.96 | 53.50 | 0.3166 |
| Qwen3.5-9B D 联合 | **46.15** | **80.48** | **45.32** | **0.2361** |

Qwen D 的三域综合分比联合 ResNet-50 低 **25.4%**。第二食堂的热量配对差值区间包含零。D 策略更新完整视觉编码器、连接层和语言 LoRA，语言主干冻结。

- **秤屏消融**　原图训练的 Qwen D 遇到遮挡测试图后，中餐重量 MAE 从 5.76 增至 32.30 g。训练时同样遮挡，误差降至 13.92 g。
- **逐项查表**　两种方法都有效的 477 张中餐图上，直接法与查表法热量 MAE 为 45.16 和 43.03 kcal，差值区间包含零。两个食堂均为直接法误差较小。
- **实测深度**　第一、第二食堂的双图 RGB-D 对照均未显示稳定的重量或热量改善。

[各项结果与消融](REPORT.md) · [训练与复核步骤](cafe_study/HOLDOUT.md) · [划分清单](cafe_study/holdout_data/roster.csv) · [分组结果 CSV](cafe_study/holdout_results/) · [选轮曲线](cafe_study/holdout_results/validation-curves.png)

## 课堂演示与下载

- [餐食分析网页使用指南](nutriscan/GUIDE.md) · [五模型服务与本地版部署](nutriscan/README.md) · [四种方法同图对比 CSV](cafe_study/holdout_results/demo_matched.csv)。五模型服务可上传自己的照片、切换模型、逐菜改克数再查表。服务需要单独启动。
- [1080p 项目短片](https://yurylee.github.io/NutriScan/files/NutriScan-intro.mp4?v=intro-v4) 和 [中文字幕](https://github.com/YuryLee/NutriScan/raw/refs/heads/main/docs/files/NutriScan-zh.srt)。前一分钟介绍遮秤实验、联合微调和三场景评测，随后实录逐菜修正、查看历史记录和导出结果的过程。
- [旧版剪辑素材](https://github.com/YuryLee/NutriScan/releases/download/showcase-v3/NutriScan-edit-kit.zip)和[旧版离线单页](https://github.com/YuryLee/NutriScan/releases/download/showcase-v3/NutriScan.html)收录在 showcase-v3 中。[旧版网页压缩包](https://github.com/YuryLee/NutriScan/releases/download/showcase-v3/NutriScan-showcase.zip)需完整解压后打开 index.html。
- [早期单模型演示包](https://github.com/YuryLee/NutriScan/releases/download/showcase-v3/NutriScan_demo.zip)仅提供课程参考项目的 ResNet-50 发布权重入口。新部署请使用上方本地版 ZIP。
- [showcase-v3 发布页](https://github.com/YuryLee/NutriScan/releases/tag/showcase-v3)保留旧版资料及对应的文件校验值。

实拍样例来自 [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k)（Thames 等，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）与 [DFood-TJ v3](https://doi.org/10.57760/sciencedb.28012)（CC0）。图片经格式转换、缩放、裁切或秤屏遮挡。封面餐图由 AI 生成，网页操作为实录，推理等待已缩短。旁白由 Qwen3-TTS 合成。结果只描述画面中的食物。

## 早期实验归档

[showcase-v2](https://github.com/YuryLee/NutriScan/releases/tag/showcase-v2) 保留了合并测试集选轮的旧实验。[旧版完整指标](https://github.com/YuryLee/NutriScan/blob/663993987e5bbc053115b4a5edd6a64ee774348a/REPORT.md)仅用于历史复核。

[showcase-v1 离线单页、短片和剪辑素材](https://github.com/YuryLee/NutriScan/releases/tag/showcase-v1)保留了早期六种方法的结果。旧实验使用过 656 张中餐图的原始评估区，当前主实验只采用其中 477 张去重图。[早期报告](REPORT-early.md) · [早期深度实验](RGBD.md) · [早期三域指标](NutriScan_VLM/three_domain_study/comparison/metrics.csv)

| 要查看的实验 | 代码与结果 |
|---|---|
| 复现作者 ResNet-50，在中餐上微调该权重 | [作者权重推理](NutriScan_baseline/scripts/eval_released.py) · [中餐微调](NutriScan_VLM/three_domain_study/resnet_dfood/run.py) |
| 3B 与 9B 整盘估算、零样本与 LoRA | [Qwen2.5-VL-3B](NutriScan_VLM/scripts) · [Qwen3.5-9B](NutriScan_VLM/direct_qwen35) · [两库联合 LoRA](NutriScan_VLM/three_domain_study/joint_direct) |
| 先给食材名和克数再查表，直接估每种食材的热量 | [3B 与查表规则](NutriScan_VLM/ingredient_pipeline) · [9B 食材估重](NutriScan_VLM/ingredient_qwen35) · [9B 逐项热量](NutriScan_VLM/item_kcal_qwen35) |
| 分割食物、估计各份克数、查表加总 | [数据对齐、冻结 Qwen 特征、任务头训练与评分](NutriScan_VLM/three_domain_study/seg_weight) |
| FoodLMM、NutriVisRAG、两步估算、CalorieLLaVA 相关对照、DietAI24 本地移植 | [五条路线及各自的复现条件](NutriScan_VLM/published_inference/README.md) · [指标 CSV](NutriScan_VLM/published_inference/comparison/metrics.csv) |
| 历史 3B、逐食材及跨域结果 | [配对指标](NutriScan_deliverables/evidence/metrics.csv) · [复算脚本](NutriScan_deliverables/evidence/build_metrics.py) |
