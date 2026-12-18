# 早期分组消融与原图联合训练

> 本页记录旧划分与各轮原始预测。主实验会把同一来源的两份留出图合并后重新选轮。参见[当前实验说明](README.md)和[合并评测](MASKED.md)。

本轮研究使用 Nutrition5k 和 DFood-TJ 的固定划分，比较 ResNet-50、Qwen3.5-9B 的四种微调范围、实测深度图和两库联合训练。模型直接预测整餐热量、重量、蛋白质、碳水和脂肪。

## 划分与选轮

| 数据来源 | 训练 | 验证 | 测试 | 分组方式 |
|---|---:|---:|---:|---|
| Café 1 | 2,595 | 324 | 325 | 留出部分按太平洋时区采集日分成 40 天和 40 天 |
| Café 2 | 0 | 114 | 114 | 按采集日分成 16 天和 16 天 |
| DFood-TJ | 1,663 | 238 | 239 | 参与者分别为 81 人、5 人和 5 人 |

- 保留原 Café 1 训练清单。该清单按公开代码和数据行序重建，无法保证与作者未公开的原始 ID 名单逐条相同。保留此前清洗后的中餐训练清单。各留出部分独立使用 NumPy 的 default_rng(42)，对分组排序后随机排列，取首次满足数量要求的分组。奇数张时测试侧多一张。保存每份清单的 SHA-256。
- **主分析用测试集择优，包含测试集选择偏差。** 单库和 RGB-D 仅在两个食堂的测试图上选轮，各占 50%。DFood-TJ 不参与单库的选轮或策略比较，单库模型的中餐测试只用于衡量迁移。联合实验在三个测试集上等权选轮，各占 1/3。Café 2 只参与评测与选择，没有训练图。
- 用当前训练标签计算五项总体标准差（ddof=0）。每个参与评分的数据集内，分别将五项 MAE 除以对应的训练标准差，再等权平均得到分域分。综合分是各分域分的等权平均。每组取 15 轮中的最低分，平局选较早一轮。A–D 中最低分的策略确定后，用相同可训练范围独立进行 RGB-D 和两库联合训练。单库与联合训练的分母、评分数据集不同，跨配置请对照同一数据集上的原单位误差。
- **对照分析用验证集择优。** 对同一批训练结果按同样的方式独立选择轮次，并列出所选轮次在验证集和测试集上的指标。另报告按验证集选择 A–D 的结果。深度和两库联合的训练方案由主分析决定，对照分析只改变选轮。此对照仍受主分析中策略选择及历史实验影响。
- 两种输入都用完整的 325 + 114 张测试图选轮。Café 1 验证集中 dish_1564159636 的实测深度文件为空，配对 RGB 和 RGB-D 验证都只用余下 323 张以及 Café 2 的 114 张。中餐缺少配对的实测深度，联合训练统一使用 RGB。
- Café 2 原始四项整餐营养汇总缺失，采用逐食材营养标注求和，重量用原有整餐标注。5,612 张图的餐号和解码后 RGB 像素均无重复。Café 1 原有训练与留出间可能有相邻餐盘扫描。留出数据曾用于历史实验。训练梯度与标签尺度拟合始终只使用训练集。

## 训练设置

| 模型 | 训练范围 | 可训练参数量 | 学习率 |
|---|---|---:|---|
| ResNet-50 | ImageNet-1K V2 初始化及新回归头，全网训练 | 全网络 | 1e-4 |
| A · language | 语言层注意力与 MLP 的 LoRA | 43,278,336 | 1e-4 |
| B · merger | A 加视觉连接层 | 83,397,376 | 连接层 1e-5 |
| C · top4 | B 加视觉块 23–26 | 144,355,392 | 四块 2e-6 |
| D · full | B 加图像分块嵌入、位置嵌入、全部 27 个视觉块 | 499,288,816 | 视觉编码器 2e-6 |

各配置独立初始化，统一 Adam、有效批量 32、种子 42 和 15 轮，每轮 82 或 134 步。ResNet 用 224 × 224 图片与标准化 MSE，目标均值和总体标准差只由当次训练标签计算。图像使用 ImageNet 固定参数。Qwen 使用原始基座和新 LoRA，秩 16、α 32，直接生成 kcal 和 g 的 JSON，损失为答案和结束符的词元交叉熵。梯度范数上限为 1，BF16 混合精度，关闭思考，贪心解码至多生成 192 个新词元。联合训练均从通用预训练模型独立启动，不继承餐食任务的参数。

单图输入补边后处理成 320 × 320，100 个视觉词元。RGB-D 按顺序输入 RGB 和深度灰度图，共 200 个视觉词元。16 位原始测距取 20–50 cm 范围，近亮远暗，无回波置黑。使用相同 RGB-D 训练权重、相同指令和图像数，将第二张图在推理时替换为全黑，另作深度依赖性检查。这个对照不额外训练。

A、B 缓存 27 个冻结视觉块的输出，C 缓存前 23 个冻结块的输出。D 仅缓存预处理像素。训练前核验缓存与直接读图的一致性。验证和测试均从原图推理。A–D 每卡 8 张，四卡训练。D 在主卡汇总梯度并执行 Adam 后同步参数。后续两组采用双卡，RGB-D 每卡 16 张，联合训练每卡分两次各 8 张做梯度累积，有效批量仍为 32。单库保留原有 2,595 张训练图，复用相同训练清单的各轮参数，所有轮次都按本次清单重新评测，历史配置里的旧划分哈希仅供追溯。不同设备的浮点归约顺序可能有差异。

## 结果与自检

以下命令供用 bundle.py 导出完整旧版材料包后在解压目录中核对。公开仓库的结果复核使用 [export_metrics.py](export_metrics.py)。第二行只需要 Python 标准库。

```bash
sha256sum -c SHA256SUMS
python cafe_study/verify_results.py balanced
```

- balanced/split 是固定清单。balanced/strategy.json 是按测试集选出的 A–D 策略，validation_strategy.json 是验证集对照。各模型目录下 test_selection.json 是主分析选轮，selection.json 是验证集选轮。
- balanced/summary 是按测试集择优的主结果，balanced/summary_validation 是验证集择优的对照。两者各自的 selection.json 保存所有配置的训练标准差、参与评分的数据集和入选轮次。metrics.csv 同时给出所选轮次在测试集、验证集的五项 MAE，role 用于区分两者。
- curves.csv 和 selection_scores.csv 列出每轮训练损失、综合分和逐数据集的五项误差。predictions.csv 与 split_ids.csv 可用于逐图复算。train_only 表示单库 ResNet，joint_resnet 为联合 ResNet，paired_rgb 是对应 RGB-D 的单图对照。遮深度只对主分析所选的 RGB-D 权重额外推理。common.csv 列出同一测试集上所有配置都输出成功的图片子集结果。
- paired.csv 对同图绝对误差计算前者减参照的差。用种子 20261210 以采集日或参与者为单位有放回地重采样 10,000 次，保留组内所有图，按图片等权计算 95% 分位区间。仅比较双方输出均有效的样本。原始回归值不裁剪，解析失败单列计数。每种配置仅一个训练种子，区间未涵盖轮次与策略选择偏差、训练波动或多重比较校正。中餐测试只涉及 5 位参与者，部分图中可见电子秤。
- 材料包保留原始生成、清单、配置、训练历史与审计结果，不含照片、模型权重和缓存。只需复核结果时无需执行下面的训练流程。

## 电子秤显示区分析

联合 Qwen 在中餐测试集第 1 轮就有 163 张图的预测克数与标签完全相同。为核查这一现象，另做了一项不参与选轮的事后分析。逐图查看 239 张图的缩略图，人工标出 199 个可定位的显示区，并查看框内图块确认位置。其余 40 张含显示区受遮挡、无法确定位置或没有明显显示区的情况，不能等同于无秤样本。

readouts.csv 的坐标对应居中补边后的正方形，单位是边长的百分比。cx、cy 为中心位置，宽高为 24 × 12，横向拍摄时为 12 × 24。对 ResNet 逆变换至直接缩放的输入坐标，对 Qwen 沿用补边坐标。只在输入张量上将框内像素替换为中灰色。对照区域沿读数所在方向的轴镜像到另一侧，必要时略向外平移保证与原框不重叠。两个矩形的像素数相同。对照区可能遮盖食物。

用主分析选出的两份联合权重重新推理全部 239 张原图，对照之前的逐图预测。每个模型的误差只在标有框、三种输入及初始测试均有效的图上计算，重量完全命中的阈值为绝对误差小于 1e-6 g。结果保存在 balanced/display，无法据此估计自然无秤图的表现。

## 重新训练

从 NutriScan 项目根目录运行。按项目 RUNNING.md 准备数据、脚本依赖、Qwen3.5-9B 基座、FLA 和 torchvision 的 ImageNet-1K V2 权重。NUTRI_DATA 应包含 NutriScan_baseline 和 NutriScan_VLM 两个目录。需要原有的外部评测清单、DFood-TJ 清洗清单、参与者映射和图像哈希。若使用材料包的固定清单，可直接将 balanced/split 复制至新输出目录的 balanced/split，跳过 extensions.py。推理与训练仍需要原图和模型。

```bash
export NUTRI_DATA="$PWD"
export NUTRI_RUN="$PWD/cafe_runs_new"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export PYTORCH_ALLOC_CONF=expandable_segments:True
python cafe_study/extensions.py
python cafe_study/audit.py --only images
python cafe_study/joint_resnet.py --task both
python cafe_study/audit.py --only resnet
python cafe_study/vision.py
python cafe_study/vision.py --pixels
torchrun --standalone --nproc-per-node=4 cafe_study/train_qwen.py --modes language merger top4 --microbatch 8
torchrun --standalone --nproc-per-node=4 cafe_study/train_qwen.py --modes full --microbatch 8 --rank0-adam
for mode in language merger top4 full; do
  python cafe_study/evaluate_qwen.py --mode "$mode" --both-folds --batch 42
done
python cafe_study/criteria.py
for mode in language merger top4 full; do
  python cafe_study/evaluate_qwen.py --mode "$mode" --test --splits df_test --also-validation --batch 42
done
python cafe_study/extra_views.py
python cafe_study/extra_views.py --frozen both
for task in sensor joint; do
  mb=16
  if [ "$task" = joint ]; then mb=8; fi
  torchrun --standalone --nproc-per-node=2 cafe_study/train_qwen.py --task "$task" --microbatch "$mb" --rank0-adam
  python cafe_study/evaluate_qwen.py --task "$task" --both-folds --batch 42
done
python cafe_study/evaluate_qwen.py --task sensor --test --blank --batch 42
python cafe_study/scale_probe.py --model resnet
python cafe_study/scale_probe.py --model qwen
python cafe_study/check_weights.py
python cafe_study/summarize.py --hash-weights
python cafe_study/verify_results.py "$NUTRI_RUN/balanced"
python cafe_study/comparison.py --out NutriScan-balanced.md
python cafe_study/workbook.py --out NutriScan-balanced.xlsx
python cafe_study/brief.py
node cafe_study/print.cjs "$NUTRI_RUN/balanced/brief.html" NutriScan-balanced.pdf
```

设置 NUTRI_CKPT_DIR 可在独立目录暂存后续两组检查点，训练、推理和哈希核验需使用同一路径。check_weights.py 检查两种规则入选轮和第 15 轮的各部分可训练权重。summarize.py 校验权重哈希、配置与预测并计算配对区间。导出工作簿需 openpyxl，打印 PDF 需 puppeteer-core 及 Chrome，也可将 HTML 打开后按 A4 打印。可用 brief.py 的 --fonts 指向提供 dm.ttf 与 sans.ttf 的字体目录。
