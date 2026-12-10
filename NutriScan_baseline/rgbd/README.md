# ResNet-50 的第四输入通道

这个配对实验检验真实传感器深度能否改善既有餐食营养回归器。两臂从同一作者发布的 RGB 权重开始训练，使用相同餐图、营养标签、批次顺序、优化器和训练轮数。卷积第一层保留原 RGB 核，再加一个零初始化的深度核；两个卷积相加后进入同一个 BatchNorm，等价于一层四通道卷积。RGB 组的第四通道恒为零，RGB-D 组的第四通道读对应餐号的实测距离。第一次更新前两组输出相同。

## 数据与训练

- 两组都用重建的第一食堂 2,595 餐训练。第一食堂 649 个测试餐号中，648 个有非空原始深度；`dish_1564159636/depth_raw.png` 在官方存储中是 0 字节，MD5 为 `1B2M2Y8AsgTpgAmY7PhCfg==`。第二食堂全部 228 餐有深度。训练、两个测试集之间餐号互斥。
- RGB 与深度使用同一餐号、同一原图尺寸，分别以双线性和最近邻变为 224×224。RGB 沿用 ImageNet 通道归一化。原始深度每米 10,000 个单位，正值转换为 `clip((3600 - raw) / 300, -3, 3)`，越接近相机数值越高。零深度编码为 −3。[Nutrition5k 官方格式说明](https://github.com/google-research-datasets/Nutrition5k#overhead-rgb-d-images)
- 所有层参与微调。AdamW 的权重衰减为 0.01，原参数学习率为 0.00001，新增深度核为 0.0003。批大小 32，固定 5 轮，不做图像增强。随机种子 17、42、73 分别确定三个训练顺序，每个种子在两组共享。原模型输出经作者标准化参数还原后，损失按本次训练集各目标的标准差归一化。
- 所有种子使用最后一轮检查点。主结果为每种子逐图绝对误差在图和种子上的平均值；按洛杉矶时区的采集日成组做 10,000 次配对 bootstrap，报告 RGB-D 减 RGB 的 95% 百分位区间。该区间表示测试采集日的变动；各训练种子的误差也分别保存。附加对照在训练好的 RGB-D 模型上将深度置零，检验预测对这一输入的依赖。
- 第一食堂沿用历史随机餐号划分，同盘分次扫描可能分布在训练与测试两侧。第二食堂作为独立采集场地分别报告。五项 MAE 使用原物理单位。

## 运行

先按仓库运行说明生成 Nutrition5k 的 RGB 目录和两份食堂清单，并准备作者权重。下面命令在仓库根目录执行。每个模式使用一张 CUDA GPU。

```bash
R=NutriScan_baseline/rgbd
B=NutriScan_baseline
O="$B/results/rgbd"
python "$R/fetch_depth.py" --data-root "$B/data/nutrition5k_dataset" --index "$O/depth_index.json"
python "$R/train.py" --mode rgb  --output "$O/paired"
python "$R/train.py" --mode rgbd --output "$O/paired"
python "$R/score.py" --runs "$O/paired" --output "$R/metrics.json"
```

若数据与源码分开存放，可给 `train.py` 传 `--baseline-root` 和 `--holdout`。`fetch_depth.py` 校验官方大小和 MD5；运行产生的深度图、逐餐 CSV 和模型权重保存在本地。训练保存每个种子的最终权重、损失和五项逐餐预测，`score.py` 读取逐餐预测进行复算。
