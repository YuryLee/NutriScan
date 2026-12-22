# NutriScan 餐食分析网页

[网页使用指南与演示样例](GUIDE.md) · [查看模型对比数据](../cafe_study/holdout_results/demo_matched.csv) · [训练与验证集选轮](../cafe_study/HOLDOUT.md)

两个入口使用同一套界面、使用指南和四种方法的离线测试结果。下文命令从仓库根目录执行。默认地址为 <http://127.0.0.1:8765/>，在地址末尾加 `#guide` 可直接打开使用指南。此应用的后端需要运行 Python 进程。GitHub Pages 上的静态展示页使用预先保存的预测。

| 启动文件 | 适用情况 | 可用的推理模型 |
| --- | --- | --- |
| `nutriscan/server.py` | 本机 CPU 体验，或接入自己的远程服务 | 默认使用 ResNet-50 作者权重，配置远程接口后使用指定模型 |
| `nutriscan/serve.py` | 有训练产物和 NVIDIA GPU 的五模型服务 | Qwen3.5-9B 整餐微调、逐食材估重查表、零样本，以及 ResNet-50 联合训练和作者权重 |

## 在本机试用

```bash
python3 -m venv nutriscan/.venv
nutriscan/.venv/bin/python -m pip install -r nutriscan/requirements.txt
nutriscan/.venv/bin/python nutriscan/server.py
```

作者模型使用原项目的整餐回归参数和标准化参数。它可能对非食物图像给出估计，也可能输出负值。两个入口首次使用时会查找本地权重，必要时下载并校验 [ResNet-50](../NutriScan_baseline/reference/upstream_manifest.json)（约 94 MB）和 [YOLOv8 FoodSeg103](https://huggingface.co/magnusdtd/yolov8-foodseg103)（约 15 MB）。离线部署可分别放到 `nutriscan/.model/weights.pth` 和 `nutriscan/.model/food.onnx`。

### 可选的远程调用

运行 `server.py` 前同时设置 `NUTRISCAN_ENDPOINT`（完整的 OpenAI 兼容多模态 Chat Completions 地址，含 `/v1/chat/completions`）和 `NUTRISCAN_MODEL`（模型名）。如需鉴权，使用环境变量 `NUTRISCAN_API_KEY`。此模式会把照片转交配置的服务。

返回的 JSON 包含五个非负数值 `calories`（kcal）、`mass`、`protein`、`carbs` 和 `fat`（g）。若远程模型可定位食物，设置 `NUTRISCAN_DISH_REGIONS=1` 可请求 `dishes` 数组，每项包括 `name` 和归一化坐标 `box`（左、上、右、下），可附带五项营养值。

## 部署五模型服务

使用独立的 Linux Python 环境，参考[环境与模型版本](../RUNNING.md)。仓库提供代码和汇总指标。Qwen 基座、训练权重、营养密度表和逐图预测需在本地准备。

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r nutriscan/requirements-server.txt
export NUTRI_DATA="$PWD"
export NUTRI_RUN="$PWD/validation_runs"
```

- `NUTRI_DATA` 是包含 `NutriScan_VLM` 的数据根目录，默认使用仓库根目录。保留该目录中的预处理脚本，在 `NutriScan_VLM/ingredient_qwen35/base_model` 放置[实验对应的 Qwen3.5-9B 基座](../NutriScan_VLM/ingredient_qwen35/source_manifest.json)。
- `NUTRI_RUN` 是按[实验说明](../cafe_study/HOLDOUT.md)生成的运行目录，默认使用 `$NUTRI_DATA/validation_runs`。使用已有产物时可将该变量指向实际位置。服务读取下列文件。

```text
validation_runs/
├── models/
│   ├── r_mask/    best.pt, config.json
│   ├── q_mask/    config.json, evaluated.json
│   └── q_items/   config.json, evaluated.json
├── selected_weights/
│   ├── q_mask_epoch_13.pt
│   └── q_items_epoch_05.pt
└── joint_items/
    └── densities.json
```

加载时检查验证集选轮、遮挡配置和相关文件哈希。服务绑定本版实验选出的轮次和 906 项营养表。若重新训练得到不同的轮次或营养表，需同步核对推理配置、测试结果与展示数据。

```bash
python nutriscan/serve.py
```

- 默认模型为 `q_mask`。打开 <http://127.0.0.1:8765/?model=q_items> 可预选逐食材查表。使用 `GET /api/status` 查看可选模型和离线误差表。
- `POST /api/estimate?model=q_items` 接收原始图片字节和匹配的图片 MIME 类型。`POST /api/recalculate` 接收 JSON，例如 `[["杂粮饭",150],["洋葱炒肉",153]]`，仅重新查表。两者使用同一份密度表。
- Qwen 在首次请求时加载。GPU 子进程使用 `/usr/bin/nvidia-smi` 在可见设备中自动选择计算能力至少 8.0、空闲显存至少 28,000 MiB 的卡，并设置自己的 `CUDA_VISIBLE_DEVICES`。闲置约 20 分钟后释放。ResNet 和 YOLO 使用 CPU。Qwen 不可用时网页提示重试或手动切换模型。
- 两个入口都支持 `NUTRISCAN_PORT`。五模型版的 `NUTRISCAN_BIND` 默认为 `127.0.0.1`。局域网演示时可指定服务器的实际网卡 IP，并用同一 IP 访问。服务未内置登录，部署时请控制访问范围。历史存放在当前浏览器的 IndexedDB。

## 复核四种方法的同图比较

网页读取 [demo_matched.csv](../cafe_study/holdout_results/demo_matched.csv)。已有逐图预测时，可从 `summary/per_image.csv` 重新生成结果。脚本逐域按图片 ID 对齐预测与标签，只保留四种方法的五项预测都有效的图片，按联合训练集标准差计算 SD-NMAE，并检查原有三种方法与[主实验](../cafe_study/holdout_results/matched.csv)一致。

```bash
python cafe_study/demo_matched.py "$NUTRI_RUN/summary/per_image.csv" --out "$NUTRI_RUN/summary/demo_matched.csv"
python -m unittest discover -s nutriscan/tests -v
```

不需要重新训练或下载模型即可查看表格和运行基础测试。检测到本地逐图记录与密度表时，测试会额外复核每一项误差和份量修改前后的数值。中餐逐食材法在[全部 477 张中餐图](../cafe_study/holdout_results/extension.csv)上热量 MAE 为 43.03 kcal，在网页对齐的 475 张上为 43.17 kcal。

样例来源包括 [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k)（Thames 等，CVPR 2021，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）与 [DFood-TJ v3](https://doi.org/10.57760/sciencedb.28012)（CC0）。图片经格式转换或裁切。网页使用仓库内的标志、字体和实拍样例。
