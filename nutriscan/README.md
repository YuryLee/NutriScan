# NutriScan 本地部署与使用

[下载本地版 ZIP](https://github.com/YuryLee/NutriScan/raw/refs/heads/main/docs/files/NutriScan-Local.zip) · [网页操作示例](GUIDE.md) · [Hugging Face 权重](https://huggingface.co/Lemma456/NutriScan) · [模型对比 CSV](../cafe_study/holdout_results/demo_matched.csv)

## 第一次运行

1. 安装 64 位 [Python](https://www.python.org/downloads/)，支持 3.10 至 3.12，推荐 3.11。Windows 安装时勾选 **Add Python to PATH**。
2. 下载上面的 ZIP，完整解压到可写目录。进入 **NutriScan-Local** 文件夹，确认能看到 `start.py` 和 `README.txt`。已经下载完整 GitHub 源码时，在仓库根目录执行同样的命令即可。
3. 选下面一种启动方式。首次启动会创建项目专用的 Python 虚拟环境、安装依赖、下载所选模型并检查文件。保留终端窗口，等待浏览器自动打开。前端要调用 Python 推理服务，直接双击 `nutriscan/static/index.html` 无法估算。
4. 若浏览器未自动打开，请访问 <http://127.0.0.1:8765/>。点「开始分析」，在「样例餐图」选择「杂粮饭套餐」，或上传照片并点击「估算营养」。需要重新估算同一张图时，在「推理模型」切换模型。
5. 使用完毕在启动窗口按 **Ctrl+C**。下次用相同命令启动即可，已校验的文件会留在本机。关闭浏览器标签页不会停止服务。

| 希望使用的功能 | 运行方式 | 首次下载的模型文件 |
| --- | --- | ---: |
| 普通电脑，用 CPU 对比自训和作者两种 ResNet-50 | Windows 双击 `start-windows.bat`，macOS 或 Linux 运行 `sh start.command`，也可运行 `python start.py` | 约 204 MB |
| Linux 和 NVIDIA 显卡，启用全部五种模型及逐食材估重查表 | `python start.py --full` | 约 23.5 GB |
| 只用原作者 ResNet-50 和 YOLO | `python start.py --author-only` | 约 109 MB |

表中大小不含 Python 依赖。五模型版需要支持 CUDA 12.8 的驱动、GPU 计算能力至少 8.0，且单卡空闲显存至少 28,000 MiB。首次推理还需加载基座。CPU 版默认选择自训 ResNet-50，五模型版默认选择微调的 Qwen。三个模式都能查看四种方法在共同有效餐图上的固定误差表。

**照片去向**　`start.py` 仅监听本机地址，照片在本机推理。历史记录保存在当前浏览器的 IndexedDB 中。若访问另外部署的服务器或配置远程模型，照片会发送到对应服务。

## 提前下载、离线演示与常见问题

| 需求 | 方法 |
| --- | --- |
| 上课前先装好模型 | 在联网环境运行 `python start.py --prepare-only`，五模型版再加 `--full`。看到「所有文件已通过校验」后即可关闭窗口。 |
| 离线运行 | 准备好后在原目录执行 `python start.py --offline`。完整版使用 `python start.py --full --offline`。 |
| 终端提示找不到 python | Windows 可将命令里的 `python` 换成 `py -3.11`，macOS 或 Linux 可用 `python3.11`。 |
| 端口被占用 | 先确认是否已经打开过服务，或执行 `python start.py --port 8766`，访问 <http://127.0.0.1:8766/>。 |
| 下载中途断开 | 检查网络与磁盘并重试。已有文件会先校验。若提示文件与清单不符，先将提示的文件移到备份位置，再重新启动。 |
| 本机只看到两个模型 | 默认 CPU 版只启用两种 ResNet-50。要逐食材查表，需要在支持的机器上运行 `python start.py --full`。 |
| 终端没有图形界面 | 加 `--no-browser` 跳过自动打开浏览器。已自行安装所有依赖时可加 `--current-env`，跳过创建虚拟环境。 |

## 模型从哪里下载

程序按[自训文件清单](weights_manifest.json)下载 [Lemma456/NutriScan](https://huggingface.co/Lemma456/NutriScan) 的公开权重，无需登录。三组自训模型及推理配置共约 4.09 GB，包含验证集选出的 ResNet-50 第 13 轮、Qwen D 整餐第 13 轮、Qwen 逐食材第 5 轮，以及 906 项营养密度表。普通 CPU 版只取自训 ResNet、对应配置与营养表。

Qwen 两个微调文件保存了完整视觉编码器、连接层和语言侧 LoRA 参数。五模型版还会从 [Qwen 官方仓库](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) 下载指定版本的约 19.3 GB 基座，共用一份基座。项目会核对文件校验值。运行演示无需下载训练集，也无需重新训练。

作者权重与 [YOLOv8 FoodSeg103](https://huggingface.co/magnusdtd/yolov8-foodseg103) 仍由各自的原始来源下载。启动器将它们放到 `nutriscan/.model/weights.pth` 和 `nutriscan/.model/food.onnx`。作者模型使用原项目的标准化参数，可能对非食物图像给出估计或输出负值。

如需在另一台联网电脑上手动准备，先运行同一模式的 `--prepare-only`。将解压目录中的 `validation_runs/` 和 `nutriscan/.model/` 按原路径复制到目标电脑，五模型版还要复制 `NutriScan_VLM/ingredient_qwen35/base_model/`。目标电脑应先安装对应 Python 依赖。使用自己搭建的环境时，可用 `python start.py --current-env --offline`，五模型版再加 `--full`。不要跨电脑复制虚拟环境。

## 手动部署

如需在项目环境里自行安装，请从仓库根目录执行下列步骤。CPU 版可以安装 `nutriscan/requirements-local.txt`，再运行 `python start.py --current-env`。只使用作者权重或远程接口时，可安装 `nutriscan/requirements.txt` 后运行 `python nutriscan/server.py`。

### 可选的远程调用

运行 `server.py` 前同时设置 `NUTRISCAN_ENDPOINT`（完整的 OpenAI 兼容多模态 Chat Completions 地址，含 `/v1/chat/completions`）和 `NUTRISCAN_MODEL`（模型名）。如需鉴权，使用环境变量 `NUTRISCAN_API_KEY`。此模式会把照片转交配置的服务。

返回的 JSON 包含五个非负数值 `calories`（kcal）、`mass`、`protein`、`carbs` 和 `fat`（g）。若远程模型可定位食物，设置 `NUTRISCAN_DISH_REGIONS=1` 可请求 `dishes` 数组，每项包括 `name` 和归一化坐标 `box`（左、上、右、下），可附带五项营养值。

### 五模型服务

使用独立的 Linux Python 环境，参考[环境与模型版本](https://github.com/YuryLee/NutriScan/blob/main/RUNNING.md)。

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r nutriscan/requirements-server.txt
export NUTRI_DATA="$PWD"
export NUTRI_RUN="$PWD/validation_runs"
python start.py --current-env --full --prepare-only
```

- `NUTRI_DATA` 是包含 `NutriScan_VLM` 的数据根目录，默认使用仓库根目录。保留该目录中的预处理脚本，在 `NutriScan_VLM/ingredient_qwen35/base_model` 放置[实验对应的 Qwen3.5-9B 基座](../NutriScan_VLM/ingredient_qwen35/source_manifest.json)。
- `NUTRI_RUN` 是自训权重的下载目录，或按[实验说明](https://github.com/YuryLee/NutriScan/blob/main/cafe_study/HOLDOUT.md)生成的运行目录，默认使用 `$NUTRI_DATA/validation_runs`。使用已有产物时可将该变量指向实际位置。服务读取下列文件。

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
