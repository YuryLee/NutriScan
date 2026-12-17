# NutriScan

本地默认使用作者发布的 ResNet-50 整餐回归模型。使用仓库演示包的预处理、权重校验和标准化参数。首次启动自动下载并校验约 94 MB 权重，之后可离线使用。模型接收餐盘照片并直接给出五项原始估计，无法判断是否为食物，预测可能出现负值。

```sh
python3 -m venv nutriscan/.venv
nutriscan/.venv/bin/python -m pip install -r nutriscan/requirements.txt
nutriscan/.venv/bin/python nutriscan/server.py
```

打开 http://127.0.0.1:8765。选择照片后点击「估算营养」。「试用真实餐图」载入所选样例并运行整餐估算，「展开逐菜」可点击同图中的食物查看详情。

## 可选的远程视觉模型

启动前配置以下环境变量，然后运行同一条启动命令。推理服务须实现 OpenAI 兼容的多模态 Chat Completions API。

| 变量 | 用途 |
| --- | --- |
| `NUTRISCAN_ENDPOINT` | 完整的视觉推理地址，含 `/v1/chat/completions` |
| `NUTRISCAN_MODEL` | 服务暴露的模型名，例如部署的两库联合微调模型 |
| `NUTRISCAN_API_KEY` | 服务鉴权密钥，服务无需鉴权时省略 |
| `NUTRISCAN_PORT` | 本地端口，默认 8765 |

接口响应字段为 `calories`（kcal）、`mass`、`protein`、`carbs` 和 `fat`（g）。后端校验五项均为有限非负数。网页不保存照片，点击估算时后端会把照片转给配置的推理服务。

## 逐菜识别与历史

模型若返回 `dishes` 数组，网页会根据每道菜的 `name` 和 `box` 画出框，并放大显示该区域。`box` 使用相对于整张输入图的 0–1 坐标，顺序为 `[左, 上, 右, 下]`。每道菜可附带整餐协议的五项营养字段。

将 `NUTRISCAN_DISH_REGIONS=1` 设为启动环境变量，可让支持定位的视觉模型按此格式返回菜品。专用逐菜分割模型可以在推理服务中将掩膜外接矩形转换成相同的坐标。缺少有效框时，界面仍显示整餐数值。

历史记录通过 IndexedDB 保存照片及结果，仅当前浏览器、同一站点地址可访问。推理服务收到上传图片，但这个网页后端不在服务端保存历史。

真实餐图样例来自 Nutrition5k（Thames 等，CVPR 2021，CC BY 4.0），餐号 dish_1572464400，取自 YuryLee/NutriScan 演示包。


本地逐菜定位使用 [YOLOv8 FoodSeg103](https://huggingface.co/magnusdtd/yolov8-foodseg103) 的 ONNX 权重（首次启动下载约 15 MB）。普通上传图的分项数值按各框裁剪图的 ResNet-50 输出比例分配整餐预测，属于未经独立评测的近似值。只有一个框时仅展示类别和置信度。内置样例与上传图片使用相同的检测和回归流程。苹果杏仁蔬果盘来自 Nutrition5k dish_1558722103（CC BY 4.0）。
