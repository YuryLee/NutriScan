"""Locate food with the FoodSeg103 YOLOv8 export and estimate individual crops."""
import hashlib
import io
from pathlib import Path
import tempfile
import urllib.request

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

URL = "https://huggingface.co/magnusdtd/yolov8-foodseg103/resolve/cd5730d1f55638b304a9ec249931301e069d3f88/yolov8_foodseg103.onnx"
SHA256 = "d81ba2e44c45cead8c20581f2185928fa1a33fbf0e8643fbce4bdf476df201c5"
NAMES = """背景 糖果 蛋挞 薯条 巧克力 饼干 爆米花 布丁 冰淇淋 奶酪或黄油 蛋糕 葡萄酒 奶昔 咖啡 果汁 牛奶 茶
杏仁 红豆 腰果 蔓越莓干 大豆 核桃 花生 鸡蛋 苹果 枣 杏 牛油果 香蕉 草莓 樱桃 蓝莓 树莓 芒果 橄榄 桃 柠檬 梨 无花果 菠萝 葡萄 猕猴桃 甜瓜 橙子 西瓜
牛排 猪肉 鸡鸭肉 香肠 炸肉 羊肉 酱汁 螃蟹 鱼肉 贝类 虾 汤 面包 玉米 汉堡 披萨 花卷或包子 馄饨或饺子 意面 面条 米饭 馅饼 豆腐
茄子 土豆 大蒜 花椰菜 番茄 海带 海苔 葱 油菜 姜 秋葵 生菜 南瓜 黄瓜 白萝卜 胡萝卜 芦笋 竹笋 西兰花 芹菜 香菜或薄荷 荷兰豆 卷心菜 豆芽 洋葱 辣椒 青豆 四季豆 杏鲍菇 香菇 金针菇 平菇 白蘑菇 沙拉 其他食材""".split()


def load_detector():
    path = Path(__file__).with_name(".model") / "food.onnx"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=90) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("食物检测权重下载不完整")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(content)
        Path(tmp.name).replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("食物检测权重校验失败")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def overlaps(box, other):
    left, top = np.maximum(box[:2], other[:2])
    right, bottom = np.minimum(box[2:], other[2:])
    intersection = max(0, right - left) * max(0, bottom - top)
    union = np.prod(box[2:] - box[:2]) + np.prod(other[2:] - other[:2]) - intersection
    return intersection > .5 * union


def locate(raw, detector, estimator):
    with Image.open(io.BytesIO(raw)) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    size = 768
    scaled = ImageOps.contain(image, (size, size), Image.Resampling.BILINEAR)
    offset = ((size - scaled.width) // 2, (size - scaled.height) // 2)
    padded = Image.new("RGB", (size, size), (114, 114, 114))
    padded.paste(scaled, offset)
    tensor = np.asarray(padded, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    predictions = detector.run(None, {detector.get_inputs()[0].name: tensor})[0][0].T
    scores = predictions[:, 4:4 + len(NAMES)]
    confidence = scores.max(axis=1)
    found = []
    for index in np.argsort(-confidence):
        if confidence[index] < .18 or len(found) == 12:
            break
        category = int(scores[index].argmax())
        if category in (0, 103):
            continue
        x, y, width, height = predictions[index, :4]
        corners = np.array([x-width/2, y-height/2, x+width/2, y+height/2])
        box = np.clip((corners - offset * 2) / (scaled.size * 2), 0, 1)
        if min(box[2:] - box[:2]) < .04 or any(overlaps(box, b) for b, _ in found):
            continue
        patch = image.crop(tuple(box * (image.size * 2)))
        buffer = io.BytesIO()
        patch.thumbnail((512, 512))
        patch.save(buffer, 'PNG')
        values = estimator.predict(buffer.getvalue())
        values["carbs"] = values.pop("carb")
        values = {k: v for k, v in values.items() if np.isfinite(v) and v >= 0}
        found.append((box, dict(values, name=NAMES[category], box=box.tolist(), confidence=float(confidence[index]))))
    return [dish for _, dish in found]
