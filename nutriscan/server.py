"""Serve the NutriScan classroom demo and proxy image inference."""
import base64
import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from report import MODELS, benchmarks
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

STATIC = Path(__file__).with_name("static")
ENDPOINT = os.environ.get("NUTRISCAN_ENDPOINT", "")
MODEL = os.environ.get("NUTRISCAN_MODEL", "")
KEY = os.environ.get("NUTRISCAN_API_KEY", "")
MAX_BYTES = 10 * 1024 * 1024
DISH_REGIONS = os.environ.get("NUTRISCAN_DISH_REGIONS") == "1"
FIELDS = ("calories", "mass", "protein", "carbs", "fat")
# In the repository, share the showcase's original logo and typeface.
BRAND = Path(__file__).resolve().parent.parent / "docs" / "assets"
if not (BRAND / "mark.svg").is_file():
    BRAND = STATIC

ASSETS = {
    "/mark.svg": (BRAND / "mark.svg", "image/svg+xml"),
    "/dm.woff2": (BRAND / "dm.woff2", "font/woff2"),
    "/meal-export.js": (BRAND / "meal-export.js", "text/javascript; charset=utf-8"),
    "/hero.png": ("hero.png", "image/png"),
    "/fruit.png": ("fruit.png", "image/png"),
    "/meal.png": ("meal.png", "image/png"),
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
for pattern, mime in (("dish_*.png", "image/png"), ("dish_*.webp", "image/webp"), ("dfood_*.webp", "image/webp")):
    for photo in STATIC.glob(pattern):
        ASSETS["/" + photo.name] = (photo.name, mime)

PROMPT = (
    "Estimate nutrition for the entire visible meal from this single RGB photo. "
    "Return only a JSON object with calories (kcal), mass (g), protein (g), "
    "carbs (g), and fat (g). Use finite non-negative numbers. "
    "If the image has no identifiable meal, return {\"error\":\"no_meal\"}."
)


DISH_PROMPT = (
    " Also include a dishes array with one entry per identifiable dish. Each entry "
    "has a short Simplified Chinese name, a box [x_min,y_min,x_max,y_max] normalized "
    "to 0–1 against the entire input image (origin top left), and the same five "
    "nutrition fields for that dish. Omit dishes whose region cannot be located."
)


def valid_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def normalize_dishes(items):
    dishes = []
    if not isinstance(items, list):
        return dishes
    for item in items[:20]:
        if not isinstance(item, dict):
            continue
        name, box = item.get("name"), item.get("box")
        if not isinstance(name, str) or not name.strip() or not isinstance(box, list) or len(box) != 4:
            continue
        if not all(valid_number(value) and value <= 1 for value in box):
            continue
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        dish = {"name": name.strip()[:80], "box": box}
        dish.update({field: item[field] for field in FIELDS if valid_number(item.get(field))})
        dishes.append(dish)
    return dishes


def supported_image(data, mime):
    return {
        "image/jpeg": data.startswith(b"\xff\xd8\xff"),
        "image/png": data.startswith(b"\x89PNG\r\n\x1a\n"),
        "image/webp": data.startswith(b"RIFF") and data[8:12] == b"WEBP",
    }.get(mime, False)


def estimate(data, mime):
    image_url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": PROMPT + (DISH_PROMPT if DISH_REGIONS else "")},
        ]}],
        "temperature": 0,
    }
    headers = {"Content-Type": "application/json"}
    if KEY:
        headers["Authorization"] = f"Bearer {KEY}"
    request = Request(ENDPOINT, data=json.dumps(payload).encode(), headers=headers)
    with urlopen(request, timeout=120) as response:
        content = json.load(response)["choices"][0]["message"]["content"].strip()
    if content.startswith("```") and content.endswith("```"):
        content = content.split("\n", 1)[-1][:-3].strip()
    prediction = json.loads(content)
    if isinstance(prediction, dict) and prediction.get("error") == "no_meal":
        return None
    values = {field: prediction[field] for field in FIELDS}
    if any(not valid_number(value) for value in values.values()):
        raise ValueError("Invalid nutrition values")
    values["dishes"] = normalize_dishes(prediction.get("dishes"))
    return values


def local_prediction(data, regressor=None, meal=None):
    regressor = regressor or estimator
    try:
        values = regressor.predict(data) if meal is None else dict(meal)
    except (OSError, ValueError, Image.DecompressionBombError):
        raise ValueError("无法读取照片，请使用 3200 万像素以内的 JPG、PNG 或 WebP。") from None
    values["carbs"] = values.pop("carb")
    if not all(math.isfinite(values[field]) for field in FIELDS):
        raise ValueError("模型输出无效，请更换照片。")
    dishes = locate(data, detector, regressor)
    # Crop regression is scale-sensitive. Only use relative scores to allocate
    # the whole-plate estimate between detected regions.
    for field in FIELDS:
        total = sum(dish.get(field, 0) for dish in dishes)
        for dish in dishes:
            if field in dish and total > 0 and len(dishes) > 1:
                dish[field] *= max(0, values[field]) / total
            else:
                dish.pop(field, None)
    return {**values, "model": "ResNet-50", "dishes": dishes, "regions": "detector"}


estimator = None


class Handler(BaseHTTPRequestHandler):
    def send_body(self, code, body, mime):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, code, payload):
        self.send_body(code, json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/status":
            key = "r_author" if estimator else "remote"
            label = MODELS[key] if estimator else MODEL
            self.send_json(200, {"configured": bool(estimator or (ENDPOINT and MODEL)),
                                 "model": label, "models": {key: label}, "default_model":key,
                                 "benchmarks": benchmarks(), "benchmark_models": MODELS})
        elif path in ASSETS:
            filename, mime = ASSETS[path]
            self.send_body(200, (STATIC / filename).read_bytes(), mime)
        else:
            self.send_json(404, {"error": "页面不存在。"})

    def do_POST(self):
        request = urlsplit(self.path)
        if request.path != "/api/estimate":
            self.send_json(404, {"error": "接口不存在。"})
            return
        key = "r_author" if estimator else "remote"
        if parse_qs(request.query).get("model",[key]) != [key]:
            self.send_json(400, {"error":"此实例未启用该模型。"})
            return
        if estimator is None and not (ENDPOINT and MODEL):
            self.send_json(503, {"error": "尚未配置模型推理服务。"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES:
            self.send_json(400, {"error": "照片大小须在 0 至 10 MB 之间。"})
            return
        mime = self.headers.get_content_type()
        data = self.rfile.read(length)
        if not supported_image(data, mime):
            self.send_json(415, {"error": "请上传 JPG、PNG 或 WebP 照片。"})
            return
        if estimator is not None:
            try:
                self.send_json(200, dict(local_prediction(data), model_id=key, model=MODELS[key]))
            except ValueError as error:
                self.send_json(400, {"error": str(error)})
            return
        try:
            prediction = estimate(data, mime)
        except (HTTPError, URLError, TimeoutError):
            self.send_json(502, {"error": "推理服务暂时不可用，请检查模型服务后重试。"})
            return
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
            self.send_json(502, {"error": "模型未返回有效的五项数值，请重试。"})
            return
        if prediction is None:
            self.send_json(422, {"error": "未能识别餐食，请换一张清晰的餐盘照片。"})
            return
        self.send_json(200, dict(prediction, model_id=key, model=MODEL, regions="remote"))


if __name__ == "__main__":
    if not (ENDPOINT and MODEL):
        from resnet import Estimator, Image, torch, weights_for
        from regions import load_detector, locate

        detector = load_detector()

        torch.set_num_threads(2)
        weights = Path(__file__).with_name(".model") / "weights.pth"
        estimator = Estimator(weights_for(weights if weights.exists() else None))
    port = int(os.environ.get("NUTRISCAN_PORT", "8765"))
    print(f"NutriScan http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
