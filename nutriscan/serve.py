"""Isolated HTTP entrypoint for the NutriScan team app. No upload files or history stored here."""

import asyncio
import io
import os
import json
from pathlib import Path
import sys
from contextlib import asynccontextmanager, suppress
from concurrent.futures import ThreadPoolExecutor

# The GPU worker uses isolated Python, with an optional local dependency directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime_paths import ROOT, REPO, RUN

sys.path.append(str(REPO))
if os.getenv("NUTRISCAN_VENDOR"):
    sys.path.insert(0, os.environ["NUTRISCAN_VENDOR"])
import uvicorn
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.middleware.trustedhost import TrustedHostMiddleware
import server as demo
from regions import load_detector, locate
from resnet import Estimator, Image, torch, weights_for
from gpu import Worker, WorkerError
from nutrition import calculate
from report import MODELS as ALL_MODELS, benchmarks

BIND = os.environ.get("NUTRISCAN_BIND", "127.0.0.1")
PORT = int(os.environ.get("NUTRISCAN_PORT", "8765"))
POOL = ThreadPoolExecutor(max_workers=1)
MAX_PENDING = 6
slots = asyncio.BoundedSemaphore(MAX_PENDING)
gpu_slots = asyncio.BoundedSemaphore(3)
worker = Worker()
comparison = benchmarks()
CPU_ONLY = os.environ.get("NUTRISCAN_CPU_ONLY") == "1"
MODELS = {k: v for k, v in ALL_MODELS.items() if not CPU_ONLY or k.startswith("r_")}
DEFAULT = "r_mask" if CPU_ONLY else "q_mask"
headers = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; font-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    "Cache-Control": "no-store",
}


def payload(obj, code=200):
    return JSONResponse(obj, status_code=code, headers=headers)


def problem(code, msg):
    return payload({"error": msg}, code)


async def status(request):
    return payload(
        {
            "configured": True,
            "model": MODELS[DEFAULT],
            "default_model": DEFAULT,
            "models": MODELS,
            "benchmark_models": ALL_MODELS,
            "qwen_ready": worker.ready,
            "benchmarks": comparison,
        }
    )


@asynccontextmanager
async def lifespan(app):
    monitor = asyncio.create_task(worker.monitor_idle())
    try:
        yield
    finally:
        monitor.cancel()
        with suppress(asyncio.CancelledError):
            await monitor
        await worker.stop()
        POOL.shutdown(wait=False, cancel_futures=True)


def validate_image(data):
    with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as picture:
        if picture.width * picture.height > 32_000_000:
            raise ValueError("oversized image")
        picture.load()


async def estimate(key, data):
    loop = asyncio.get_running_loop()
    meal = None
    if key in ("q_mask", "q_zero", "q_items"):
        if gpu_slots.locked():
            return problem(429, "Qwen 队列已满，请稍后重试或选择 ResNet-50。")
        async with gpu_slots:
            await loop.run_in_executor(POOL, validate_image, data)
            meal = await worker.predict(key, data)
            if meal.get("error") == "invalid_items":
                return problem(422, "Qwen 未返回完整的食物和克数，请换一张清晰的餐照。")
            if meal.get("error") == "invalid_output":
                return problem(
                    422, "Qwen 未给出完整的五项营养值，请换一张清晰的餐照或切换模型。"
                )
            if "error" in meal:
                return problem(400, "无法读取图片，请更换照片。")
        if key == "q_items":
            # This checkpoint predicts a list of foods and grams, without boxes.
            # Both the item details and the totals come from the same table.
            try:
                return item_response(meal.get("items"))
            except ValueError:
                return problem(422, "Qwen 返回的食物或克数无效，请换一张清晰的餐照。")
    # The selected model predicts the meal. YOLO + crop regression provide
    # relative shares only, never replacements for a failed Qwen inference.
    regressor = demo.estimator if key == "r_author" else joint
    result = await loop.run_in_executor(
        POOL, demo.local_prediction, data, regressor, meal
    )
    result.update(model_id=key, model=MODELS[key], crop_model="ResNet-50")
    return payload(result)


def item_response(items):
    return payload(
        dict(model_id="q_items", model=MODELS["q_items"], **calculate(items))
    )


async def recalculate(request):
    """An edit needs only the revised names and grams. No second image upload."""
    if request.headers.get("sec-fetch-site") == "cross-site":
        return problem(403, "请从本页修改。")
    if (
        request.headers.get("content-type", "").split(";")[0].strip().lower()
        != "application/json"
    ):
        return problem(415, "请提交食物和克数。")
    try:
        size = int(request.headers.get("content-length", "0"))
        if not 0 < size <= 32768:
            return problem(413, "食物清单过长或为空。")
        content = await asyncio.wait_for(request.body(), timeout=10)
        return item_response(json.loads(content))
    except (asyncio.TimeoutError, ClientDisconnect):
        return problem(408, "提交超时，请重试。")
    except (ValueError, RecursionError, OverflowError):
        return problem(400, "请填写有效的食物名称和克数，每项最多 10000 克。")


async def infer(request):
    key = request.query_params.get("model", DEFAULT)
    if key not in MODELS:
        return problem(400, "请从列表选择推理模型。")
    if request.headers.get("sec-fetch-site") == "cross-site":
        return problem(403, "请从本页上传。")
    name = request.headers.get("content-type", "").split(";")[0].lower()
    if name not in ("image/webp", "image/jpeg", "image/png"):
        return problem(415, "请上传 JPG、PNG 或 WebP 照片。")
    try:
        size = int(request.headers.get("content-length", "0"))
    except ValueError:
        size = 0
    if not 0 < size <= demo.MAX_BYTES:
        return problem(413, "请上传 10 MB 以内的照片。")
    if slots.locked():
        return problem(429, "当前使用人数较多，请稍后重试。")
    async with slots:
        try:
            data = await asyncio.wait_for(request.body(), timeout=35)
        except (ClientDisconnect, asyncio.TimeoutError):
            return problem(408, "上传超时，请重试。")
        if len(data) != size or not demo.supported_image(data, name):
            return problem(415, "照片格式不正确。")
        try:
            return await estimate(key, data)
        except WorkerError as exc:
            return problem(503, str(exc))
        except (asyncio.TimeoutError, ConnectionError):
            return problem(503, "Qwen 暂时不可用，请稍后重试或选择 ResNet-50。")
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            return problem(400, "请使用 3200 万像素以内的有效照片。")
        except Exception as exc:
            print("Inference failure:", type(exc).__name__, flush=True)
            return problem(500, "估算遇到问题，请换一张照片重试。")


async def static(request):
    item = assets.get(request.url.path)
    if not item:
        return problem(404, "页面不存在。")
    data, mime = item
    return Response(data, headers={**headers, "content-type": mime})


def build_app():
    global assets, joint
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    demo.Image, demo.locate = Image, locate
    author = ROOT / ".model/weights.pth"
    demo.estimator = Estimator(weights_for(author if author.is_file() else None))
    joint = Estimator(RUN / "models/r_mask/best.pt", joint=True)
    demo.detector = load_detector()
    assets = {
        k: ((demo.STATIC / path).read_bytes(), mime)
        for k, (path, mime) in demo.ASSETS.items()
    }
    demo.local_prediction(assets["/fruit.png"][0])
    demo.local_prediction(assets["/fruit.png"][0], joint)
    app = Starlette(
        debug=False,
        lifespan=lifespan,
        routes=[
            Route("/api/status", status),
            Route("/api/estimate", infer, methods=["POST"]),
            Route("/api/recalculate", recalculate, methods=["POST"]),
            Route("/{path:path}", static),
        ],
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[BIND, "localhost"])
    return app


def run(app):
    uvicorn.run(
        app,
        host=BIND,
        port=PORT,
        access_log=False,
        server_header=False,
        proxy_headers=False,
        limit_concurrency=48,
        timeout_keep_alive=5,
        ws="none",
    )


if __name__ == "__main__":
    run(build_app())
