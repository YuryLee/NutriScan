# Adapted from YuryLee/NutriScan, docs/files/NutriScan_demo.zip, app.py
"""Serve NutriScan on loopback and run the author's ResNet-50 on new RGB photos."""
import hashlib
import io
import json
import os
import shutil
import tempfile
import threading
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms
from runtime_paths import REPO

ROOT = Path(__file__).resolve().parent
WEIGHT_NAME = "resnet50_nutrition_.pth"
SOURCE = ("https://raw.githubusercontent.com/Abdelrahman773/AI-food-image-analyzer-/"
          "da81803d735b32a5f24c89aaa14823432a71c700/backend/model/" + WEIGHT_NAME)
CHECKSUM = "6ab7e535e6a7ea67dfad7560dc8f4ac21389be3bdb8e632e955017f8fac30584"


def verify(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != CHECKSUM:
        raise ValueError("作者权重 SHA-256 校验失败，请重新下载。")


def weights_for(override):
    if override:
        verify(override)
        return override
    cache = Path.home() / ".cache" / "nutriscan" / WEIGHT_NAME
    candidates = [ROOT / WEIGHT_NAME, cache]
    candidates.extend(p / "NutriScan_baseline/reference/upstream/backend/model" / WEIGHT_NAME
                      for p in ROOT.parents[:4])
    for item in candidates:
        if item.is_file():
            verify(item)
            return item
    cache.parent.mkdir(parents=True, exist_ok=True)
    print("首次下载作者权重（94.4 MB）…", flush=True)
    with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with urllib.request.urlopen(SOURCE, timeout=90) as remote, tmp.open("wb") as local:
            shutil.copyfileobj(remote, local)
        verify(tmp)
        os.replace(tmp, cache)
    finally:
        tmp.unlink(missing_ok=True)
    return cache


class Estimator:
    def __init__(self, weights, *, joint=False):
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if joint:
            scaler = state
            self.fields = scaler["targets"]
            cfg = json.loads(weights.with_name("config.json").read_text())
            if (cfg["name"] != "r_mask" or not cfg["mask"] or state["epoch"] != 13
                    or cfg["protocol"] != "validation_only"
                    or any(cfg[k] != state[k] for k in ("targets", "mean", "scale"))):
                raise ValueError("Unexpected joint ResNet checkpoint")
            state = state["state_dict"]
        else:
            file = ROOT / "scaler.json"
            if not file.is_file():
                file = REPO / "NutriScan_baseline/reference/scaler.json"
            scaler = json.loads(file.read_text(encoding="utf-8"))
            self.fields = scaler["features"]
        self.mean, self.scale = np.array(scaler["mean"]), np.array(scaler["scale"])
        self.model = models.resnet50(weights=None)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, len(self.fields))
        self.model.load_state_dict(state)
        self.model.eval()
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.lock = threading.Lock()

    @torch.inference_mode()
    def predict(self, raw):
        with Image.open(io.BytesIO(raw)) as original:
            if original.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("支持 JPEG、PNG、WebP 图片。")
            if original.width * original.height > 32_000_000:
                raise ValueError("请将图片缩小到 3200 万像素以内。")
            image = ImageOps.exif_transpose(original).convert("RGB")
        tensor = self.preprocess(image).unsqueeze(0)
        with self.lock:
            output = self.model(tensor)[0].numpy()
        output = output * self.scale + self.mean
        return {k: float(v) for k, v in zip(self.fields, output)}
