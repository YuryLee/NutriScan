"""GPU worker for the direct and per-food RGB Qwen checkpoints."""

import copy
from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime_paths import REPO, DATA, RUN

os.environ.update(
    NUTRI_DATA=str(DATA),
    NUTRI_RUN=str(RUN),
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
)
sys.path[:0] = [
    str(REPO / "cafe_study"),
    str(REPO),
    str(DATA / "NutriScan_VLM/ingredient_qwen35/runtime"),
]

# Reserve stdout for replies to the parent. Never print inputs or generated text.
reply = sys.stdout
sys.stdout = sys.stderr
import torch
import peft
from cohort import digest, FIELDS
from vision import BASE_MODEL, load_processor, batch, prepare_image, model_load
from train_qwen import load_weights
from evaluate_qwen import generate
from eval_items import generate as generate_items
from items_protocol import PROMPT as ITEMS_PROMPT
from predict_items import decode

EPOCHS = {"q_mask": 13, "q_items": 5}


class Qwen:
    def __init__(self):
        self.proc = load_processor(BASE_MODEL)
        self.proc.tokenizer.padding_side = "left"
        self.device = torch.device("cuda:0")
        self.base = model_load(self.device).requires_grad_(False)
        self.variants = {"q_zero": self.base}
        self.adapters = {}

    def load_variant(self, key):
        epoch = EPOCHS[key]
        folder = RUN / "models" / key
        cfg = json.loads((folder / "config.json").read_text())
        result = json.loads((folder / "evaluated.json").read_text())
        sel = result["selection"]
        weights = RUN / "selected_weights" / f"{key}_epoch_{epoch:02d}.pt"
        if (
            sel["epoch"] != epoch
            or sel["criterion"] != "validation_only"
            or sel["name"] != key
            or cfg["variant"] != key
            or cfg["task"] != "joint"
            or sel["lock"] != cfg["split_lock"]
            or (key == "q_items" and cfg["prompt"] != ITEMS_PROMPT)
            or not cfg["mask"]
            or cfg["mode"] != "full"
            or digest(BASE_MODEL / "config.json") != cfg["base_sha256"]
            or digest(weights) != result["sha256"]
        ):
            raise RuntimeError("Unexpected validation checkpoint")
        # Keep the original network untouched, including non-persistent vision
        # buffers. Only the read-only language weights share GPU storage.
        shared = {
            id(p): p
            for n, p in self.base.named_parameters()
            if not n.startswith("model.visual.")
        }
        net = copy.deepcopy(self.base, shared)
        wrapped = peft.get_peft_model(
            net,
            peft.LoraConfig(
                r=cfg["lora_r"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=0.0,
                bias="none",
                target_modules=cfg["target"],
                task_type="CAUSAL_LM",
            ),
        )
        net.model.visual.float().requires_grad_(True)
        params = {name: p for name, p in net.named_parameters() if p.requires_grad}
        if any(
            set(params.values()).intersection(other.parameters())
            for other in self.variants.values()
        ):
            raise RuntimeError("Trainable parameters must be independent")
        load_weights(params, weights)
        self.adapters[key] = wrapped.eval().requires_grad_(False)
        self.variants[key] = net
        torch.cuda.empty_cache()

    def predict(self, key, raw):
        photo = prepare_image(io.BytesIO(raw))
        if key not in self.variants:
            self.load_variant(key)
        if key == "q_items":
            group = (["meal"], dict(batch(self.proc, [photo], ITEMS_PROMPT)))
            # The offline evaluator prints its first answer. Suppress that diagnostic
            # so a user's food list never enters the service journal.
            with redirect_stdout(io.StringIO()):
                (row,) = generate_items(
                    self.variants[key], self.proc, [group], self.device, 1
                )
            items, result = decode(row)
            if result != "ok":
                return {"error": "invalid_items"}
            return {"items": list(items.items())}
        group = (["meal"], dict(batch(self.proc, [photo])))
        (prediction,) = generate(self.variants[key], self.proc, [group], self.device)
        if not all(
            type(prediction[f]) in (float, int)
            and math.isfinite(prediction[f])
            and prediction[f] >= 0
            for f in FIELDS
        ):
            return {"error": "invalid_output"}
        return {f: prediction[f] for f in FIELDS}


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    engine = Qwen()
    for line in sys.stdin.buffer:
        key, length = line.decode("ascii").strip().split()
        size = int(length)
        if not 0 < size <= 10 * 1024 * 1024:
            break
        data = sys.stdin.buffer.read(size)
        if len(data) != size:
            break
        try:
            result = engine.predict(key, data)
        except (OSError, ValueError, SyntaxError):
            result = {"error": "invalid_image"}
        del data
        print(json.dumps(result, allow_nan=False), file=reply, flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # Ctrl+C at a local terminal also reaches the GPU subprocess.
        pass
