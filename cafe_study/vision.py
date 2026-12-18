"""Cache training features only through frozen blocks. Test images use the full network."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import Qwen3_5ForConditionalGeneration

from cohort import VLM, RUN, IMAGES, load, dump, digest, manifest

sys.path[:0] = [str(VLM / "ingredient_qwen35"), str(VLM), str(VLM / "scripts")]
from protocol import prepare_image, PROMPT  # noqa: E402
from q35_protocol import load_processor, render_prompt  # noqa: E402

BASE_MODEL = VLM / "ingredient_qwen35/base_model"
CACHE = RUN / "vision"


def model_load(device):
    return Qwen3_5ForConditionalGeneration.from_pretrained(
        BASE_MODEL,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
    ).eval()


def get_image(k):
    return prepare_image(IMAGES / k / "rgb.png")


def batch(proc, images, prompt=PROMPT):
    query = render_prompt(proc, prompt)
    result = proc(
        text=[query] * len(images),
        images=images,
        return_mm_token_type_ids=True,
        return_tensors="pt",
        padding=True,
    )
    assert (result.image_grid_thw == torch.tensor([1, 20, 20])).all()
    assert (result.input_ids.eq(proc.image_token_id).sum(1) == 100).all()
    return result


def pixels():
    """Materialize processor outputs before the first learned visual operation."""
    torch.set_num_threads(2)
    proc = load_processor(BASE_MODEL)
    ids = [row["dish_id"] for row in load("train")]
    CACHE.mkdir(exist_ok=True)
    data = torch.empty(len(ids), 400, 1536, dtype=torch.bfloat16)
    with ThreadPoolExecutor(6) as pool:
        for i in range(0, len(ids), 16):
            keys = ids[i : i + 16]
            out = batch(proc, list(pool.map(get_image, keys)))
            data[i : i + len(keys)].copy_(
                out.pixel_values.reshape(len(keys), 400, 1536)
            )
            if i % 512 == 0:
                print("pixels", i + len(keys), flush=True)
    assert torch.isfinite(data.flatten(1)[:4]).all()
    path = CACHE / "pixels.pt"
    torch.save({"pixels": data, "ids": ids}, path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)
    dump(
        CACHE / "pixels.json",
        dict(
            train_sha256=digest(manifest("train")),
            base_sha256=digest(BASE_MODEL / "config.json"),
            samples=len(ids),
            preprocessing="RGB 336 pad to 320, processor pixel_values before patch_embed",
            grid=[1, 20, 20],
            sha256=digest(path),
        ),
    )
    print("ready", path, len(ids), flush=True)


@torch.no_grad()
def cache():
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    proc = load_processor(BASE_MODEL)
    print("loading frozen encoder", flush=True)
    model = model_load(device)
    tower = model.model.visual
    assert len(tower.blocks) == 27 and not tower.config.deepstack_visual_indexes
    rows = load("train")
    keys = [r["dish_id"] for r in rows]
    CACHE.mkdir(exist_ok=True)
    bsz = 16
    hidden = {}

    def grab(mod, args, kw):
        hidden["early"] = args[0]
        hidden["positions"] = kw["position_embeddings"]

    handle = tower.blocks[23].register_forward_pre_hook(grab, with_kwargs=True)
    accumulated = {
        k: torch.empty(len(keys), 400, 1152, dtype=torch.bfloat16)
        for k in ["early", "late"]
    }
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(keys), bsz):
            images = list(pool.map(get_image, keys[i : i + bsz]))
            ins = batch(proc, images).to(device)
            out = tower(
                ins.pixel_values.bfloat16(),
                grid_thw=ins.image_grid_thw,
                return_dict=True,
            )
            if i == 0:
                print(
                    "vision feature shapes",
                    hidden["early"].shape,
                    out.last_hidden_state.shape,
                    flush=True,
                )
                pos = tuple(v[:400].cpu().clone() for v in hidden["positions"])
                assert all(
                    torch.equal(v[:400], v[400:800]) for v in hidden["positions"]
                )
                assert torch.equal(
                    tower.merger(out.last_hidden_state), out.pooler_output
                )
            for k, value in (
                ("early", hidden["early"]),
                ("late", out.last_hidden_state),
            ):
                assert value.dtype == torch.bfloat16 and torch.isfinite(value).all()
                accumulated[k][i : i + bsz].copy_(value.view(len(images), 400, 1152))
            if i % 320 == 0:
                print("features", i + len(images), flush=True)
    handle.remove()
    for k in accumulated:
        p = CACHE / (k + ".pt")
        torch.save(
            dict(features=accumulated[k], positions=pos, ids=keys),
            p.with_suffix(".part"),
        )
        p.with_suffix(".part").replace(p)
    dump(
        CACHE / "ready.json",
        dict(
            train_sha256=digest(manifest("train")),
            samples=len(keys),
            base_sha256=digest(BASE_MODEL / "config.json"),
            layers=[23, 27],
            preprocessing="RGB 336 pad to 320, 100 tokens",
        ),
    )
    print("completed", len(keys), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pixels",
        action="store_true",
        help="Prepare only the RGB inputs for full visual fine-tuning.",
    )
    if parser.parse_args().pixels:
        pixels()
    else:
        cache()
