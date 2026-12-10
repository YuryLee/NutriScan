"""Image and text protocol for direct Qwen3.5 whole-meal estimates."""

from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from ingredient_qwen35.q35_protocol import load_processor, render_prompt as render_qwen  # noqa: E402, F401
from protocol import FIELDS, IMAGE_SIZE, PROMPT, prepare_image  # noqa: E402, F401


def render_prompt(processor):
    return render_qwen(processor, PROMPT)
