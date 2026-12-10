"""Qwen3.5 input protocol for estimating per-ingredient kilocalories."""

from pathlib import Path
import sys

from kcal_prompt import PROMPT

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from ingredient_qwen35.q35_protocol import load_processor, render_prompt as render_qwen  # noqa: E402, F401
from protocol import IMAGE_SIZE, prepare_image  # noqa: E402, F401


def render_prompt(processor):
    return render_qwen(processor, PROMPT)
