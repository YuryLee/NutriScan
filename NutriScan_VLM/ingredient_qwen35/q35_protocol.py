"""Shared Qwen3.5 single-image recipe for ingredient generation and fine-tuning."""

from pathlib import Path
import sys

from transformers import AutoProcessor

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from ingredient_pipeline.ingredient_prompt import PROMPT  # noqa: E402
from protocol import IMAGE_SIZE, prepare_image  # noqa: E402, F401


def load_processor(model_dir):
    return AutoProcessor.from_pretrained(
        model_dir, local_files_only=True, use_fast=True
    )


def render_prompt(processor, prompt=PROMPT):
    # Qwen2.5's template inserted this system message for the earlier experiment.
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a helpful assistant."}],
        },
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
        },
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if not text.endswith("<think>\n\n</think>\n\n"):
        raise ValueError("The assistant prefix did not close the empty thinking block")
    if text.count("<|image_pad|>") != 1 or text.count(prompt) != 1:
        raise ValueError("Expected one meal photograph and one task instruction")
    return text
