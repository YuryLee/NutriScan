"""Fit an ingredient-kcal LoRA from the original Qwen3.5-9B base."""

from pathlib import Path
import sys

from kcal_prompt import PROMPT

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ingredient_qwen35"))
from train_ingredients import main  # noqa: E402


if __name__ == "__main__":
    main(
        prompt=PROMPT,
        instruction_data=HERE / "training_data.json",
        experiment=HERE,
        adapter="item_kcal_lora",
    )
