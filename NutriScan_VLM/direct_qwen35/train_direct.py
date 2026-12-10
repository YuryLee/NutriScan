"""Fine-tune Qwen3.5-9B to predict whole-meal totals from an overhead photo."""

from pathlib import Path
import sys

from direct_protocol import PROMPT

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ingredient_qwen35"))
from train_ingredients import main  # noqa: E402


if __name__ == "__main__":
    main(
        prompt=PROMPT, instruction_data=None, experiment=HERE, adapter="nutrition_lora"
    )
