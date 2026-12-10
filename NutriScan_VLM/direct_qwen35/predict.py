"""Generate all five nutritional totals directly from the overhead RGB photograph."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "ingredient_qwen35"))

import direct_protocol  # noqa: E402
from ingredient_qwen35.predict import main  # noqa: E402


if __name__ == "__main__":
    main(
        protocol=direct_protocol,
        output_root=ROOT,
        output_stem="direct",
        default_adapter=ROOT / "adapters" / "nutrition_lora",
        default_max_new_tokens=192,
        description=__doc__,
    )
