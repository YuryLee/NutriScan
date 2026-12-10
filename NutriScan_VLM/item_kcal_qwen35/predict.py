"""Generate a list of foods and their energy contributions from each meal photo."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "ingredient_qwen35"))

import kcal_protocol  # noqa: E402
from ingredient_qwen35.predict import main  # noqa: E402


if __name__ == "__main__":
    main(
        protocol=kcal_protocol,
        output_root=ROOT,
        output_stem="item_kcal",
        default_max_new_tokens=768,
        description=__doc__,
    )
