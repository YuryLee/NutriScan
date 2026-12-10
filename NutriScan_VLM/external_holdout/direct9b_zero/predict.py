"""Run the whole-meal Qwen3.5-9B protocol with the unmodified base model."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "ingredient_qwen35")]
from direct_qwen35 import direct_protocol
from ingredient_qwen35.predict import main


if __name__ == "__main__":
    if any(arg.partition("=")[0] == "--adapter" for arg in sys.argv[1:]):
        raise SystemExit("This zero-shot run requires the base model alone.")
    main(
        protocol=direct_protocol,
        default_adapter=None,
        default_max_new_tokens=192,
        output_root=HERE,
        output_stem="direct",
        description=__doc__,
    )
