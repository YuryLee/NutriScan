"""Build a portable source ZIP for local inference without credentials or checkpoints."""

import argparse
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = """
start.py start-windows.bat start.command requirements-qwen.txt
nutriscan/README.md nutriscan/GUIDE.md nutriscan/LOCAL.txt nutriscan/requirements.txt
nutriscan/requirements-server.txt nutriscan/requirements-local.txt nutriscan/weights_manifest.json
nutriscan/gpu.py nutriscan/nutrition.py nutriscan/qwen_worker.py nutriscan/regions.py
nutriscan/report.py nutriscan/resnet.py nutriscan/runtime_paths.py nutriscan/serve.py
nutriscan/server.py nutriscan/fetch_models.py nutriscan/tests/test_demo.py
nutriscan/static/index.html nutriscan/static/style.css nutriscan/static/app.js
nutriscan/static/dfood_002629.webp nutriscan/static/dfood_003056.webp nutriscan/static/dfood_003121.webp
nutriscan/static/dish_1558637932.webp nutriscan/static/dish_1562784388.webp
nutriscan/static/dish_1564675157.webp nutriscan/static/dish_1572988785.png
nutriscan/static/dish_1573760187.webp nutriscan/static/fruit.png nutriscan/static/meal.png
nutriscan/static/hero.png docs/assets/mark.svg docs/assets/dm.woff2 docs/assets/meal-export.js docs/files/DM-Sans-OFL.txt
NutriScan_baseline/reference/scaler.json NutriScan_baseline/reference/upstream_manifest.json
NutriScan_VLM/ingredient_qwen35/source_manifest.json
NutriScan_VLM/ingredient_pipeline/ingredient_prompt.py
NutriScan_VLM/ingredient_qwen35/q35_protocol.py NutriScan_VLM/ingredient_qwen35/train_ingredients.py
NutriScan_VLM/protocol.py NutriScan_VLM/scripts/evaluate.py NutriScan_VLM/scripts/train_lora.py
NutriScan_VLM/rgbd_qwen35/predict.py cafe_study/cohort.py cafe_study/vision.py
cafe_study/extensions.py cafe_study/criteria.py cafe_study/masked_inputs.py cafe_study/extra_views.py
cafe_study/predict_items.py cafe_study/items_protocol.py cafe_study/train_qwen.py
cafe_study/evaluate_qwen.py cafe_study/eval_items.py cafe_study/demo_matched.py
cafe_study/holdout_results/demo_matched.csv cafe_study/holdout_results/scale.csv
cafe_study/holdout_results/matched.csv cafe_study/holdout_results/extension.csv
""".split()


def build(destination):
    with ZipFile(destination, "w") as bundle:
        for path in sorted(INCLUDE):
            name = "README.txt" if path == "nutriscan/LOCAL.txt" else path
            info = ZipInfo("NutriScan-Local/" + name)
            info.create_system = 3
            info.external_attr = (0o100755 if path == "start.command" else 0o100644) << 16
            data = (ROOT / path).read_bytes()
            if path == "start-windows.bat" or name == "README.txt":
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                if name == "README.txt":
                    data = b"\xef\xbb\xbf" + data
            bundle.writestr(info, data, compress_type=ZIP_DEFLATED)
    print(destination, len(INCLUDE), destination.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zip", type=Path, nargs="?", default=ROOT / "docs/files/NutriScan-Local.zip")
    build(p.parse_args().zip)
