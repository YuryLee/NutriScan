"""Create three paired local-image conditions for the prespecified visible-display audit."""

import csv
import hashlib
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
VLM = STUDY.parent
RGB = Path("/tmp/nutriscan_three_domain/scale_occlusion_images")
# Visual annotations selected with each EXIF-oriented image resized to height 345 px.
# Boxes surround the LCD digits and exclude the food. Right/bottom bounds are exclusive.
SCREEN = {
    2627: (89, 155, 149, 188),
    2638: (89, 207, 154, 244),
    2689: (91, 203, 157, 241),
    2733: (91, 233, 159, 273),
    2737: (51, 223, 121, 260),
    2779: (84, 196, 155, 234),
    2813: (57, 216, 124, 253),
    2841: (55, 213, 119, 253),
    2862: (70, 192, 136, 230),
    2874: (62, 189, 129, 224),
    2935: (95, 220, 164, 258),
    2981: (78, 209, 154, 249),
    2999: (99, 218, 173, 259),
    3081: (56, 241, 128, 281),
    3104: (60, 213, 122, 248),
    3121: (63, 209, 126, 245),
    3150: (46, 219, 103, 252),
    3172: (57, 248, 122, 286),
    3185: (53, 249, 118, 286),
    3188: (57, 236, 130, 275),
    3274: (54, 234, 120, 272),
}
COLOUR = (128, 128, 128)


def save_csv(name, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    with (VLM / "chinese_external/scale_audit.csv").open(newline="") as f:
        rated = {
            r["dish_id"]
            for r in csv.DictReader(f)
            if r["scale_visibility"] == "readable_scale_digits"
        }
    with (STUDY / "manifests/test_dfood_raw.csv").open(newline="") as f:
        samples = {r["dish_id"]: r for r in csv.DictReader(f) if r["dish_id"] in rated}
    assert set(samples) == {f"dfood_{n:06}" for n in SCREEN}
    inputs = {"original": [], "screen": [], "background": []}
    masks = []
    review = Image.new("RGB", (4 * 285, 6 * 245), "white")
    review_draw = ImageDraw.Draw(review)
    zoom = Image.new("RGB", (3 * 325, 7 * 105), "white")
    zoom_draw = ImageDraw.Draw(zoom)
    for i, (dish, row) in enumerate(sorted(samples.items())):
        source = Path(row["image_path"])
        image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
        width, height = image.size
        screen = tuple(round(c * height / 345) for c in SCREEN[int(dish.split("_")[1])])
        x1, y1, x2, y2 = screen
        # A matched rectangle on the tabletop immediately below the scale, same width, height, colour.
        y3 = min(height - (y2 - y1) - 1, y2 + round(16 * height / 345))
        back = (x1, y3, x2, y3 + y2 - y1)
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 < y3 < back[3] <= height
        masks.append(
            dict(
                dish_id=dish,
                width=width,
                height=height,
                screen_x1=x1,
                screen_y1=y1,
                screen_x2=x2,
                screen_y2=y2,
                control_x1=back[0],
                control_y1=back[1],
                control_x2=back[2],
                control_y2=back[3],
                rgb_fill="128 128 128",
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            )
        )
        for cond in inputs:
            ident = dish + "__" + cond
            folder = RGB / ident
            folder.mkdir(parents=True, exist_ok=True)
            dest = folder / "rgb.png"
            if cond == "original":
                if not dest.exists():
                    dest.symlink_to(source.resolve())
                assert dest.resolve() == source.resolve()
            else:
                modified = image.copy()
                box = screen if cond == "screen" else back
                modified.paste(COLOUR, box)
                modified.save(dest, compress_level=2)
            inputs[cond].append(
                {"dish_id": ident, "source_id": dish, "condition": cond}
            )
        preview = image.copy()
        pens = ImageDraw.Draw(preview)
        for box, color in [(screen, "#ef3647"), (back, "#0b7be4")]:
            pens.rectangle(box, outline=color, width=round(height / 120))
        preview.thumbnail((260, 223))
        rx = (i % 4) * 285
        ry = (i // 4) * 245
        review.paste(preview, (rx, ry + 17))
        review_draw.text((rx + 2, ry + 2), dish, fill="black")
        # Keep the entire source LCD and neighbouring food/table margins visible for manual inspection.
        xm, ym = round(height * 0.026), round(height * 0.013)
        crop = image.crop(
            (
                max(0, x1 - xm),
                max(0, y1 - ym),
                min(width, x2 + xm),
                min(height, y2 + ym),
            )
        )
        pen = ImageDraw.Draw(crop)
        pen.rectangle(
            (xm, ym, x2 - x1 + xm - 1, y2 - y1 + ym - 1),
            outline="red",
            width=round(height / 380),
        )
        crop.thumbnail((310, 85))
        cx = (i % 3) * 325
        cy = (i // 3) * 105
        zoom.paste(crop, (cx, cy + 15))
        zoom_draw.text((cx + 2, cy), dish, fill="black")
    save_csv("mask_coordinates.csv", masks)
    save_csv(
        "conditions.csv",
        [row for cond in ("original", "screen", "background") for row in inputs[cond]],
    )
    review.save(HERE / "mask_review.jpg", quality=87)
    zoom.save(HERE / "screen_detail_review.jpg", quality=91)


if __name__ == "__main__":
    main()
