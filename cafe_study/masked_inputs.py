"""DFood-TJ display occlusion, always applied at native resolution before preprocessing."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
from PIL import Image, ImageOps

from cohort import dump, digest, read, save_csv
from extensions import EXT, DF, MASKED, rows, image_path, path_of

ANNOTATIONS = Path(__file__).with_name("dfood_displays.csv")
PAIRS = {
    "cafe1": ("val", "cafe1"),
    "cafe2": ("cafe2_val", "cafe2"),
    "dfood": ("df_val", "df_test"),
}
N = dict(cafe1=649, cafe2=228, dfood=477)
FILL = (128, 128, 128)


@lru_cache(maxsize=1)
def marks():
    data = read(ANNOTATIONS)
    assert len(data) == len({r["dish_id"] for r in data}) == 2140
    return {
        r["dish_id"]: tuple(int(r[k]) for k in ("cx", "cy", "width", "height"))
        if r["cx"]
        else None
        for r in data
    }


def region(key, size):
    """Coordinates are percentages on a square centered on the native image. Right and bottom exclusive."""
    box = marks()[key]
    if box is None:
        return None
    w, h = size
    side = max(w, h)
    cx, cy, bw, bh = box
    x0 = (side * (2 * cx - bw - 100) + 100 * w) // 200
    y0 = (side * (2 * cy - bh - 100) + 100 * h) // 200
    x1 = (side * (2 * cx + bw - 100) + 100 * w + 199) // 200
    y1 = (side * (2 * cy + bh - 100) + 100 * h + 199) // 200
    box = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    assert box[0] < box[2] and box[1] < box[3], key
    return box


def masked_input(key):
    with Image.open(image_path(key)) as src:
        photo = ImageOps.exif_transpose(src).convert("RGB")
    rect = region(key, photo.size)
    if rect:
        photo.paste(FILL, rect)
    return photo


def qwen_photo(key):
    from protocol import IMAGE_SIZE

    return ImageOps.pad(
        masked_input(key),
        (IMAGE_SIZE, IMAGE_SIZE),
        method=Image.Resampling.BILINEAR,
        color=(0, 0, 0),
    )


def check_lock():
    assert MASKED
    p = EXT / "split/lock.json"
    lock = json.loads(p.read_text())
    assert lock["marks_sha256"] == digest(ANNOTATIONS)
    assert lock["code_sha256"] == digest(Path(__file__))
    assert lock["base"] == digest(path_of("joint_train").parent / "lock.json")
    assert lock["fill"] == list(FILL)
    return digest(p)


def prepare():
    assert MASKED
    root = EXT / "split"
    grouped = read(path_of("groups"))
    assert set(marks()) == {r["dish_id"] for r in grouped}
    all_keys = set()
    hashes = {}
    for name, parts in {"joint_train": ("joint_train",), **PAIRS}.items():
        data = [r for part in parts for r in rows(part)]
        keys = {r["dish_id"] for r in data}
        assert not all_keys & keys and len(keys) == len(data) == N.get(name, 4258)
        all_keys.update(keys)
        dest = root / (name + ".csv")
        save_csv(dest, data)
        hashes[name] = dict(n=len(data), sha256=digest(dest))
    assert hashes["joint_train"]["sha256"] == digest(path_of("joint_train"))
    participants = {
        fold: {r["participant_group"] for r in grouped if r["fold"] == fold}
        for fold in ("df_train", "df_test", "df_val")
    }
    assert not participants["df_train"] & (
        participants["df_test"] | participants["df_val"]
    )
    audit = []
    counts = Counter()
    # The verified dimensions are after EXIF transpose, as are the annotations.
    sizes = {
        int(r["source_image_number"]): (int(r["width"]), int(r["height"]))
        for r in read(DF / "image_fingerprints.csv")
    }
    for r in grouped:
        key = r["dish_id"]
        w, h = sizes[int(key.split("_")[1])]
        rect = region(key, (w, h))
        counts[r["fold"]] += int(rect is not None)
        x0, y0, x1, y1 = rect or (0, 0, 0, 0)
        audit.append(
            dict(
                **r,
                masked=int(rect is not None),
                w=w,
                h=h,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                area=(x1 - x0) * (y1 - y0) / (w * h),
            )
        )
    save_csv(root / "pixels.csv", audit)
    lock = dict(
        base=digest(path_of("joint_train").parent / "lock.json"),
        code_sha256=digest(Path(__file__)),
        marks_sha256=digest(ANNOTATIONS),
        pixels_sha256=digest(root / "pixels.csv"),
        fill=FILL,
        counts=counts,
        folds=PAIRS,
        files=hashes,
    )
    dest = root / "lock.json"
    if dest.exists():
        assert json.loads(dest.read_text()) == json.loads(json.dumps(lock))
    else:
        dump(dest, lock)
    dump(EXT / "strategy.json", dict(mode="full", criterion="fixed D"))
    print(hashes, counts, check_lock())


if __name__ == "__main__":
    prepare()
