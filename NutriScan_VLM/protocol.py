"""Shared single-image protocol for Nutrition5k training and generation."""

from PIL import Image, ImageOps


PROMPT = (
    "Estimate the total nutritional content of the entire meal shown in the overhead photograph. "
    "Return only one JSON object with five numeric fields: calories_kcal, mass_g, protein_g, "
    "carb_g, fat_g. Use kilocalories for energy and grams for all other quantities."
)
FIELDS = ("calories_kcal", "mass_g", "protein_g", "carb_g", "fat_g")
IMAGE_SIZE = 336


def prepare_image(path):
    """Keep the whole meal in view and present it at the same size in both runs."""
    with Image.open(path) as original:
        return ImageOps.pad(
            ImageOps.exif_transpose(original).convert("RGB"),
            (IMAGE_SIZE, IMAGE_SIZE),
            method=Image.Resampling.BILINEAR,
            color=(0, 0, 0),
        )
