"""Single-image instruction shared by training and both inference modes."""

PROMPT = (
    "Examine this overhead meal photograph. Identify the distinct edible foods on the "
    "plate and estimate the kilocalories (kcal) contributed by each food as served. "
    "Use short plain English food or ingredient names. Divide mixed dishes into "
    "recognizable components when possible. Count each portion once: do not list a "
    "whole dish together with its parts. Combine repeated portions of the same food "
    "into one entry. Give one nonnegative calorie estimate for each food. Return "
    'only a JSON object of the form {"items":[{"food":"food name","calories_kcal":number}]}. '
    "Use an empty items list if the plate contains no food. Do not include meal totals, "
    "other measurements, comments, or Markdown formatting."
)
