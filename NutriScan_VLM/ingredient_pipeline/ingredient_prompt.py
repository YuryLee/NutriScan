"""Shared item-and-portion prediction prompt."""

PROMPT = (
    "Examine this overhead meal photograph. Identify the distinct edible foods on the plate "
    "and estimate the served weight in grams of each food as pictured (cooked weight for "
    "cooked food). Include only foods you can identify in the picture. Use short plain "
    "English food or ingredient names that a nutrition database would use, including a "
    "cooking method if apparent. Divide mixed dishes into recognizable components when "
    "possible. Count each portion once: do not list a whole dish together with its parts. "
    "Combine repeat portions of the same food. Estimate a positive numeric weight for each. "
    'Return only a JSON object of the form {"items":[{"food":"food name","grams":number}]}. '
    "Use an empty items list if the plate contains no food. Do not include calorie estimates, "
    "nutrition values, comments, or Markdown formatting."
)
