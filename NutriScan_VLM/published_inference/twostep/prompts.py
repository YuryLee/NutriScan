"""Nutrition instructions reconstructed from the CVPRW 2025 paper and supplement."""

ONE_STEP = """Analyze the food or drink in this photograph. Describe the most likely dish and give nutrition for all food in the image as one JSON object. Use these fields:
{"food_description_eng": string, "name_eng": string, "weight": grams, "cal": kcal, "protein": grams, "fat": grams, "carb": grams, "health_suggestion_eng": string, "ingredients_list_eng": [string]}
Describe the food's appearance, texture, and distinctive features. Name each dish in English, separated by commas if needed. When unsure, describe the food you see. Estimate the serving weight and the nutrient totals using the identified ingredients and their proportions. Use nutritional values from reliable sources such as USDA FoodData Central. Include a brief balanced-diet suggestion. For sauces and dressings with multiple possible names, give just one. Use numeric values for weight, calories, protein, fat and carbohydrate."""

FOOD_ANALYSIS = """Identify the likely food or drink in this photograph and analyze everything pictured as a single serving. Return one JSON object:
{"ingredients_list_eng": [{"name": string, "portion": grams}], "weight": grams, "edible_percentage": percent, "oil_in_food": grams, "name_eng": string, "cooking_method": string}
List all major ingredients in English and estimate their portions in grams. For minor ingredients such as sauces or dressings list just one plausible example. Estimate the total serving weight in grams, consistent with the ingredients. Give the percent that is edible after leaving out any packaging or inedible garnishes. Estimate oil absorbed during frying or stir-frying in grams. If there are multiple dishes, give their English names separated by commas. When unsure, briefly describe the visible dish. Identify how it was prepared, such as boiled, poached, fried, grilled, steamed, fresh, ready-to-eat or stir-fried."""

NUTRITION = """Using the image and the food analysis below, estimate nutrition for the whole serving.
Food Detail:
{food_detail}
Return one JSON object with numeric fields "cal" (kcal), "protein" (grams), "fat" (grams), and "carb" (grams). For calories, use the English ingredient list and portions in grams together with values from reputable sources such as USDA FoodData Central. Add contributions from the individual ingredients. Include the meaningful protein sources, all fats including oil absorbed during cooking, and carbohydrates from grains and vegetables. Give totals for all the foods in the image consistent with their proportions."""
