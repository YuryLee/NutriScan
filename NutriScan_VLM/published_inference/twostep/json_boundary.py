"""Find the first complete standalone JSON response, including a closing Markdown fence."""

import json
import re

OPENING = re.compile(r'^\s*```(?:json)?[ \t]*\r?\n', re.IGNORECASE)
CLOSING = re.compile(r'\s*```')


def response_end(text, fields):
    opening = OPENING.match(text)
    start = opening.end() if opening else len(text) - len(text.lstrip())
    if text[start:start+1] != '{':
        return None
    try:
        obj, end = json.JSONDecoder().raw_decode(text, start)
    except ValueError:
        return None
    if not isinstance(obj,dict) or not fields <= obj.keys():
        return None
    if opening:
        closing = CLOSING.match(text, end)
        return closing.end() if closing else None
    return end


CONTROL = {'weight','cal','protein','carb','fat'}
ANALYSIS = {'weight','ingredients_list_eng','edible_percentage','oil_in_food','cooking_method','name_eng'}
NUTRIENTS = {'cal','protein','carb','fat'}
