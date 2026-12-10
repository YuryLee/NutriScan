"""Recover equivalent array syntax and ask for an explicit unit count when an item is ambiguous."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from run import Catalog, DATABASE, HERE, IMAGE_DIR, MODELDIR, load_processor, prepare_image, render_prompt, totals, validate_codes
from transformers import Qwen3_5ForConditionalGeneration
import torch


def pairs(raw, n):
    try:
        values = json.loads(raw)
    except ValueError:
        try:
            values = [json.loads(line.strip()) for line in raw.splitlines() if line.strip()]
        except ValueError:
            return [None] * n
    if isinstance(values, list) and n == 1 and len(values) == 2 and type(values[0]) is int:
        values = [values]
    if not isinstance(values, list) or len(values) != n:
        return [None] * n
    return values


def valid(pair, food):
    return (isinstance(pair, list) and len(pair) == 2 and type(pair[0]) is int
            and 1 <= pair[0] <= len(food['portions']) and type(pair[1]) in (float, int)
            and math.isfinite(pair[1]) and pair[1] >= 0)


def count_from_text(raw):
    match = re.fullmatch(r'\s*(\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*(\d+(?:\.\d+)?))?\s*\.?\s*', raw)
    if not match:
        return None
    x = float(match[1]); y = float(match[2]) if match[2] else 1.
    return x / y if y > 0 else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--in-dir', type=Path, default=HERE/'evaluation')
    p.add_argument('--out', type=Path, default=HERE/'evaluation_resolved')
    p.add_argument('--batch-size', type=int, default=24)
    args = p.parse_args()
    rows = [json.loads(s) for s in (args.in_dir/'predictions.jsonl').read_text().splitlines()]
    data = {f['code']: f for f in Catalog(DATABASE).foods}
    pending, state = [], {}
    for i, row in enumerate(rows):
        if row['prediction'] is not None:
            row['portion_status'] = 'original'
            continue
        menus = row.get('candidates', [])
        for raw in row.get('selection_raw', []):
            try:
                choices = validate_codes(raw, len(menus))
            except (ValueError, TypeError):
                continue
            break
        else:
            row['portion_status'] = 'unresolved upstream food selection'
            continue
        foods = [data[options[c - 1]] for options, c in zip(menus, choices)]
        per_item = [None] * len(foods)
        for raw in row.get('portion_raw', []):
            for j, (pair, food) in enumerate(zip(pairs(raw, len(foods)), foods)):
                if per_item[j] is None and valid(pair, food):
                    per_item[j] = pair
        if all(x is not None for x in per_item):
            row['portion_status'] = 'unambiguous original portions'
            row['prediction'], row['portions'] = totals(foods, per_item)
            continue
        state[i] = (foods, per_item)
        for j, food in enumerate(foods):
            if per_item[j] is None:
                pending.append((i, j, food))
    print(f'{len(pending)} unit counts on {len(state)} plates need a targeted visual follow-up', flush=True)
    if pending:
        torch.set_num_threads(3)
        proc = load_processor(MODELDIR)
        proc.tokenizer.padding_side = 'left'
        model = Qwen3_5ForConditionalGeneration.from_pretrained(MODELDIR, local_files_only=True, dtype=torch.bfloat16, device_map={'':0}, attn_implementation='sdpa').eval()
        for off in range(0, len(pending), args.batch_size):
            subset = pending[off:off + args.batch_size]
            images = [prepare_image(IMAGE_DIR/rows[i]['dish_id']/'rgb.png') for i, _, _ in subset]
            texts = []
            for i, j, food in subset:
                unit = food['portions'][0][0]
                texts.append(render_prompt(proc, f'Look at the amount of {food["label"]} served on this plate. The USDA defines one standard unit for this food as "{unit}". How many such units are visible? Output just one decimal number. Use zero if the food is absent and a fraction if less than one unit is served.'))
            inp = proc(text=texts, images=images, padding=True, return_tensors='pt', return_mm_token_type_ids=True).to('cuda')
            with torch.inference_mode():
                out = model.generate(**inp, do_sample=False, num_beams=1, max_new_tokens=32, pad_token_id=proc.tokenizer.pad_token_id)
            answers = proc.tokenizer.batch_decode(out[:,inp.input_ids.shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for (i, j, food), raw in zip(subset, answers):
                count = count_from_text(raw)
                rows[i].setdefault('portion_followup_raw', []).append(dict(component=j+1, food_code=food['code'], unit_index=1, unit=food['portions'][0][0], answer=raw, count=count))
                if count is not None:
                    state[i][1][j] = [1, count]
            print(f'{off + len(subset)}/{len(pending)} targeted portion queries', flush=True)
    for i, (foods, portion) in state.items():
        if all(p is not None for p in portion):
            rows[i]['prediction'], rows[i]['portions'] = totals(foods, portion)
            rows[i]['portion_status'] = 'targeted visual follow-up'
        else:
            rows[i]['portion_status'] = 'unresolved portion'
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/'predictions.jsonl').write_text(''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows))
    config = json.loads((args.in_dir/'config.json').read_text())
    config['valid'] = sum(r['prediction'] is not None for r in rows)
    config['portion_resolution'] = dict(Counter(r['portion_status'] for r in rows))
    config['targeted_unit_queries'] = len(pending)
    config['query_unit'] = 'First household unit in USDA sequence number order'
    (args.out/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    print(config, flush=True)

if __name__ == '__main__':
    main()
