"""Publish raw generations and score the reconstructed single-/two-step experiments."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
VLM = HERE.parents[1]
sys.path.insert(0, str(VLM))
from scripts.evaluate import FENCE, FIELDS, indexed, read_truth, unique_keys
from json_boundary import ANALYSIS, CONTROL, NUTRIENTS, response_end

MANIFEST = VLM.parent / 'NutriScan_baseline/manifests/author_test_candidate.csv'
OUTPUTS = {'calories_kcal': 'cal', 'mass_g': 'weight', 'protein_g': 'protein',
           'carb_g': 'carb', 'fat_g': 'fat'}


def unpack(reply):
    text = reply.strip()
    fence = FENCE.fullmatch(text)
    try:
        obj = json.loads(fence.group(1) if fence else text, object_pairs_hook=unique_keys)
    except ValueError:
        # Some answers give the result in a fenced object then explain it, occasionally
        # repeating the same object verbatim. Never select among conflicting totals.
        blocks = FENCE.findall(text)
        if not blocks:
            return 'malformed_json', {}
        try:
            objects = [json.loads(block, object_pairs_hook=unique_keys) for block in blocks]
        except ValueError:
            return 'malformed_json', {}
        if not all(isinstance(item, dict) and item == objects[0] for item in objects):
            return 'ambiguous_or_nonobject_fence', {}
        return 'unambiguous_fence_with_prose', objects[0]
    if not isinstance(obj, dict):
        return 'unexpected_json_type', {}
    return 'code_fence' if fence else 'strict_json', obj


def predictions(dish):
    dish = dict(dish)
    for stage, fields in [('one_step',CONTROL),('stage1',ANALYSIS),('stage2',NUTRIENTS)]:
        raw = dish[stage]['response']
        end = response_end(raw, fields)
        if end is not None and end != len(raw):
            if stage == 'stage1':
                raise ValueError('Stage 2 needs regeneration from the standardized stage 1 response: '+dish['dish_id'])
            dish[stage] = {**dish[stage], 'response':raw[:end], 'raw_untrimmed_generation':raw}
    one_status, one_obj = unpack(dish['one_step']['response'])
    first_status, first_obj = unpack(dish['stage1']['response'])
    last_status, last_obj = unpack(dish['stage2']['response'])
    for label, values, statuses in (
        ('one_step', one_obj, {'one_step': one_status}),
        ('two_step', {**last_obj, 'weight': first_obj.get('weight')},
         {'stage1': first_status, 'stage2': last_status})
    ):
        pred = {}
        for field, output_key in OUTPUTS.items():
            val = values.get(output_key)
            if type(val) in (float, int) and math.isfinite(val):
                pred[field] = float(val)
        final = dish['one_step' if label == 'one_step' else 'stage2']
        record = {'dish_id': dish['dish_id'], **final,
                  'json_status': statuses, 'prediction': pred,
                  'kernel':dish.get('kernel','autoawq_triton')}
        if label == 'two_step':
            record['food_analysis'] = dish['stage1']
        yield label, record


def summarize(rows, truth, ids):
    field_summary = {}
    for field in FIELDS:
        error = [rows[d]['prediction'][field] - truth[d][field] for d in ids
                 if field in rows[d]['prediction']]
        field_summary[field] = {'n': len(error),
                                'mae': math.fsum(map(abs, error)) / len(error) if error else None,
                                'bias': math.fsum(error) / len(error) if error else None}
    return {'dishes': len(ids), 'all_five': sum(set(rows[d]['prediction']) == set(FIELDS) for d in ids),
            'fields': field_summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE/'results')
    args = parser.parse_args()
    truth = read_truth(MANIFEST)
    raw = indexed(json.loads(line) for batch in sorted((args.results/'batches').glob('*.jsonl'))
                  for line in batch.read_text().splitlines())
    if raw.keys() != truth.keys():
        raise ValueError(f'Expected all {len(truth)} dishes exactly once; got {len(raw)}.')
    models = {'one_step': {}, 'two_step': {}}
    for dish_id in truth:
        for model, row in predictions(raw[dish_id]):
            models[model][dish_id] = row
    metrics = {}
    common = [dish_id for dish_id in truth
              if all(len(model[dish_id]['prediction']) == len(FIELDS) for model in models.values())]
    for model, rows in models.items():
        out = args.results / (model+'.jsonl')
        with out.open('w') as handle:
            for record in rows.values():
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
        all_five = [dish_id for dish_id in truth if len(rows[dish_id]['prediction']) == len(FIELDS)]
        pure = [d for d in all_five if set(rows[d]['json_status'].values()) <= {'strict_json','code_fence'}]
        metrics[model] = {
            'all': summarize(rows, truth, truth),
            'complete_cases': summarize(rows, truth, all_five),
            'complete_cases_without_surrounding_prose': summarize(rows, truth, pure),
            'paired_complete_cases': summarize(rows, truth, common),
            'stage_parse_status': {k:dict(Counter(row['json_status'][k] for row in rows.values()))
                                   for k in next(iter(rows.values()))['json_status']},
        }
    paired = {}
    for field in FIELDS:
        delta = [abs(models['two_step'][d]['prediction'][field] - truth[d][field])
                 - abs(models['one_step'][d]['prediction'][field] - truth[d][field]) for d in common]
        paired[field] = {'n': len(delta), 'mae_two_minus_one': math.fsum(delta)/len(delta) if delta else None,
                         'two_step_closer': sum(v < 0 for v in delta), 'tied':sum(v == 0 for v in delta),
                         'one_step_closer':sum(v > 0 for v in delta)}
    metadata = {'metrics': metrics, 'common_complete_ids': common, 'paired_comparisons':paired,
                'decoding': {
                    'awq_kernel_counts':dict(Counter(r.get('kernel','autoawq_triton') for r in raw.values())),
                    'max_new_tokens':1024,
                    'boundary':'Complete first JSON object containing stage-specific keys; include entire closing Markdown fence when present.',
                    'batch_ids_with_full_eos_trajectories': [
                        batch.stem for batch in sorted((args.results/'batches').glob('*.jsonl'))
                        if all('finish_reason' not in json.loads(line)['one_step'] for line in batch.read_text().splitlines())],
                    'generation_end_counts': {stage:dict(Counter(
                        r[stage].get('finish_reason', 'eos' if r[stage]['ended_with_eos'] else 'max_tokens')
                        for r in raw.values())) for stage in ('one_step','stage1','stage2')},
                    'stage1_reuse_check':'All historical raw stage 1 replies were checked against the boundary. Differing stage 2 input raises a scoring error.'
                },
                'error_definition': 'MAE and signed bias in original units; all=separate denominators per field. Complete cases require 5 numeric finite fields. No filled outputs. Controls use one response for all fields; two-step mass is the step 1 whole-serving weight.'}
    (args.results/'metrics.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    main()
