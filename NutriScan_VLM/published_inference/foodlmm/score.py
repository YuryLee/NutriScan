"""Align inference shards to the evaluation manifest and score the official split overlap."""
import csv
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
MANIFEST = HERE.parents[2] / 'NutriScan_baseline/manifests/author_test_candidate.csv'
FIELDS = {'calories_kcal':'calories','mass_g':'mass','fat_g':'fat','carb_g':'carb','protein_g':'protein'}


def official_ids(split):
    blob = (HERE / f'author_{split}_ids.json').read_bytes()
    oid = hashlib.sha1(f'blob {len(blob)}\0'.encode()+blob).hexdigest()
    metadata = json.loads((HERE / 'data_files.json').read_bytes())
    expected = next(r for r in metadata if r['path']==f'{split}_id.json')
    assert oid == expected['oid'] and len(blob) == expected['size']
    ids = json.loads(blob)
    assert len(ids) == len(set(ids))
    return set(ids)


def summarize(rows):
    result = {'n':len(rows), 'natural_eos':sum(r['natural_eos'] for r in rows) if all(r['natural_eos'] is not None for r in rows) else None,
              'all_five_numeric':sum(all(v is not None for v in r['predictions'].values()) for r in rows),
              'metrics':{}}
    for field in FIELDS:
        pairs = [(r['predictions'][field],r['truth'][field]) for r in rows if r['predictions'][field] is not None]
        assert all(math.isfinite(p) and math.isfinite(y) for p,y in pairs)
        metrics = {'n':len(pairs),'missing':len(rows)-len(pairs),
                   'no_total_marker':sum(len(r['head_values'][field])==0 for r in rows),
                   'multiple_total_markers':sum(len(r['head_values'][field])>1 for r in rows)}
        if pairs:
            errors = [p-y for p,y in pairs]
            ae = [abs(e) for e in errors]
            mean_truth = fmean(y for _,y in pairs)
            metrics.update(mae=fmean(ae), median_ae=median(ae),
                           rmse=math.sqrt(fmean(e*e for e in errors)), mean_bias=fmean(errors),
                           normalized_mae_pct=100*fmean(ae)/mean_truth if mean_truth else None)
        result['metrics'][field] = metrics
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixed-template',action='store_true')
    args = parser.parse_args()
    out = HERE/'fixed_results' if args.fixed_template else OUT
    with MANIFEST.open() as stream:
        gold = {r['dish_id']:{k:float(r[col]) for k,col in FIELDS.items()} for r in csv.DictReader(stream)}
    train, test = official_ids('train'), official_ids('test')
    assert train.isdisjoint(test) and len(gold)==649 and len(gold.keys()&train)==559 and len(gold.keys()&test)==90
    records = {}
    for shard in sorted(out.glob('predictions_rank*.jsonl')):
        for line in shard.read_text().splitlines():
            row = json.loads(line)
            dish = row['dish_id']
            if dish in records:
                raise ValueError(f'Duplicate prediction for {dish}')
            records[dish] = row
    if records.keys() != gold.keys():
        raise ValueError(f'Expected exact 649 dishes; missing {len(gold.keys()-records.keys())}, extra {len(records.keys()-gold.keys())}')
    if not args.fixed_template:
        limited = {dish for dish,row in records.items() if not row['natural_eos']}
        path=out/'extended_512.jsonl'
        extended={r['dish_id']:r for r in map(json.loads,path.read_text().splitlines())} if path.exists() else {}
        if extended.keys()!=limited:
            raise ValueError(f'Expected a 512-token rerun for exactly {len(limited)} length-limited free answers')
        records.update(extended)
    rows = []
    for dish, truth in gold.items():
        row = records[dish]
        assert row['predictions'].keys() == FIELDS.keys()
        rows.append(dict(**row, foodlmm_split='train' if dish in train else 'test', truth=truth))
    with (out/'predictions.jsonl').open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
    sets = {'all_649':rows, 'author_held_out_90':[r for r in rows if r['foodlmm_split']=='test'],
            'author_train_overlap_559':[r for r in rows if r['foodlmm_split']=='train']}
    report = {k:summarize(v) for k,v in sets.items()}
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{f:round(m['mae'],3) if 'mae' in m else None for f,m in v['metrics'].items()}
                      for k,v in report.items()},indent=2))


if __name__ == '__main__':
    main()
