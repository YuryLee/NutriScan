"""Export historical external predictions: direct3b and/or itemkcal9b."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

project = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(project))
sys.path.insert(0,str(project/'item_kcal_qwen35'))
from scripts.evaluate import parse_response, FIELDS, TARGETS
from item_kcal_qwen35.score import parse_items

holdout=project/'external_holdout'
with (holdout/'manifest.csv').open() as f:
    truth={r['dish_id']:r for r in csv.DictReader(f)}
with (holdout/'inventory.csv').open() as f:
    cafe={r['dish_id']:r['cafe'] for r in csv.DictReader(f)}
for job in sys.argv[1:]:
    out=holdout/job
    with (out/'raw.jsonl').open() as f:
        raw=[json.loads(line) for line in f]
    assert [r['dish_id'] for r in raw]==list(truth)
    cfg=json.loads((out/'raw.config.json').read_text())
    old_path={'direct3b':project/'results/lora_predictions.config.json','itemkcal9b':project/'item_kcal_qwen35/results/item_kcal_lora_raw.config.json'}[job]
    old=json.loads(old_path.read_text())
    assert cfg['manifest_sha256']==hashlib.sha256((holdout/'manifest.csv').read_bytes()).hexdigest()
    different={k for k in old.keys()|cfg.keys() if old.get(k)!=cfg.get(k)}
    assert different<={'test_count','dish_count','manifest_sha256','replicas','device_types'}, different
    records=[]
    for row in raw:
        if job=='direct3b':
            status,parsed=parse_response(row['response'])
            values={t:parsed[f] for f,t in zip(FIELDS,TARGETS)} if parsed else {}
        else:
            result=parse_items(row['response'])
            status=result.status
            values={'calories':result.kcal}
        records.append(dict(dish_id=row['dish_id'],status=status,**values))
    with (out/'predictions.csv').with_suffix('.tmp').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['dish_id','calories','mass','fat','carb','protein','status'])
        writer.writeheader()
        writer.writerows(records)
    (out/'predictions.tmp').replace(out/'predictions.csv')
    for cohort in ('cafe1','cafe2'):
        valid=[r for r in records if cafe[r['dish_id']]==cohort and r.get('calories') is not None]
        if not valid:
            print(job, cohort, 0)
            continue
        fields={t:round(mean(abs(r[t] - float(truth[r['dish_id']][t])) for r in valid),4) for t in TARGETS if t in valid[0]}
        print(job,cohort,len(valid),Counter(r['status'] for r in valid),fields)
