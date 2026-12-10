"""Score immutable dish-ID-aligned predictions without passing reference values to inference."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRUTH = HERE.parents[2]/'NutriScan_baseline/manifests/author_test_candidate.csv'
FIELDS = dict(calories_kcal='calories', mass_g='mass', protein_g='protein', carb_g='carb', fat_g='fat')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('result', type=Path)
    a = p.parse_args()
    rows = list(map(json.loads, (a.result/'predictions.jsonl').open()))
    truth = list(csv.DictReader(TRUTH.open()))
    assert len(rows) == len(truth) == len(set(r['dish_id'] for r in rows)) == 649
    assert [r['dish_id'] for r in rows] == [r['dish_id'] for r in truth]
    summary = dict(total=len(rows), metrics={})
    for field, col in FIELDS.items():
        i = [i for i,r in enumerate(rows) if (r['prediction'] or {}).get(field) is not None]
        if not i:
            continue
        x = np.array([rows[j]['prediction'][field] for j in i]); y = np.array([float(truth[j][col]) for j in i]); err = x-y
        assert np.isfinite(x).all() and np.isfinite(y).all() and np.all(x >= 0)
        ae = np.abs(err); positive = y > 0
        summary['metrics'][field] = dict(n=len(i), missing=len(rows)-len(i), mae=float(ae.mean()), median_ae=float(np.median(ae)), rmse=float(np.sqrt(np.square(err).mean())), bias=float(err.mean()), mape_pct=float((ae[positive]/y[positive]).mean()*100), mape_n=int(positive.sum()), wape_pct=float(ae.sum()/y.sum()*100),r=float(np.corrcoef(x,y)[0,1]))
    (a.result/'metrics.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary['metrics'],indent=2))

if __name__ == '__main__':
    main()
