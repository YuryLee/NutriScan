"""Resolve six predefined mask failures against the paired RGB outputs and score matched dishes."""
import csv
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
MANIFEST=HERE.parents[2]/'NutriScan_baseline/manifests/author_test_candidate.csv'


def main():
    truth={r['dish_id']:float(r['calories']) for r in csv.DictReader(MANIFEST.open())}
    rgb={r['dish_id']:r for r in map(json.loads,(HERE/'rgb13/predictions.jsonl').open())}
    volume=list(map(json.loads,(HERE/'volume13/predictions.jsonl').open()))
    assert list(rgb)==list(truth)==[r['dish_id'] for r in volume] and len(rgb)==649
    for r in volume:
        if r['volume_ml'] is None:
            assert r['fallback_to_rgb']; b=rgb[r['dish_id']];r.update(responses=b['responses'],prediction=b['prediction'],accepted_response=b.get('accepted_response'))
        else:assert r['uses_volume'] and not r.get('fallback_to_rgb')
    output=HERE/'volume13/predictions.jsonl';temp=output.with_suffix('.tmp');temp.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in volume));temp.replace(output)
    groups={}; rng=np.random.default_rng(42649)
    for label, group in [('all_common_outputs',volume),('common_with_valid_geometry',[r for r in volume if r['uses_volume']])]:
        rows=[r for r in group if r['prediction'] is not None and rgb[r['dish_id']]['prediction'] is not None]
        y=np.array([truth[r['dish_id']] for r in rows]); a=np.array([rgb[r['dish_id']]['prediction']['calories_kcal'] for r in rows]);b=np.array([r['prediction']['calories_kcal'] for r in rows]);e0=np.abs(a-y);e1=np.abs(b-y);dif=e1-e0
        boot=np.mean(dif[rng.integers(0,len(dif),size=(10000,len(dif)))],axis=1);interval=np.percentile(boot,[2.5,97.5]).tolist()
        groups[label]={'available':len(group),'common_outputs':len(rows),'rgb_mae':float(e0.mean()),'volume_mae':float(e1.mean()),'delta_mae_volume_minus_rgb':float(dif.mean()),'paired_bootstrap_95pct_ci':interval,'volume_better':int((dif<0).sum()),'rgb_better':int((dif>0).sum()),'ties':int((dif==0).sum())}
    report={'all':len(volume),'valid_geometry':sum(r['uses_volume'] for r in volume),'volume_fell_back':sum(r.get('fallback_to_rgb',False) for r in volume),'rgb_numeric':sum(r['prediction'] is not None for r in rgb.values()),'volume_numeric':sum(r['prediction'] is not None for r in volume),'groups':groups}
    (HERE/'geometry/paired13.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
