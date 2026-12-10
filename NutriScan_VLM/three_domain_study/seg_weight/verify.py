"""Check all spatial arrays, every per-item conversion and aggregate outputs independently."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent;MAN=HERE.parent/'manifests'
def csvrows(p):return list(csv.DictReader(p.open()))
def main():
    metrics=json.loads((HERE/'metrics.json').read_text())
    ds=json.loads((HERE/'density.json').read_text());split=json.loads((HERE/'split.json').read_text())
    co={k:csvrows(MAN/f'test_{k}.csv') for k in ('cafe1','cafe2','dfood_raw','dfood_clean')}
    pred={r['dish_id']:r for r in csvrows(HERE/'predictions.csv')};assert list(pred)==[r['dish_id'] for r in csvrows(MAN/'test_extended.csv')]
    assert len(pred)==1533
    dims=('calories','mass','protein','carb','fat')
    records={r['dish_id']:r for r in map(json.loads,(HERE/'portions.jsonl').open())}
    assert set(records)==set(pred)|set(split['holdout_mask_ids'])
    assert set(records).isdisjoint(set(split['train_food_ids']))
    maxima=0.0
    for d,r in records.items():
        mask=np.array(Image.open(HERE/r['mask_path']));assert mask.shape==(112,112)
        ids=set(int(k) for k in np.unique(mask) if k)
        assert ids=={o['mask_id'] for o in r['items']}
        sums={k:0. for k in dims}
        for o in r['items']:
            assert int((mask==o['mask_id']).sum())==o['mask_pixels'];w=o['grams'];sums['mass']+=w
            density=ds[str(o['food_id'])]
            for k in dims:
                if k!='mass':
                    v=w*density[k];maxima=max(maxima,abs(v-o['nutrients'][k]));sums[k]+=v
        for k in dims:
            maxima=max(maxima,abs(sums[k]-r['totals'][k]))
            if d in pred:maxima=max(maxima,abs(sums[k]-float(pred[d]['pred_'+k])))
    assert maxima<1e-8
    for dom,rows in co.items():
        for k in dims:
            val=sum(abs(float(pred[r['dish_id']]['pred_'+k])-float(r[k])) for r in rows)/len(rows)
            assert abs(val-metrics['nutrition'][dom]['mae'][k])<1e-8
    num=den=total=0
    for d in split['holdout_mask_ids']:
        with np.load(HERE/'aligned_masks'/(d+'.npz')) as ar:gt=ar['mask']>0
        pr=np.array(Image.open(HERE/'predicted_masks'/(d+'.png')))>0
        num+=int(np.sum(pr & gt));den+=int(np.sum(pr | gt));total+=int(pr.sum()+gt.sum())
    assert abs(num/den-metrics['spatial']['micro_fg_iou'])<1e-10 and abs(2*num/total-metrics['spatial']['micro_fg_dice'])<1e-10
    for k in ('head.pt','predictions.csv','metrics.json','portions.jsonl'):
        print(k,hashlib.sha256((HERE/k).read_bytes()).hexdigest())
    print('validated',len(pred),'nutrition predictions,',len(records),'mask/image records;',maxima,'maximum numeric reconstruction error')
if __name__=='__main__': main()
