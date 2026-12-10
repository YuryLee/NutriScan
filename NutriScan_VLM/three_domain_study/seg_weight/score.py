"""Image-only region predictions, released-density nutrient totals and held-out mask metrics."""
from collections import defaultdict
import csv, io
from pathlib import Path
from zipfile import ZipFile
import math
import json

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from fit import HERE,MAN,cache,load_json,save
from model import RegionNutrition

TARGET=('calories','mass','protein','carb','fat')

def predict_one(out,b,cls,prior,den):
    prob=out['class'][b].softmax(-1)
    food=prob[:,:-1].max(-1)
    candidates=(1-prob[:,-1])*out['obj'][b].sigmoid().pow(.25)
    k=int(out['count'][b].argmax())+1
    chosen=candidates.topk(k).indices
    supports=F.interpolate(out['mask'][b,chosen].sigmoid()[:,None],size=(112,112),mode='bilinear',align_corners=False)[:,0]
    scores,which=supports.max(0)
    labels=((which+1)*(scores>=.5)).cpu().numpy().astype(np.uint8)
    items=[];tot={k:0. for k in TARGET};renum=np.zeros_like(labels)
    for j,idx in enumerate(chosen.cpu().tolist(),1):
        indicator=labels==j
        if not indicator.any():continue
        c=int(food.indices[idx]);fid=cls[c];row=den[str(fid)]
        grams=math.exp(float(out['residual'][b,idx])+prior[c])
        entry={'mask_id':len(items)+1,'food_id':fid,'name':row['name'],'zh':row['zh'],'grams':grams,
               'mask_pixels':int(indicator.sum()),'region_score':float(candidates[idx]),
               'nutrients':{k:grams*float(row[k]) for k in TARGET if k!='mass'}}
        renum[indicator]=entry['mask_id']
        tot['mass']+=grams
        for key,v in entry['nutrients'].items():tot[key]+=v
        items.append(entry)
    return items,tot,renum
def score_mask(a,b):
    gt=np.unique(a);gt=gt[gt!=0]
    pr=np.unique(b);pr=pr[pr!=0]
    af=a>0;bf=b>0
    inter=int((af&bf).sum()); union=int((af|bf).sum()); fgsize=int(af.sum()+bf.sum())
    mat=np.zeros((len(gt),len(pr)))
    for i,k in enumerate(gt):
        for j,v in enumerate(pr):
            z=(a==k);w=(b==v);mat[i,j]=(z&w).sum()/(z|w).sum()
    ri,ci=linear_sum_assignment(-mat)
    matched=mat[ri,ci];good=int((matched>=.5).sum())
    return dict(intersection=inter,union=union,fg_total=fgsize,fg_iou=inter/union,fg_dice=2*inter/fgsize,
             n_gt=len(gt),n_pred=len(pr),iou_assigned_sum=float(matched.sum()),instance_den=max(len(gt),len(pr)),tp50=good)
def output_csv(path,records):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,records[0].keys());w.writeheader();w.writerows(records)

def main():
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    device=torch.device('cuda',0)
    state=torch.load(HERE/'head.pt',map_location='cpu',weights_only=True)
    cls=state['classes'];prior=state['log_gram_medians']
    model=RegionNutrition(len(cls)).to(device);model.load_state_dict(state['model']);model.eval()
    den=load_json('density.json');split=load_json('split.json')
    rows=list(csv.DictReader((MAN/'test_extended.csv').open()))
    ids=[row['dish_id'] for row in rows]+split['holdout_mask_ids']
    assert len(set(ids))==len(ids) and set(ids).isdisjoint(split['train_food_ids'])
    loc,lm=cache(ids,device)
    masks=HERE/'predicted_masks';masks.mkdir(exist_ok=True)
    allpred={}; spat_scores=[];items_by_id={};recordfile=HERE/'portions.jsonl'
    with torch.inference_mode(),recordfile.open('w') as jf:
        for i in range(0,len(ids),24):
            o=model(loc[i:i+24].float(),lm[i:i+24].float())
            for b,d in enumerate(ids[i:i+24]):
                items,total,raster=predict_one(o,b,cls,prior,den)
                Image.fromarray(raster).save(masks/(d+'.png'),optimize=True)
                jf.write(json.dumps({'dish_id':d,'mask_path':f'predicted_masks/{d}.png','items':items,'totals':total},
                                    ensure_ascii=False,allow_nan=False)+'\n')
                allpred[d]=total;items_by_id[d]=items
                if d in split['holdout_mask_ids']:
                    with np.load(HERE/'aligned_masks'/(d+'.npz')) as f:gt=f['mask']
                    spat_scores.append({'dish_id':d,**score_mask(gt,raster)})
    pred_rows=[]
    for row in rows:
        d=row['dish_id']; pred_rows.append({'dish_id':d,'domain':row['domain'],
                     **{'true_'+k:float(row[k]) for k in TARGET},**{'pred_'+k:allpred[d][k] for k in TARGET}})
    output_csv(HERE/'predictions.csv',pred_rows);output_csv(HERE/'segmentation_per_image.csv',spat_scores)
    p=spat_scores;add=lambda name:sum(r[name] for r in p)
    mask_metrics={'n_images':len(p),'n_people':len(split['holdout_groups']),'micro_fg_iou':add('intersection')/add('union'),
               'micro_fg_dice':2*add('intersection')/add('fg_total'),'mean_fg_iou':add('fg_iou')/len(p),
               'mean_fg_dice':add('fg_dice')/len(p),'matched_instance_iou':add('iou_assigned_sum')/add('instance_den'),
               'instance_precision_at_iou50':add('tp50')/max(add('n_pred'),1),
               'instance_recall_at_iou50':add('tp50')/add('n_gt'),
               'true_instances':add('n_gt'),'pred_instances':add('n_pred'),'empty_predictions':sum(r['n_pred']==0 for r in p)}
    cohort_lists={n:[v['dish_id'] for v in csv.DictReader((MAN/f'test_{n}.csv').open())]
                     for n in ['cafe1','cafe2','dfood_raw','dfood_clean']}
    ref={r['dish_id']:r for r in rows}; metrics={}
    for n,co in cohort_lists.items():
        metrics[n]={'n':len(co),'empty_masks':sum(not items_by_id[d] for d in co),
                    'mae':{k:np.mean([abs(allpred[d][k]-float(ref[d][k])) for d in co]) for k in TARGET}}
    # Per-class mass evaluation for DFood only; use ground truth after freezing all predictions.
    from data import NUTR,read_table
    wanted=set(cohort_lists['dfood_raw']);truth=defaultdict(lambda:defaultdict(float))
    for r in read_table(NUTR,'DFoodTJ-F-Nutr/truth/truth_raw.xlsx'):
        if r['Image ID'] is not None:d='dfood_%06d'%int(r['Image ID'])
        if d in wanted and r['Weight (g)']>0:truth[d][int(r['Food ID'])]+=float(r['Weight (g)'])
    for n in ['dfood_raw','dfood_clean']:
        hits=0;npred=0;ntrue=0;cond_err=[];all_err=[]
        for d in cohort_lists[n]:
            pred=defaultdict(float)
            for it in items_by_id[d]:pred[it['food_id']]+=it['grams']
            gt=truth[d]; t=set(gt);u=set(pred)
            hits+=len(t&u);ntrue+=len(t);npred+=len(u)
            cond_err.extend(abs(gt[c]-pred[c]) for c in t&u)
            all_err.extend(abs(gt[c]-pred.get(c,0.)) for c in t)
        metrics[n]['food_id_and_mass']={'true_items':ntrue,'pred_items':npred,'exact_id_hits':hits,
            'precision':hits/max(npred,1),'recall':hits/max(ntrue,1),
            'mae_grams_correctly_named':float(np.mean(cond_err)) if cond_err else None,
            'mae_grams_all_true_foods_missing_as_zero':float(np.mean(all_err))}
    save('metrics.json',{'nutrition':metrics,'spatial':mask_metrics})
    print(json.dumps({'nutrition':metrics,'spatial':mask_metrics},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
