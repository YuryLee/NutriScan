"""Fit the region head using patient-separated food/grams and real mask supervision."""
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from model import RegionNutrition,food_loss,spatial_loss,QUERIES
HERE=Path(__file__).resolve().parent; CACHE=Path('/tmp/nutri_seg_v3/features_v1');MAN=HERE.parent/'manifests'
SEED=2310
def load_json(name):return json.loads((HERE/name).read_text())
def save(name,value):
    p=HERE/name;tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def cache(ids,device):
    def fetch(d):
        with np.load(CACHE/(d+'.npz')) as a:return a['local'],a['lm']
    loc=torch.empty((len(ids),160,28,28),device=device,dtype=torch.float16)
    lm=torch.empty((len(ids),256,14,14),device=device,dtype=torch.float16)
    for start in range(0,len(ids),40):
        a,b=zip(*[fetch(d) for d in ids[start:start+40]])
        for buf,x in ((loc,a),(lm,b)):
            buf[start:start+len(x)]=torch.from_numpy(np.stack(x)).permute(0,3,1,2).to(device)
    return loc,lm

def mask_tensor(d):
    with np.load(HERE/'aligned_masks'/(d+'.npz')) as f:arr=f['mask']
    # Majority area of each true instance in each 4x4 image area, for 28x28 logits.
    labels=[l for l in np.unique(arr) if l]
    masks=np.array([(arr==l).reshape(28,4,28,4).mean((1,3)) for l in labels],dtype=np.float32)
    return torch.from_numpy(masks)

def forward_inputs(loc,lm,idx,flip):
    a=loc[idx].float();b=lm[idx].float();a[flip]=a[flip].flip(-1);b[flip]=b[flip].flip(-1)
    return a,b
def main():
    np.random.seed(SEED);random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high');rng=np.random.default_rng(SEED)
    device=torch.device('cuda',0)
    split=load_json('split.json');items=load_json('train_items.json')
    ids=split['train_food_ids'];lookup={d:i for i,d in enumerate(ids)}
    seg_idx=[lookup[d] for d in split['train_mask_ids']]
    masks={lookup[d]:mask_tensor(d).to(device) for d in split['train_mask_ids']}
    assert not set(ids)&set(split['holdout_mask_ids'])
    cls=sorted({int(c) for d in ids for c in items[d]});cmap={c:i for i,c in enumerate(cls)}
    cats={};weights={}; med=[[] for _ in cls]
    for i,d in enumerate(ids):
        entries=sorted((int(c),float(w)) for c,w in items[d].items() if w>0)
        cats[i]=torch.tensor([cmap[c] for c,_ in entries],device=device)
        weights[i]=torch.tensor([w for _,w in entries],device=device)
        for c,w in entries:med[cmap[c]].append(math.log(w))
    priors=[float(np.median(seq)) for seq in med];assert np.isfinite(priors).all()
    prior=torch.tensor(priors,device=device);model=RegionNutrition(len(cls)).to(device)
    loc,lm=cache(ids,device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.015)
    epochs=30;bs=28;ss=14
    steps=math.ceil(len(ids)/bs)*epochs
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0007,total_steps=steps,pct_start=.09,div_factor=10,final_div_factor=120)
    metadata={'model':'Qwen/Qwen3.5-9B frozen complete multimodal model; pre-merger visual tokens + final language-model hidden state at image positions',
              'trainable':'spatial fusion, two cross-attention query decoder blocks, instance masks/objectness, count, food-ID and grams heads',
              'seed':SEED,'epochs':epochs,'food_batch':bs,'mask_batch':ss,'classes':cls,'log_gram_medians':priors,
              'trainable_parameters':sum(p.numel() for p in model.parameters()),'steps':steps,
              'food_train_count':len(ids),'mask_train_count':len(masks),'training_labels':'food ID & grams, independently indexed instance masks; no per-region semantic identity inferred from source mask index',
              'mask_input_to_grams':'Mask-probability weighted pooling plus mask area and centroid used by both ID and log-mass heads. Shrink grams toward training-only median for the decoded class.',
              'nutrition':'Apply released DFoodTJ-Nutr density per decoded class to predicted grams, sum across selected regions.',
              'inference':'Counts (1–12), query ranks, mask supports, classes and grams determined from one RGB image. All classes chosen from food IDs observed in the actual training split.'}
    save('config.json',metadata)
    for ep in range(epochs):
        model.train();order=rng.permutation(len(ids));logs=[];t0=time.monotonic()
        for st in range(0,len(ids),bs):
            food=order[st:st+bs].tolist()
            spat=rng.choice(seg_idx,size=ss,replace=False).tolist()
            idx=food+spat
            flip=rng.random(len(idx))<.5
            xin,yin=forward_inputs(loc,lm,idx,flip)
            out=model(xin,yin)
            a=food_loss({k:v[:len(food)] for k,v in out.items()},[cats[i] for i in food],[weights[i] for i in food],prior)
            ms=[masks[i].flip(-1) if flip[len(food)+j] else masks[i] for j,i in enumerate(spat)]
            b=spatial_loss({k:v[len(food):] for k,v in out.items()},ms)
            loss=a+1.40*b
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step();sched.step();logs.append([a.item(),b.item()])
        vals=np.mean(logs,axis=0)
        print(f'epoch={ep+1} food={vals[0]:.4f} mask={vals[1]:.4f} seconds={time.monotonic()-t0:.1f}',flush=True)
    dest=HERE/'head.pt';tmp=dest.with_suffix('.tmp')
    torch.save({'model':model.cpu().state_dict(),'classes':cls,'log_gram_medians':priors,'epochs':epochs},tmp);tmp.replace(dest)
if __name__=='__main__':main()
