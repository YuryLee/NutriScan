"""Cache image-only Qwen3.5-9B features for the segmentation and grams heads."""
import argparse
import csv
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
BASE = STUDY.parent / 'ingredient_qwen35/base_model'
CACHE = Path('/tmp/nutri_seg_v3/features_v1')
PROMPT = 'Inspect the whole meal photograph. Separate each visible food portion, identify its food type and estimate its mass in grams.'
SIDE = 448

def load_image(path):
    with Image.open(path) as im:
        return ImageOps.pad(ImageOps.exif_transpose(im).convert('RGB'), (SIDE,SIDE),
                            method=Image.Resampling.BILINEAR, color=(0,0,0))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--rank',type=int);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--batch',type=int,default=10)
    a=ap.parse_args();torch.set_num_threads(2);torch.set_grad_enabled(False)
    proc=AutoProcessor.from_pretrained(BASE,local_files_only=True)
    # Text precedes visual token positions so the last decoder layer sees the task.
    chat=[{'role':'user','content':[{'type':'text','text':PROMPT},{'type':'image'}]}]
    prefix=proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    assert prefix.index(PROMPT)<prefix.index('<|image_pad|>')
    all_rows=[]
    for n in ('train_dfood','test_extended'):
        all_rows+=list(csv.DictReader((STUDY/'manifests'/f'{n}.csv').open()))
    assert len(all_rows)==len({r['dish_id'] for r in all_rows})
    CACHE.mkdir(parents=True,exist_ok=True)
    work=[r for i,r in enumerate(all_rows) if i%a.workers==a.rank and not (CACHE/(r['dish_id']+'.npz')).exists()]
    device=torch.device('cuda',0)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(BASE,dtype=torch.bfloat16,local_files_only=True,
                                                    attn_implementation='sdpa',device_map={'':0}).eval()
    premerge={}
    def record(_m,args):
        premerge['x']=args[0]
    hook=model.model.visual.merger.register_forward_pre_hook(record)
    dims=[model.config.vision_config.hidden_size,model.config.text_config.hidden_size]
    gen=torch.Generator(device='cpu').manual_seed(20261201)
    mats=[(torch.randn(d,k,generator=gen)/math.sqrt(d)).to(device=device,dtype=torch.bfloat16) for d,k in zip(dims,[160,256])]
    print('start',a.rank,len(work),'dimensions',dims,flush=True)
    with torch.inference_mode(),ThreadPoolExecutor(5) as pool:
        for first in range(0,len(work),a.batch):
            rows=work[first:first+a.batch]; bs=len(rows)
            ims=list(pool.map(load_image,[r['image_path'] for r in rows]))
            inputs=proc(text=[prefix]*bs,images=ims,padding=True,return_tensors='pt',return_mm_token_type_ids=True).to(device)
            assert torch.all(inputs.image_grid_thw==torch.tensor([1,28,28],device=device))
            ret=model.model(**inputs,use_cache=False,return_dict=True)
            local=F.layer_norm(premerge.pop('x').float(),(dims[0],)).to(torch.bfloat16)@mats[0]
            # Encoder storage scans each 2x2 block before the next block.
            local=local.view(bs,14,14,2,2,-1).permute(0,1,3,2,4,5).reshape(bs,28,28,-1)
            patchmask=inputs.input_ids==model.config.image_token_id
            assert (patchmask.sum(dim=1)==196).all()
            lm=ret.last_hidden_state[patchmask].view(bs,14,14,-1)
            lm=F.layer_norm(lm.float(),(dims[1],)).to(torch.bfloat16)@mats[1]
            local=local.to(torch.float16).cpu().numpy();lm=lm.to(torch.float16).cpu().numpy()
            for i,row in enumerate(rows):
                dst=CACHE/(row['dish_id']+'.npz');tmp=dst.with_suffix('.tmp')
                with tmp.open('wb') as f: np.savez(f,local=local[i],lm=lm[i])
                tmp.replace(dst)
            if first%(a.batch*6)==0:print(first+bs,'/',len(work),flush=True)
    hook.remove()
    print('COMPLETE',a.rank,flush=True)
if __name__=='__main__':main()
