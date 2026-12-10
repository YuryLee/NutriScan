"""Group unresolved 13B requests across meals by retry number to keep decoder batches full."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoProcessor,LlavaForConditionalGeneration
from run import HERE,IMAGES,TEST,PROMPT,extracted,prepare_image

MODEL=HERE.parents[1] / "models" / "llava-1.5-13b-hf"


def write_json(target, value):
    tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(value,allow_nan=False)+'\n');tmp.replace(target)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--volumes',type=Path);p.add_argument('--batch-size',type=int,default=12);p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int);a=p.parse_args()
    ids=[r['dish_id'] for r in csv.DictReader(TEST.open())];own=ids[a.start:a.stop];out=a.out;out.mkdir(exist_ok=True,parents=True);cache=out/'traces';cache.mkdir(exist_ok=True)
    volumes={r['dish_id']:r['volume_ml'] for r in map(json.loads,a.volumes.open())} if a.volumes else {};assert not a.volumes or list(volumes)==ids
    legacy={row['dish_id']:row for f in sorted((out/'batches').glob('*.jsonl')) for row in map(json.loads,f.open())}
    rows={}
    for d in own:
        f=cache/f'{d}.json'
        if f.exists():r=json.loads(f.read_text())
        elif d in legacy:r=legacy[d]
        else:
            r={'dish_id':d,'responses':[],'prediction':None}
            if a.volumes:
                v=volumes[d];r.update(volume_ml=v,uses_volume=v is not None)
                if v is None:r['fallback_to_rgb']=True
        # Reuse the first valid whole-meal value under the audited parser, including
        # a final total that follows a list of distinct ingredient estimates.
        answers=(extracted(s) for s in r['responses']);value=next((v for v in answers if v is not None),None)
        r['prediction']={'calories_kcal':value} if value is not None else None
        rows[d]=r
        write_json(f,r)
    torch.set_num_threads(3);proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True);proc.tokenizer.padding_side='left'
    model=LlavaForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,dtype=torch.float16,attn_implementation='sdpa',device_map={'':0}).eval()
    def chat(q):return proc.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':q}]}],tokenize=False,add_generation_prompt=True)
    for attempt in range(6):
        pending=[d for d in own if rows[d]['prediction'] is None and len(rows[d]['responses'])==attempt and not rows[d].get('fallback_to_rgb')]
        print('Pass',attempt,'pending',len(pending),flush=True)
        for off in range(0,len(pending),a.batch_size):
            dishes=pending[off:off+a.batch_size];texts=[];images=[]
            for d in dishes:
                amount=volumes.get(d);q=PROMPT if amount is None else PROMPT.replace(' Return ',f' You can use the volume information of the dish: {amount:.0f} ml. Return ')
                texts.append(chat(q));images.append(prepare_image(IMAGES/d/'rgb.png'))
            inp=proc(text=texts,images=images,return_tensors='pt',padding=True).to(device='cuda',dtype=torch.float16)
            seed=int.from_bytes(hashlib.sha256(f'42|{attempt}|{dishes[0]}'.encode()).digest()[:4],'big');torch.manual_seed(seed)
            tokens=model.generate(**inp,do_sample=attempt>0,max_new_tokens=160,pad_token_id=proc.tokenizer.pad_token_id,**({'temperature':.2} if attempt else {}))
            answers=proc.batch_decode(tokens[:,inp.input_ids.shape[1]:],skip_special_tokens=True)
            for d, raw in zip(dishes,answers):
                r=rows[d];r['responses'].append(raw);val=extracted(raw)
                if val is not None:r['prediction']={'calories_kcal':val}
                write_json(cache/f'{d}.json',r)
            if (off//a.batch_size)%5==0:print('Pass',attempt,off+len(dishes),len(pending),'peak GB',round(torch.cuda.max_memory_reserved()/1024**3,2),flush=True)
    def finished(r):return r['prediction'] is not None or len(r['responses'])==6 or r.get('fallback_to_rgb')
    assert all(finished(r) for r in rows.values())
    if not all((cache/f'{d}.json').exists() for d in ids):return
    allrows=[json.loads((cache/f'{d}.json').read_text()) for d in ids]
    if not all(finished(r) for r in allrows):return
    f=out/'predictions.jsonl';tmp=f.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in allrows));tmp.replace(f)
    manifest=json.loads((HERE/'geometry/llava13.json').read_text());config=dict(model=manifest['id'],revision=manifest['sha'],trained_adapter=None,prompt=chat(PROMPT),volume_instruction_after_question='You can use the volume information of the dish: {volume:.0f} ml.' if a.volumes else None,decoding='greedy first, up to five 0.2-temperature retries',max_new_tokens=160,image_size=336,batch_size=a.batch_size,seed='42|attempt|first_dish_in_retry_batch sha256 first four bytes',initial_rows_from_prior_complete_batches=sorted(legacy),manifest_sha256=hashlib.sha256(TEST.read_bytes()).hexdigest())
    write_json(out/'config.json',config)

if __name__=='__main__':main()
