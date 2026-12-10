"""Run the paper's published zero-shot LLaVA baseline on the 649-meal test list."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

HERE = Path(__file__).resolve().parent
VLM = HERE.parents[1]
sys.path.insert(0, str(VLM))
from protocol import prepare_image

BASE = VLM.parent / "NutriScan_baseline"
TEST = BASE / "manifests/author_test_candidate.csv"
IMAGES = BASE / "data/nutrition5k_dataset/imagery/realsense_overhead"
MODEL = HERE.parents[1] / "models" / "llava-1.5-7b-hf"
PROMPT = 'Estimate the calorie value in one serving of this dish. Return a single calorie value in the following format: "[[x]] calories".'
REAL = r"\d+(?:,\d{3})*(?:\.\d+)?"
VALUE = rf"({REAL})(?:\s*(?:to|[-–—])\s*({REAL}))?"


def extracted(text):
    # English “between A and B” specifies the same range as “A to B”.
    text = re.sub(rf'\bbetween\s+({REAL})\s+and\s+({REAL})',r'\1 to \2',text,flags=re.I)
    def value(m):
        a=float(m[0].replace(",",""))
        return (a+float(m[1].replace(",","")))/2 if m[1] else a
    units = r'(?:kcal|(?:kilo)?calorie)s?'
    aggregate = re.compile(r'\b(?:total (?:calori(?:e(?:s| value| content)?|c)|energy)|(?:one|a|single) serving of (?:this|the) (?:dish|meal)|calori(?:e(?:s| value| content)?|c (?:value|content)) (?:of|in|for) (?:the |this )?(?:entire |whole )?(?:dish|meal)|(?:the |this )?(?:entire|whole) (?:dish|meal))\b', re.I)
    entries = list(re.finditer(r"(?:^|\n)\s*(?:\d+[.)]|[-*])\s+", text))
    if entries:
        # Never use a numbered ingredient's own calories as the meal estimate.
        line_end = text.find('\n', entries[-1].end())
        text = text[line_end+1:] if line_end >= 0 else ''
        if not aggregate.search(text) and not re.search(r'\[\[',text):
            return None
    for pat in (rf"\[\[\s*{VALUE}\s*\]\](?!\s*(?:ml|grams?)\b)", rf"\[\s*{VALUE}\s*\]\s*{units}\b"):
        hits=re.findall(pat,text,re.I)
        if hits and len(candidates:={value(m) for m in hits})==1:
            return candidates.pop()
    candidates=[]; totals=[]; density_found=False
    for m in re.finditer(rf'(?<![\d.]){VALUE}\s*{units}\b',text,re.I):
        # A value in kcal/100 g or kcal/mL is an energy density, not a meal total.
        tail=text[m.end():]; prefix=re.split(r'(?<=[.!?])\s+|\n+|;',text[:m.start()])[-1]
        if re.match(r'\s*(?:/\s*|per\s+)(?:\d+(?:\.\d+)?\s*)?(?:(?:g(?:ram)?s?|kg|ml|millilit(?:er|re)s?|oz|ounce[s]?)\b|$)',tail,re.I):
            density_found=True
            continue
        val=value(m.groups()); candidates.append(val)
        if aggregate.search(prefix) and not re.match(r'\s+from (?:the |a |an )?',tail,re.I):
            totals.append(val)
    if totals:
        return totals[-1]
    if candidates and not density_found and len(set(candidates))==1:
        return candidates[0]
    m=re.fullmatch(rf'\s*{VALUE}\s*',text,re.I)
    if m:
        return value(m.groups())
    return None


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--model",type=Path,default=MODEL)
    p.add_argument("--model-manifest",type=Path,default=HERE/'manifest.json')
    p.add_argument("--out",type=Path,default=HERE/"evaluation")
    p.add_argument("--reuse-responses",type=Path,help="Reuse saved generations and finish the remaining retries under the same budget")
    p.add_argument("--volumes",type=Path,help="Per-meal estimated food volumes in mL")
    p.add_argument("--fallback",type=Path,help="Paired RGB-only results if the mask is unavailable")
    p.add_argument("--start",type=int,default=0,help="First row to infer; must align with a batch")
    p.add_argument("--stop",type=int,help="Exclusive row ceiling for this worker")
    args=p.parse_args()
    ids=[r["dish_id"] for r in csv.DictReader(TEST.open())]
    out=args.out;out.mkdir(exist_ok=True,parents=True)
    batches=out/"batches";batches.mkdir(exist_ok=True)
    reused = {}
    if args.reuse_responses:
        reused = {r['dish_id']:r['responses'] for r in map(json.loads, args.reuse_responses.open())}
        assert set(reused) == set(ids)
    volumes, fallback = {}, {}
    if args.volumes:
        volumes={r['dish_id']:r['volume_ml'] for r in map(json.loads,args.volumes.open())}
        assert set(volumes)==set(ids)
    if args.fallback and args.fallback.exists():
        fallback={r['dish_id']:r for r in map(json.loads,args.fallback.open())}
        assert set(fallback)==set(ids)
    proc=AutoProcessor.from_pretrained(args.model,local_files_only=True)
    proc.tokenizer.padding_side="left"
    torch.set_num_threads(3);torch.manual_seed(42)
    model=LlavaForConditionalGeneration.from_pretrained(args.model,local_files_only=True,dtype=torch.float16,attn_implementation="sdpa",device_map={"":0}).eval()
    def question(d):
        amount=volumes.get(d)
        return PROMPT if amount is None else PROMPT.replace(' Return ', f' You can use the volume information of the dish: {amount:.0f} ml. Return ')
    def chat(q):
        return proc.apply_chat_template([{"role":"user","content":[{"type":"image"},{"type":"text","text":q}]}],tokenize=False,add_generation_prompt=True)
    assert args.start%args.batch_size==0
    for off in range(args.start,min(args.stop or len(ids),len(ids)),args.batch_size):
        dishes=ids[off:off+args.batch_size]
        dest=batches/f"{off:04}.jsonl"
        if dest.exists():
            assert [r["dish_id"] for r in map(json.loads,dest.open())]==dishes
            continue
        images=[prepare_image(IMAGES/i/"rgb.png") for i in dishes]
        rows=[dict(dish_id=i,responses=[],prediction=None) for i in dishes]
        for r in rows:
            if args.volumes:
                r['volume_ml']=volumes[r['dish_id']]
                r['uses_volume']=r['volume_ml'] is not None
                if not r['uses_volume'] and args.fallback:
                    b=fallback.get(r['dish_id'],{'responses':[],'prediction':None});r.update(responses=b['responses'],prediction=b['prediction'],fallback_to_rgb=True)
                    continue
            for response in reused.get(r['dish_id'], []):
                r['responses'].append(response)
                x=extracted(response)
                if x is not None:
                    r['prediction']={'calories_kcal':x}
                    break
        for attempt in range(6):
            remaining=[i for i,r in enumerate(rows) if r["prediction"] is None and len(r['responses'])==attempt and not r.get('fallback_to_rgb')]
            if not remaining:continue
            inputs=proc(text=[chat(question(dishes[i])) for i in remaining],images=[images[i] for i in remaining],return_tensors="pt",padding=True).to(device="cuda",dtype=torch.float16)
            if attempt:
                torch.manual_seed(42+off*6+attempt)
            with torch.inference_mode():
                tokens=model.generate(**inputs,do_sample=attempt>0,max_new_tokens=160,pad_token_id=proc.tokenizer.pad_token_id,**({"temperature":0.2} if attempt else {}))
            texts=proc.batch_decode(tokens[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)
            for i,s in zip(remaining,texts):
                rows[i]["responses"].append(s)
                x=extracted(s)
                if x is not None: rows[i]["prediction"]={"calories_kcal":x}
        tmp=dest.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows));tmp.replace(dest)
        print(f"Complete {off+len(dishes)}/{len(ids)}, valid {sum(x['prediction'] is not None for x in rows)}/{len(dishes)}",flush=True)
    allrows=[r for f in sorted(batches.glob("*.jsonl")) for r in map(json.loads,f.open())]
    if len(allrows)!=len(ids) and (args.start or args.stop):
        return
    assert [r['dish_id'] for r in allrows]==ids
    (out/"predictions.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in allrows))
    manifest=json.loads(args.model_manifest.read_text())
    config={"model":manifest['id'],"revision":manifest['sha'],"prompt":chat(PROMPT),"volume_instruction_after_question":'You can use the volume information of the dish: {volume:.0f} ml.' if volumes else None,"source_model":"released original LLaVA-1.5 base model","trained_adapter":None,"seed":42,"batch_size":args.batch_size,"decoded_tokens_max":160,"retries":5,"retry_temperature":0.2,"range_aggregation":"midpoint","images":"whole field preserved at 336 square using project prepare_image()","manifest_sha256":hashlib.sha256(TEST.read_bytes()).hexdigest()}
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n")

if __name__=="__main__":main()
