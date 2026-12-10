"""Re-implement the four S1 prompting conditions for local Mistral via Ollama."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import io
import inspect
import json
import math
from pathlib import Path
import re
import time

import requests
from PIL import Image

from inputs import BASE, FIELDS, IMAGES, RESULTS, annotations, query_ids

MODEL = "mistral-small3.2:24b"
FIELDS = tuple(FIELDS)
MODES = ("vanilla_meal", "rag_meal", "vanilla_item", "rag_item")
WHOLE_INSTRUCTION = (
    "Estimate the weight of the complete meal in grams and its energy in kcal, "
    "carbohydrate, protein and fat in grams. Include an overall confidence score between "
    "zero and one, and briefly explain the visible evidence supporting the estimates."
)
ITEM_INSTRUCTION = (
    "Identify each visually distinguishable edible food by its colour, texture, shape or "
    "boundary. Use the most specific supported label as lowercase words joined by underscores. "
    "For each food, estimate its weight in grams, its energy in kcal and its carbohydrate, "
    "protein and fat in grams. Give one confidence score from zero to one for each food "
    "and briefly explain the visual evidence for its identification and nutritional estimates."
)

def schema(by_item):
    fields = {field: {"type": "number","minimum":0} for field in FIELDS}
    fields.update(confidence={"type":"number","minimum":0,"maximum":1}, evidence={"type":"string"})
    if by_item:
        fields = {"food":{"type":"string"}, **fields}
    obj = {"type":"object","additionalProperties":False,"properties":fields,"required":list(fields)}
    if by_item:
        return {"type":"object","properties":{"items":{"type":"array","items":obj}},"required":["items"],"additionalProperties":False}
    return obj

@lru_cache(maxsize=200)
def photo(dish):
    with Image.open(IMAGES/dish/"rgb.png") as im:
        im=im.convert("RGB")
        im.thumbnail((800,800),Image.Resampling.LANCZOS)
        buf=io.BytesIO()
        im.save(buf,format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")

def messages(dish, mode, neighbors, training):
    by_item=mode.endswith("item")
    task=ITEM_INSTRUCTION if by_item else WHOLE_INSTRUCTION
    system="Analyze the nutrition of the query meal photograph. "
    parts=[]
    pictures=[]
    if mode.startswith("rag"):
        system+=("Reference photographs include item-level and whole-meal nutrition annotations. "
                 "Use them as visual guides to estimate the query. ")
        parts.append("Reference meals, from most similar to least similar:")
        for i,record in enumerate(neighbors[dish],start=1):
            name=record["dish_id"]
            pictures.append(photo(name))
            parts.append(f"Reference {i}: [img]\nNutrition: "+json.dumps(training[name],separators=(",",":")))
    system+=task+" Return only the requested structured JSON."
    parts.extend(["Query meal: [img]", task])
    pictures.append(photo(dish))
    return [{"role":"system","content":system},
            {"role":"user","content":"\n".join(parts),"images":pictures}]

def normalize(obj,by_item):
    values=obj["items"] if by_item else [obj]
    if not isinstance(values,list):
        raise ValueError("invalid items")
    for item in values:
        if by_item and (not isinstance(item["food"],str) or not item["food"].strip()):
            raise ValueError("invalid item name")
        if any(type(item[k]) not in (float,int) or not math.isfinite(item[k]) or item[k]<0 for k in FIELDS):
            raise ValueError("invalid nutrition fields")
    return {k:math.fsum(item[k] for item in values) for k in FIELDS}

def protocol_digest():
    parts=[WHOLE_INSTRUCTION, ITEM_INSTRUCTION, *FIELDS,
           *(inspect.getsource(f) for f in (schema,photo,messages,normalize))]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    p.add_argument("--ports",type=int,nargs="+",required=True)
    p.add_argument("--parallel",type=int,default=4)
    p.add_argument("--limit",type=int)
    p.add_argument("--smoke",action="store_true",help="Run the first real query per condition and retain it for the full evaluation.")
    p.add_argument("--strict-library",action="store_true",help="Use only the joint official-depth and course training reference pool, and the 90 held-out queries.")
    p.add_argument("--output",type=Path)
    p.add_argument("--context",type=int,default=8192)
    args=p.parse_args()
    args.output=args.output or (RESULTS/"ollama_official90" if args.strict_library else RESULTS)
    args.output.mkdir(parents=True,exist_ok=True)
    has_refs=any(m.startswith("rag") for m in args.modes)
    neighbors_path=RESULTS/("neighbors_official90.json" if args.strict_library else "neighbors.json")
    neighbors=json.loads(neighbors_path.read_bytes()) if has_refs else {}
    training=annotations() if has_refs else {}
    ids=query_ids()
    if args.strict_library:
        split=BASE/"data/nutrition5k_dataset/dish_ids/splits"
        held=set((split/"depth_test_ids.txt").read_text().split())
        eligible=set((split/"depth_train_ids.txt").read_text().split())
        ids=[d for d in ids if d in held]
        training={d:a for d,a in training.items() if d in eligible}
        assert len(ids)==90
        if has_refs:
            assert len(training)==2182 and set(neighbors)==set(ids) and set(ids).isdisjoint(training)
            for records in neighbors.values():
                assert len(records)==5 and all(r["dish_id"] in training for r in records)
    if args.limit and args.output==RESULTS: p.error("Use separate output for a smoke test")
    ids=ids[:args.limit]
    server_tags=[]
    for port in args.ports:
        res=requests.get(f"http://127.0.0.1:{port}/api/tags",timeout=15,proxies={"http":None,"https":None,"all":None});res.raise_for_status()
        tag=next(m for m in res.json()["models"] if m["name"]==MODEL)
        server_tags.append(tag["digest"])
    assert len(set(server_tags))==1
    for mode in args.modes:
        by_item=mode.endswith("item")
        cache=args.output/("."+mode)
        cache.mkdir(exist_ok=True)
        settings={"model":MODEL,"tag_digest":server_tags[0],"mode":mode,"seed":42,"temperature":0,
                  "max_tokens":1536,"context":args.context,"max_image_side":800,
                  "truncate":False,"shift":False,
                  "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "request_protocol_sha256":protocol_digest(),
                  "queries":ids,"training_refs":("2182 joint official-depth and course train meals only" if args.strict_library else "2595 Nutrition5k train meals only") if mode.startswith("rag") else None,
                  "neighbors_sha256":hashlib.sha256(neighbors_path.read_bytes()).hexdigest() if mode.startswith("rag") else None}
        meta=args.output/(mode+".config.json")
        if meta.is_file():
            prior=json.loads(meta.read_text())
            # Preserve the source revision that created the run. Changes to CLI
            # scheduling do not invalidate matching input, prompt and model settings.
            if {**settings,"runner_sha256":prior["runner_sha256"]}!=prior:
                raise ValueError(f"Run settings changed for {mode}")
        else:
            meta.write_text(json.dumps(settings,indent=2)+"\n")
        def one(job):
            dish,port=job
            dest=cache/(dish+".json")
            if dest.exists(): return json.loads(dest.read_text())
            full_messages=messages(dish,mode,neighbors,training)
            count=len(full_messages[-1]["images"])
            assert count==full_messages[-1]["content"].count("[img]")== (1+len(neighbors[dish]) if mode.startswith("rag") else 1)
            payload={"model":MODEL,"stream":False,"messages":full_messages,"truncate":False,"shift":False,
                     "format":schema(by_item),"keep_alive":-1,
                     "options":{"temperature":0,"seed":42,"num_ctx":args.context,"num_predict":1536}}
            local={"http":None,"https":None,"all":None}
            if args.smoke:
                render=requests.post(f"http://127.0.0.1:{port}/api/chat",json={**payload,"_debug_render_only":True},timeout=(10,300),proxies=local)
                render.raise_for_status()
                info=render.json()["_debug_info"]
                image_ids=[int(i) for i in re.findall(r"\[img-(\d+)\]",info["rendered_template"])]
                assert info["image_count"]==count and image_ids==list(range(count)), (count,image_ids)
                (args.output/(mode+".render.json")).write_text(json.dumps(info,indent=2)+"\n")
            for attempt in range(3):
                try:
                    r=requests.post(f"http://127.0.0.1:{port}/api/chat",json=payload,timeout=(10,900),
                                    proxies=local)
                    if not r.ok: raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
                    result=r.json()
                    break
                except (requests.RequestException,RuntimeError):
                    if attempt==2: raise
                    time.sleep(3*(attempt+1))
            raw=result["message"]["content"]
            try: pred=normalize(json.loads(raw),by_item)
            except (ValueError,TypeError,KeyError): pred=None
            out={"dish_id":dish,"prediction":pred,"response":raw,"finish":result.get("done_reason"),
                 "tokens":result.get("eval_count"),"context_tokens":result.get("prompt_eval_count"),
                 "image_count":count,"server_port":port,"eval_duration_ns":result.get("eval_duration"),
                 "prompt_eval_duration_ns":result.get("prompt_eval_duration")}
            tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(out)+"\n");tmp.replace(dest)
            return out
        with ThreadPoolExecutor(args.parallel*len(args.ports)) as threads:
            records=[]
            selected=ids[:1] if args.smoke else ids
            for n, row in enumerate(threads.map(one,[(dish,args.ports[i%len(args.ports)]) for i,dish in enumerate(selected)]),1):
                records.append(row)
                if n%32==0 or n==len(ids): print(mode,n,"/",len(ids),flush=True)
        if args.smoke:
            ps=requests.get(f"http://127.0.0.1:{args.ports[0]}/api/ps",timeout=15,
                            proxies={"http":None,"https":None,"all":None})
            ps.raise_for_status()
            loaded=next(m for m in ps.json()["models"] if m["name"]==MODEL)
            assert loaded["size_vram"]>0
            (args.output/(mode+".gpu.json")).write_text(json.dumps(loaded,indent=2)+"\n")
            print(mode,"smoke",{k:v for k,v in records[0].items() if k!="response"},flush=True)
            continue
        temp=args.output/(mode+".tmp")
        temp.write_text("".join(json.dumps(r)+"\n" for r in records))
        temp.replace(args.output/(mode+".jsonl"))

if __name__=="__main__":
    main()
