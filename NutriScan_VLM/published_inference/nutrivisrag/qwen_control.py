"""Run the published input strategies with the project's unchanged local Qwen backbone."""
import argparse
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from inputs import FIELDS, HERE, IMAGES, RESULTS, annotations, query_ids, read_neighbors
from infer import ITEM_INSTRUCTION, WHOLE_INSTRUCTION, normalize

@lru_cache(maxsize=128)
def load_image(dish):
    with Image.open(IMAGES/dish/"rgb.png") as im:
        rgb=im.convert("RGB")
        rgb.thumbnail((800,800),Image.Resampling.LANCZOS)
        return rgb

def make_input(dish, mode, refs, labels, processor):
    items=mode.endswith("item")
    task=ITEM_INSTRUCTION if items else WHOLE_INSTRUCTION
    system="Analyze the nutrition of the query meal photograph. "
    content=[]
    images=[]
    if mode.startswith("rag"):
        system+="Use the reference images with known item-level and meal-level nutritional values as guidance. "
        for i,r in enumerate(refs[dish],1):
            ref=r["dish_id"]
            content.extend([{"type":"text","text":f"Reference {i}:"},{"type":"image"},
                            {"type":"text","text":json.dumps(labels[ref],separators=(",",":"))}])
            images.append(load_image(ref))
    structure=", ".join(FIELDS)
    if items:
        instruction=f'Return one JSON object with an "items" list. Every item has the fields food, {structure}, confidence and evidence.'
    else:
        instruction=f"Return one JSON object with fields {structure}, confidence and evidence."
    content.extend([{"type":"text","text":"Query meal:"},{"type":"image"},{"type":"text","text":task+" "+instruction}])
    images.append(load_image(dish))
    chat=[{"role":"system","content":system+"Output only structured JSON."},{"role":"user","content":content}]
    prefix=processor.apply_chat_template(chat,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    return prefix,images

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modes",nargs="+",required=True)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--wait-refs",action="store_true")
    p.add_argument("--strict-library",action="store_true")
    p.add_argument("--start",type=int,default=0,help="First query index")
    p.add_argument("--end",type=int,help="Exclusive query index")
    p.add_argument("--max-tokens",type=int,default=1536)
    p.add_argument("--repair",action="store_true",help="Regenerate only failed records, preserving their original answers")
    args=p.parse_args()
    output=RESULTS/("qwen35_official90" if args.strict_library else "qwen35");output.mkdir(parents=True,exist_ok=True)
    model_path=HERE.parents[1]/"ingredient_qwen35/base_model"
    processor=AutoProcessor.from_pretrained(model_path,local_files_only=True)
    processor.tokenizer.padding_side="left"
    model=Qwen3_5ForConditionalGeneration.from_pretrained(model_path,dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa",local_files_only=True).eval()
    labels=annotations()
    ids=query_ids()
    for mode in args.modes:
        if mode.startswith("rag"):
            path=RESULTS/("neighbors_official90.json" if args.strict_library else "neighbors.json")
            while args.wait_refs and not path.exists(): time.sleep(10)
            refs=json.loads(path.read_text())
            if args.strict_library: ids=[d for d in ids if d in refs]

        else: refs={}
        cache=output/("."+mode)
        cache.mkdir(exist_ok=True)
        candidates=ids[args.start:args.end]
        if args.repair:
            candidates=[d for d in candidates if (cache/(d+".json")).is_file()
                        and json.loads((cache/(d+".json")).read_text())["prediction"] is None]
        for start in range(0,len(candidates),args.batch):
            batch=candidates[start:start+args.batch]
            if not args.repair and all((cache/(dish+".json")).is_file() for dish in batch): continue
            feeds=[make_input(dish,mode,refs,labels,processor) for dish in batch]
            inputs=processor(text=[x[0] for x in feeds],images=[im for x in feeds for im in x[1]],padding=True,return_tensors="pt",return_mm_token_type_ids=True).to("cuda")
            with torch.inference_mode():
                output_ids=model.generate(**inputs,do_sample=False,num_beams=1,max_new_tokens=args.max_tokens,
                    eos_token_id=sorted(set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id,list) else [model.generation_config.eos_token_id])|{processor.tokenizer.eos_token_id}),
                    pad_token_id=processor.tokenizer.pad_token_id)
            texts=processor.batch_decode(output_ids[:,inputs.input_ids.shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            for dish,raw in zip(batch,texts):
                text=raw.strip()
                if text.startswith("```json") and text.endswith("```"): text=text[7:-3].strip()
                try: pred=normalize(json.loads(text),mode.endswith("item"))
                except (ValueError,TypeError,KeyError): pred=None
                record={"dish_id":dish,"response":raw,"prediction":pred}
                if args.repair:
                    initial=json.loads((cache/(dish+".json")).read_text())
                    record["initial_response"]=initial.get("initial_response",initial["response"])
                    record["retry_token_limit"]=args.max_tokens
                tmp=cache/(dish+f".{os.getpid()}.tmp");tmp.write_text(json.dumps(record));tmp.replace(cache/(dish+".json"))
            if start%32==0: print(mode,start+len(batch),flush=True)
        raw_file=output/(mode+".jsonl")
        if all((cache/(dish+".json")).is_file() for dish in ids):
            tmp=raw_file.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text("".join((cache/(dish+".json")).read_text()+"\n" for dish in ids))
            tmp.replace(raw_file)

if __name__=="__main__":
    main()
