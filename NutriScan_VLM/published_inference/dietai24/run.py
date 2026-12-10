"""Local DietAI24 protocol port using Qwen3.5-9B and the public 2019–20 FNDDS."""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import Qwen3_5ForConditionalGeneration

HERE = Path(__file__).resolve().parent
VLM = HERE.parents[1]
BASE = VLM.parent / "NutriScan_baseline"
MANIFEST = BASE / "manifests/author_test_candidate.csv"
IMAGE_DIR = BASE / "data/nutrition5k_dataset/imagery/realsense_overhead"
MODELDIR = VLM / "ingredient_qwen35/base_model"
DATABASE = HERE / "FNDDS_2019-2020.zip"
sys.path.insert(0, str(VLM / "ingredient_qwen35"))
from q35_protocol import load_processor, prepare_image, render_prompt

DESCRIBE = (
    "Identify all the distinct food components actually served on this plate. Describe each "
    "by a short food name, an alternate USDA food-search phrase, and any visible preparation. "
    "For composite foods, select either the mixed dish or its visible components and do not count both. "
    "Use one line per component as: food name | alternative search phrase. No amounts, "
    "nutrition numbers, markdown, numbering or commentary. If the plate is empty, answer EMPTY."
)
NUTRIENTS = {1008: "calories_kcal", 1003: "protein_g", 1005: "carb_g", 1004: "fat_g"}


def parse_array(s):
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", s, flags=re.I)
    v = json.loads(s)
    if type(v) is not list:
        raise ValueError("Expected array")
    return v


def parse_names(s):
    if s.strip().upper().rstrip(".") == "EMPTY":
        return []
    res = []
    for l in s.splitlines():
        l = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", l).strip()
        if not l or l.startswith("```"):
            continue
        if "|" not in l or len(l) > 180:
            raise ValueError("Invalid food-description line")
        q = [v.strip() for v in l.split("|") if v.strip()]
        if not q:
            raise ValueError("Missing food names")
        res.append(q)
    if not res:
        raise ValueError("Missing food list")
    return res


class Catalog:
    def __init__(self, db):
        with zipfile.ZipFile(db) as z:
            data = json.load(z.open(z.namelist()[0]))["SurveyFoods"]
        self.foods = []
        terms = []
        self.term_codes = []
        for r in data:
            portions = sorted(r["foodPortions"], key=lambda p: p["sequenceNumber"])
            portions = [(p["portionDescription"], p["gramWeight"]) for p in portions if p["gramWeight"] > 0]
            nutrients = {NUTRIENTS[n["nutrient"]["id"]]: n["amount"] for n in r["foodNutrients"] if n["nutrient"]["id"] in NUTRIENTS}
            # The 28 recipe-only commodity codes have no household portion in FNDDS.
            if not portions:
                continue
            if len(nutrients) != 4:
                raise ValueError(r["foodCode"])
            aliases = [a["value"] for a in r["foodAttributes"] if a["foodAttributeType"]["name"] == "Additional Description"]
            for name in [r["description"], *aliases]:
                self.term_codes.append(len(self.foods))
                terms.append(name)
            self.foods.append(dict(code=r["foodCode"], label=r["description"], portions=portions, per100=nutrients))
        self.ids = np.asarray(self.term_codes)
        self.vec = [TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode"), TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), strip_accents="unicode")]
        self.vectors = [v.fit_transform(terms) for v in self.vec]
        self.cache = {}

    def retrieve(self, names):
        key = tuple(names)
        if key not in self.cache:
            parts = [(v.transform(names) @ index.T).toarray() for v, index in zip(self.vec, self.vectors)]
            similarities = (.6 * parts[0] + .4 * parts[1]).max(0)
            best = np.zeros(len(self.foods))
            np.maximum.at(best, self.ids, similarities)
            self.cache[key] = list(map(int, np.argsort(-best, kind="stable")[:8]))
        return self.cache[key]


def select_prompt(foods, menus, catalog):
    rows = []
    for i, (queries, menu) in enumerate(zip(foods, menus), 1):
        rows.append(f"Food {i}: {queries[0]}\n" + "\n".join(f"{j}. {catalog.foods[idx]['label']}" for j,idx in enumerate(menu,1)))
    return ("Compare the meal photograph with these USDA FNDDS food descriptions. For each food "
            "listed below choose its most appropriate preparation and food code by option number. "
            "Return only a JSON array of integers in the food order, one number from 1 to 8 per food.\n" + "\n".join(rows) +
            f"\nThere are {len(foods)} foods. Output only the array of {len(foods)} option numbers.")


def portion_prompt(selected):
    rows = []
    for i, entry in enumerate(selected,1):
        options = "; ".join(f"{j}: {s}" for j,(s,_) in enumerate(entry["portions"],1))
        rows.append(f"{i}. {entry['label']} — {options}")
    return ("Inspect the photograph and estimate the portion actually served for each food, using "
            "the USDA household measures below. Select a unit index and the number of those units. "
            "Use decimal fractions for a partial unit; a small portion of a one-cup unit may be 0.15 or 0.25. "
            "Each pair is [unit_index, count]. Return only a JSON array of pairs, one for each listed food in order.\n" + "\n".join(rows) +
            f"\nThere are {len(selected)} foods. Output an array of {len(selected)} pairs. Use a decimal number like 0.5 for half a unit.")


def validate_codes(raw, n):
    a = parse_array(raw)
    if len(a) != n or not all(type(x) is int and 1 <= x <= 8 for x in a):
        raise ValueError("Invalid candidate choice")
    return a


def validate_portions(raw, selected):
    a = parse_array(raw)
    if len(a) != len(selected):
        raise ValueError("Missing portion choice")
    for pair, row in zip(a,selected):
        if not (isinstance(pair,list) and len(pair) == 2 and type(pair[0]) is int and 1 <= pair[0] <= len(row["portions"]) and type(pair[1]) in (int, float) and math.isfinite(pair[1]) and pair[1] > 0):
            raise ValueError("Invalid portion unit or quantity")
    return a


def totals(selected, portions):
    values = dict.fromkeys(["calories_kcal","mass_g","protein_g","carb_g","fat_g"],0.)
    detail = []
    for food,(unit, count) in zip(selected,portions):
        name,unit_grams = food["portions"][unit-1]
        mass = unit_grams * count
        item = {k:d*mass/100 for k,d in food["per100"].items()}
        item["mass_g"] = mass
        for k,v in item.items():
            values[k] += v
        detail.append(dict(food_code=food["code"], label=food["label"], unit=name, count=count, grams_per_unit=unit_grams, total=item))
    return values, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size",type=int,default=16)
    parser.add_argument("--out",type=Path,default=HERE/"evaluation")
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    ids = [r["dish_id"] for r in csv.DictReader(MANIFEST.open())][:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out/"batches"
    cache.mkdir(exist_ok=True)
    catalog = Catalog(DATABASE)
    torch.set_num_threads(3)
    proc = load_processor(MODELDIR)
    proc.tokenizer.padding_side = "left"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(MODELDIR, local_files_only=True, dtype=torch.bfloat16, device_map={"":0}, attn_implementation="sdpa").eval()
    ends=model.generation_config.eos_token_id
    eos=set(ends if isinstance(ends,list) else [ends]) | {proc.tokenizer.eos_token_id}

    @torch.inference_mode()
    def generate(images,prompts,limit,prefill):
        inp=proc(text=[render_prompt(proc, p)+prefill for p in prompts], images=images, padding=True, return_tensors="pt",return_mm_token_type_ids=True).to("cuda")
        out=model.generate(**inp, do_sample=False, num_beams=1, max_new_tokens=limit, eos_token_id=sorted(eos), pad_token_id=proc.tokenizer.pad_token_id)
        return [prefill+ans for ans in proc.tokenizer.batch_decode(out[:,inp.input_ids.shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)]

    for offset in range(0,len(ids),args.batch_size):
        chunk=ids[offset:offset+args.batch_size]
        f=cache/f"{offset:04d}.jsonl"
        if f.exists():
            assert [r["dish_id"] for r in map(json.loads,f.open())]==chunk
            continue
        images=[prepare_image(IMAGE_DIR/d/"rgb.png") for d in chunk]
        rows=[dict(dish_id=d,prediction=None) for d in chunk]

        def stage(indices, prompts, parse, field, limit):
            if not indices: return {}
            success={}
            for attempt in range(2):
                jj=[j for j,i in enumerate(indices) if i not in success]
                if not jj: break
                texts=[prompts[j]+("\nFollow the exact output format and output exactly one entry per food." if attempt else "") for j in jj]
                raw=generate([images[indices[j]] for j in jj],texts,limit,"" if field=="description_raw" else "[")
                for j,answer in zip(jj,raw):
                    i=indices[j]
                    rows[i].setdefault(field,[]).append(answer)
                    try:
                        success[i]=parse(i,answer)
                    except (ValueError,IndexError,TypeError):
                        pass
            return success

        foods=stage(list(range(len(chunk))),[DESCRIBE]*len(chunk),lambda _,s:parse_names(s),"description_raw",240)
        menus={i:[catalog.retrieve(q) for q in v] for i,v in foods.items() if v}
        for i,m in menus.items():
            rows[i]["candidates"]=[[catalog.foods[x]["code"] for x in options] for options in m]
        chosen=stage(list(menus),[select_prompt(foods[i],menus[i],catalog) for i in menus],lambda i,s:validate_codes(s,len(menus[i])),"selection_raw",96)
        selected={i:[catalog.foods[m[j-1]] for m,j in zip(menus[i],indices)] for i,indices in chosen.items()}
        portions=stage(list(selected),[portion_prompt(selected[i]) for i in selected], lambda i,s:validate_portions(s,selected[i]),"portion_raw",180)
        for i,p in portions.items():
            rows[i]["prediction"],rows[i]["portions"]=totals(selected[i],p)
        for i,v in foods.items():
            if not v:
                rows[i]["prediction"],rows[i]["portions"]=totals([],[])
        tmp=f.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(row,allow_nan=False)+"\n" for row in rows))
        tmp.replace(f)
        print(f"Complete {offset+len(chunk)}/{len(ids)} meals, {sum(r['prediction'] is not None for r in rows)}/{len(rows)} valid in batch",flush=True)
    allrows=[json.loads(l) for f in sorted(cache.glob("*.jsonl")) for l in f.read_text().splitlines()]
    assert [r["dish_id"] for r in allrows]==ids
    (args.out/"predictions.jsonl").write_text("".join(json.dumps(row,allow_nan=False)+"\n" for row in allrows))
    audit=dict(fndds_foods=len(catalog.foods),database_sha256=hashlib.sha256(DATABASE.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),model=str(MODELDIR),gpu=torch.cuda.get_device_name(0),n=len(ids),valid=sum(r["prediction"] is not None for r in allrows))
    (args.out/"config.json").write_text(json.dumps(audit,indent=2)+"\n")

if __name__=="__main__":
    main()
