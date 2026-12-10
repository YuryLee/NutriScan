"""Join the exact six runs by dish ID and score their shared evaluation images."""
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
VLM = HERE.parent
BASE = VLM.parent / "NutriScan_baseline"
sys.path.insert(0, str(VLM))
from scripts.evaluate import FIELDS, TARGETS, parse_response
M = HERE/"manifests"
OUTPUT = HERE/"comparison"
LABELS = {"released":"ResNet-50 作者权重", "resnet_dfood":"ResNet-50 → DFood 微调", "zero":"Qwen3.5-9B 零样本", "n5k":"Qwen3.5-9B 仅 Nutrition5k LoRA", "joint":"Qwen3.5-9B 两库联合 LoRA", "seg":"Qwen3.5-9B 分割、估重及查表"}
COHORTS = {"cafe1":"第一食堂", "cafe2":"第二食堂", "dfood":"DFood-TJ 原始评估区", "dfood_clean":"DFood-TJ 去重评估区"}

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))

def write(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def score():
    OUTPUT.mkdir(exist_ok=True)
    manifest=read(M/"test_extended.csv")
    truth={r["dish_id"]:tuple(float(r[f]) for f in TARGETS) for r in manifest}
    assert len(manifest)==len(truth)==1533
    by_cohort={c:[r["dish_id"] for r in manifest if r["domain"]==c] for c in ("cafe1","cafe2","dfood")}
    by_cohort["dfood_clean"]=[r["dish_id"] for r in read(M/"test_dfood_clean.csv")]
    requests={model:{} for model in LABELS}
    def add(model,dish,status,values):
        if dish not in truth:return
        records=requests[model]
        assert dish not in records,(model,dish)
        assert values is None or (len(values)==5 and all(math.isfinite(x) for x in values))
        records[dish]=status,values
    def numeric(model,p):
        for r in read(p):
            d=r["dish_id"]
            if d not in truth:continue
            for i,k in enumerate(TARGETS):
                if "true_"+k in r:assert math.isclose(float(r["true_"+k]),truth[d][i],rel_tol=1e-6,abs_tol=1e-4),(model,d,k)
            vals=[r["pred_"+k] for k in TARGETS]
            add(model,d,r.get("status","numeric"),tuple(map(float,vals)) if all(v!="" for v in vals) else None)
    def generated(model,p):
        with p.open() as f:
            for l in f:
                r=json.loads(l);status,v=parse_response(r["response"])
                add(model,r["dish_id"],status,tuple(v[k] for k in FIELDS) if v is not None else None)
    numeric("released",BASE/"reference/author_split_predictions.csv")
    for pre in ("external_holdout","chinese_external"):
        numeric("released",VLM/pre/"resnet50_predictions.csv")
        generated("zero",VLM/pre/"direct9b_zero/raw.jsonl")
        generated("n5k",VLM/pre/"direct9b/direct_lora_raw.jsonl")
    numeric("released",HERE/"resnet_dfood/released_extra_predictions.csv")
    numeric("resnet_dfood",HERE/"resnet_dfood/predictions.csv")
    generated("zero",VLM/"direct_qwen35/results/direct_zeroshot_raw.jsonl")
    generated("n5k",VLM/"direct_qwen35/results/direct_lora_raw.jsonl")
    generated("zero",HERE/"joint_direct/extra_zeroshot.jsonl")
    generated("n5k",HERE/"joint_direct/extra_nutrition_lora.jsonl")
    generated("joint",HERE/"joint_direct/predictions.jsonl")
    numeric("seg",HERE/"seg_weight/predictions.csv")
    assert all(records.keys()==truth.keys() for records in requests.values())
    details=[]
    for r in manifest:
        d=r["dish_id"]
        for m,lookup in requests.items():
            status,p=lookup[d]
            rec={"domain":r["domain"],"dish_id":d,"model":m,"status":status}
            rec.update({"true_"+k:truth[d][i] for i,k in enumerate(TARGETS)})
            rec.update({"pred_"+k:p[i] if p is not None else "" for i,k in enumerate(TARGETS)})
            details.append(rec)
    write(OUTPUT/"predictions.csv",details)
    summary=[]
    common_sets={}
    for co,ids in by_cohort.items():
        common_sets[co]={}
        for scope,active in [("all_six",list(requests)),("direct_five",list(requests)[:-1]),("per_model",list(requests))]:
            valid={m:[d for d in ids if requests[m][d][1] is not None] for m in active}
            common=set.intersection(*(set(ds) for ds in valid.values()))
            if scope!="per_model":common_sets[co][scope]=sorted(common)
            for m in active:
                selected=[d for d in ids if d in common] if scope!="per_model" else valid[m]
                assert selected
                result={"cohort":co,"scope":scope,"model":m,"attempted":len(ids),"valid":len(valid[m]),"invalid":len(ids)-len(valid[m]),"scored":len(selected)}
                for i,k in enumerate(TARGETS):
                    result[k+"_mae"]=statistics.fmean(abs(requests[m][d][1][i]-truth[d][i]) for d in selected)
                summary.append(result)
    write(OUTPUT/"metrics.csv",summary)
    (OUTPUT/"common_ids.json").write_text(json.dumps(common_sets,indent=2)+"\n")
    print({co:[len(ids),len(common_sets[co]["all_six"])] for co,ids in by_cohort.items()})
    return summary
if __name__=="__main__":score()
