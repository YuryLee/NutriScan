"""Check how often similar training scans and copying can explain retrieval gains."""
import csv
import json
from statistics import fmean
from inputs import RESULTS, annotations, manifest, read_neighbors

def main():
    neighbors = read_neighbors()
    train = annotations()
    truth = {r["dish_id"]:float(r["calories"]) for r in manifest("test")}
    close = {d for d,refs in neighbors.items() if abs(int(d[5:])-int(refs[0]["dish_id"][5:])) < 180}
    rows = []
    for label, root in (("Qwen 9B",RESULTS/"qwen35"),("Mistral BF16",RESULTS/"mistral_bf16"),("Mistral Ollama",RESULTS)):
        for mode in ("meal","item"):
            vf,rf = (root/(prefix+"_"+mode+".jsonl") for prefix in ("vanilla","rag"))
            if not vf.exists() or not rf.exists():
                continue
            def preds(path):
                records = (json.loads(line) for line in path.read_text().splitlines())
                return {r["dish_id"]:r["prediction"] for r in records if r["prediction"] is not None}
            vanilla,rag = preds(vf),preds(rf)
            ids = vanilla.keys() & rag.keys()
            for group,valid in (("all",ids),("top1_time_gap_under_180s",ids & close),("top1_time_gap_ge_180s",ids-close)):
                v = fmean(abs(vanilla[d]["calories_kcal"]-truth[d]) for d in valid)
                r = fmean(abs(rag[d]["calories_kcal"]-truth[d]) for d in valid)
                copies = sum(any(all(abs(val-train[x["dish_id"]]["total"][k])<=.05 for k,val in rag[d].items())
                                 for x in neighbors[d]) for d in valid)
                rows.append({"model":label,"output":mode,"subset":group,"paired_n":len(valid),"vanilla_kcal_mae":v,
                             "rag_kcal_mae":r,"rag_minus_vanilla":r-v,"matches_all_five_reference_fields_within_0.05":copies})
    if rows:
        with (RESULTS/"retrieval_audit.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

if __name__=="__main__":
    main()
