"""Independently verify the exported metrics using original Nutrition5k cafe CSVs."""
import csv
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/"NutriScan_baseline"
OUT=HERE/"comparison"
FIELDS=["calories_kcal","mass_g","fat_g","carb_g","protein_g"]


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def main():
    src=BASE/"data/nutrition5k_dataset"
    raw={}
    for file in sorted((src/"metadata").glob("dish_metadata_cafe*.csv")):
        with file.open(encoding="latin1",newline="") as f:
            for r in csv.reader(f):
                curr=tuple(float(v) for v in r[1:6])
                assert r[0] not in raw or raw[r[0]]==curr
                raw[r[0]]=curr
    expected={r["dish_id"] for r in read_csv(BASE/"manifests/author_test_candidate.csv")}
    assert len(expected)==649 and expected<=raw.keys()
    official=set((src/"dish_ids/splits/depth_test_ids.txt").read_text().split())
    clean=expected & official
    assert len(clean)==90
    table={}
    for r in read_csv(OUT/"per_meal.csv"):
        key=(r["model"],r["dish_id"])
        assert key not in table
        assert r["dish_id"] in expected
        assert (r["foodlmm_author_split"]=="test")==(r["dish_id"] in clean)
        for field,v in zip(FIELDS,raw[r["dish_id"]]):
            assert math.isclose(float(r["true_"+field]),v,rel_tol=1e-10,abs_tol=1e-7)
        table[key]=r
    summary=read_csv(OUT/"metrics.csv")
    models={r["model"] for r in summary if r["group"]=="all649"}
    paired={d for d in expected if all(table[(m,d)]["pred_calories_kcal"]!="" for m in models)}
    subsets={"all649":expected,"foodlmm_test90":clean,"paired_all":paired,"paired_foodlmm_test90":paired&clean}
    recorded=json.loads((OUT/"subsets.json").read_text())
    assert all(set(recorded[k])==v for k,v in subsets.items())
    subsets["official_reference_pool_90"]=clean
    for r in summary:
        ids=subsets[r["group"]]
        assert int(r["group_n"])==len(ids)
        for field,idx in zip(FIELDS,range(5)):
            err=[]
            for d in ids:
                val=table[(r["model"],d)]["pred_"+field]
                if val:
                    err.append(abs(float(val)-raw[d][idx]))
            assert int(r[field+"_n"])==len(err), (r["model"],field)
            if err:
                known=math.fsum(err)/len(err)
                assert math.isclose(known,float(r[field+"_mae"]),abs_tol=1e-8,rel_tol=1e-12),(r["model"],field)
            else:
                assert r[field+"_mae"]==""
    result={"tested_models_on_649":len(models),"rows_including_official_reference_sensitivity":len(table),
            "test_dishes":len(expected),"official_test_intersection":len(clean),"all_model_energy_intersection":len(paired),
            "all_model_and_official_intersection":len(paired&clean),"rows_of_metrics_verified":len(summary),
            "fields_per_row":FIELDS,"original_truth_source":"Nutrition5k dish_metadata_cafe1.csv and dish_metadata_cafe2.csv"}
    (OUT/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
