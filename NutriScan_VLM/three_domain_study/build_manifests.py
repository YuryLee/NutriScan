"""Freeze Nutrition5k and DFood-TJ train/test membership from versioned local inputs."""
import csv
import io
import json
import math
import zipfile
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import openpyxl

HERE = Path(__file__).resolve().parent
VLM = HERE.parent
BASE = VLM.parent / "NutriScan_baseline"
DF = VLM / "chinese_external"
DEST = HERE / "manifests"
CACHE = Path("/tmp/nutriscan_three_domain/raw_dfood")
TARGETS = {"calories":"Calorie (kcal)", "mass":"Weight (g)", "fat":"Fat (g)", "carb":"Carbohydrate (g)", "protein":"Protein (g)"}
COLS = ["dish_id", *TARGETS, "image_path", "domain"]

def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

def save(name, records, keys=COLS):
    path = DEST / (name + ".csv")
    with path.open("w", newline="") as f:
        writer=csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(records)
    return sha256(path.read_bytes()).hexdigest()

def n5(path, domain, include=None):
    image_root = BASE / "data/nutrition5k_dataset/imagery/realsense_overhead"
    return [dict(row, image_path=str(image_root/row["dish_id"]/"rgb.png"),domain=domain)
            for row in rows(path) if include is None or row["dish_id"] in include]

def main():
    DEST.mkdir(exist_ok=True)
    fingerprints={int(i["source_image_number"]):i for i in rows(DF/"image_fingerprints.csv")}
    cleaned={int(i["dish_id"].split("_")[1]):i for i in rows(DF/"manifest_verified.csv")}
    image_rows=defaultdict(list)
    train,dtest,rawtest,extra=[],[],[],[]
    with zipfile.ZipFile(DF/"source/DFoodTJ-F-Nutr.zip") as z:
        sheet=openpyxl.load_workbook(io.BytesIO(z.read("DFoodTJ-F-Nutr/truth/truth_raw.xlsx")),data_only=True,read_only=True)
        it=iter(sheet["Sheet1"].values); keys=next(it)
        for values in it:
            row=dict(zip(keys,values))
            if row["Image ID"] is not None: n=int(row["Image ID"])
            image_rows[n].append(row)
        sheet.close()
        assert list(image_rows)==list(range(1,3281))
        people={n:r[0]["Patient ID"] for n,r in image_rows.items()}
        test_people={people[n] for n in range(2625,3281)}
        forbidden_pixels={fingerprints[n]["pixel_sha256"] for n in image_rows if people[n] in test_people}
        safe=[n for n in image_rows if n<=2624 and people[n] not in test_people and fingerprints[n]["pixel_sha256"] not in forbidden_pixels]
        safe_set=set(safe)
        eligible_log=[]
        for n,r in image_rows.items():
            dish=f"dfood_{n:06d}"
            base=DF/"images"/dish/"rgb.png"
            if n<=2624 and n not in cleaned:
                continue
            if n>=2625 and n not in cleaned:
                base=CACHE/dish/"rgb.png";base.parent.mkdir(parents=True,exist_ok=True)
                if not base.exists() or sha256(base.read_bytes()).hexdigest()!=fingerprints[n]["byte_sha256"]:
                    base.write_bytes(z.read(f"DFoodTJ-F-Nutr/img/{n:06d}.png"))
            item={"dish_id":dish,**{k:round(math.fsum(float(x[v]) for x in r),6) for k,v in TARGETS.items()},"image_path":str(base),"domain":"dfood"}
            if n in cleaned:
                assert all(abs(item[k]-float(cleaned[n][k]))<1e-5 for k in TARGETS)
            if n<=2624:
                if n in safe_set:
                    train.append(item)
            else:
                rawtest.append(item)
                (dtest if n in cleaned else extra).append(item)
        # Training tables expose no patient identifiers. The raw list is for checking auxiliary segmentation supervision.
        eligible_log=[{"source_image_number":n,"pixel_sha256":fingerprints[n]["pixel_sha256"],"byte_sha256":fingerprints[n]["byte_sha256"]} for n in safe]
        save("dfood_patient_safe_raw_train",eligible_log,["source_image_number","pixel_sha256","byte_sha256"])
    c1t=n5(BASE/"manifests/author_test_candidate.csv","cafe1")
    c1r=n5(BASE/"manifests/author_train_candidate.csv","cafe1")
    inv={r["dish_id"] for r in rows(VLM/"external_holdout/inventory.csv") if r["cafe"]=="cafe2"}
    c2=n5(VLM/"external_holdout/manifest.csv","cafe2",inv)
    train_ids={r["dish_id"] for r in train+c1r}
    assert (len(c1r),len(c1t),len(c2),len(dtest),len(rawtest),len(extra))==(2595,649,228,477,656,179)
    assert train_ids.isdisjoint(r["dish_id"] for r in c1t+c2+rawtest)
    assert all(Path(r["image_path"]).is_file() for r in train+c1r+c1t+c2+rawtest)
    hashes={name:save(name,rs) for name,rs in [
        ("train_cafe1",c1r),("train_dfood",train),("train_joint",c1r+train),("test_cafe1",c1t),("test_cafe2",c2),("test_dfood_clean",dtest),("test_dfood_raw",rawtest),("test_dfood_extra",extra),("test_all",c1t+c2+dtest),("test_extended",c1t+c2+rawtest)]}
    clean_train={n for n in cleaned if n<=2624}
    meta={"dfood_raw_train":2624,"dfood_raw_eval":656,"dfood_clean_candidates_train":len(clean_train),"dfood_train_used":len(train),"dfood_train_removed_after_cleaning":len(clean_train)-len(train),"dfood_clean_eval":len(dtest),"excluded_eval_participants":len(test_people),"dfood_train_participants":len({people[int(r["dish_id"].split("_")[-1])] for r in train}),"train_pixel_overlap_with_any_dfood_eval_participant":0,"cafe1_train":len(c1r),"cafe1_test":len(c1t),"cafe2_test":len(c2),"raw_656_extra_vs_clean":len(extra),"joint_train":len(train)+len(c1r),"sha256":hashes}
    (DEST/"split_audit.json").write_text(json.dumps(meta,indent=2)+"\n")
    print({k:v for k,v in meta.items() if k!='sha256'})
if __name__=="__main__":
    main()
