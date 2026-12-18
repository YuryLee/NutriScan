"""Build audited food-density, mass, and spatial supervision without opening test labels for training."""
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
import argparse
import csv
import hashlib
import io
import json
import struct

import numpy as np
import openpyxl
from PIL import Image,ImageOps

HERE=Path(__file__).resolve().parent
MAN=HERE.parent/'manifests'
CH=HERE.parents[1]/'chinese_external'
STAGE=Path('/tmp/nutri_seg_v3')
SEG=STAGE/'DFoodTJ-Seg.zip'
NUTR=CH/'source/DFoodTJ-F-Nutr.zip'
DENS=HERE/'DFoodTJ-Nutr.zip'
MASKS=HERE/'aligned_masks'
def rows(p):return list(csv.DictReader(p.open()))
def dump(name,x): (HERE/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def read_table(z,n):
    with ZipFile(z) as arc:
        w=openpyxl.load_workbook(io.BytesIO(arc.read(n)),read_only=True,data_only=True)
        lines=iter(w.worksheets[0].values); names=next(lines)
        for vals in lines:
            if all(v is None for v in vals):continue
            yield dict(zip(names,vals))
        w.close()
def pad_mask(im,side):
    return ImageOps.pad(im,(side,side),method=Image.Resampling.NEAREST,color=0)
def main(items_only=False):
    if not items_only:
        assert (STAGE/'verified').read_text().strip()=='9be5ff1324e0e1db6d320a22cd75e469'
    assert hashlib.md5(DENS.read_bytes()).hexdigest()=='bd3045278be348211ba9ebaca02454e0'
    den={}
    for r in read_table(DENS,'DFoodTJ-Nutr/density.xlsx'):
        if r['Food ID'] is None: continue
        den[int(r['Food ID'])]={'name':r['Food English Name'],'zh':r['Food Chinese Name'],
            'calories':r['Energy mass density (kcal/g)'],'protein':r['Protein mass density (g/g)'],
            'fat':r['Fat mass density (g/g)'],'carb':r['Carbohydrate mass density (g/g)']}
    train=rows(MAN/'train_dfood.csv'); train_ids={r['dish_id'] for r in train}
    source_items=defaultdict(lambda:defaultdict(float))
    for r in read_table(NUTR,'DFoodTJ-F-Nutr/truth/truth_raw.xlsx'):
        if r['Image ID'] is not None: dish='dfood_%06d'%int(r['Image ID'])
        if dish not in train_ids: continue
        cls=int(r['Food ID']);assert cls in den
        source_items[dish][cls]+=float(r['Weight (g)'])
    assert len(source_items)==len(train)
    for r in train:
        assert abs(sum(source_items[r['dish_id']].values())-float(r['mass']))<0.0001
    dump('density.json',den)
    dump('train_items.json',source_items)
    if items_only:
        print(f"Prepared {len(source_items)} training meals and {len(den)} per-gram densities.")
        return
    bypixel=defaultdict(list)
    for r in rows(CH/'image_fingerprints.csv'):
        bypixel[r['pixel_sha256']].append('dfood_%06d'%int(r['source_image_number']))
    pfrom={r['dish_id']:r['participant_group'] for r in rows(CH/'groups.csv')}
    masks=defaultdict(list);sg=ZipFile(SEG)
    entries=[f for f in sg.infolist() if '/img/' in f.filename and not f.is_dir()]
    def inspect(f):
        with Image.open(io.BytesIO(sg.read(f))) as im:
            rgb=ImageOps.exif_transpose(im).convert('RGB')
            h=hashlib.sha256(struct.pack('>II',*rgb.size));h.update(rgb.tobytes())
        return Path(f.filename).stem,h.hexdigest()
    with ThreadPoolExecutor(10) as pool:
        for k,h in pool.map(inspect,entries):masks[h].append(k)
    total_links={d:sorted(masks[h]) for h in bypixel if h in masks for d in bypixel[h]}
    eligible={k:v for k,v in total_links.items() if k in train_ids}
    # Some source RGB repetitions have several released mask files. Always use first SEG ID.
    MASKS.mkdir(exist_ok=True)
    mask_ct={}; sources={}
    for d,ids in sorted(eligible.items()):
        selected=ids[0]; m=Image.open(io.BytesIO(sg.read(f'DFoodTJ-Seg/maskrcnn_groundtruth/{selected}.png')))
        assert m.mode=='L'
        # Keep a larger reference than the predictions for scoring spatial localization.
        img=pad_mask(m,112);arr=np.array(img); labels=np.unique(arr); labels=labels[labels!=0]
        if not len(labels): continue
        np.savez_compressed(MASKS/(d+'.npz'),mask=arr);mask_ct[d]=len(labels);sources[d]=selected
    # Pick a 15% mask holdout by participant hash prior to learning. Discard all their meals
    # from both supervised training objectives, including meals without masks.
    p_mask=Counter(pfrom[d] for d in mask_ct)
    order=sorted(p_mask,key=lambda p:hashlib.sha256(('seg-holdout-v1/'+p).encode()).hexdigest())
    reserve=set();target=len(mask_ct)*0.15
    for p in order:
        if sum(p_mask[q] for q in reserve)>=target:break
        reserve.add(p)
    train_ids=sorted(d for d in train_ids if pfrom[d] not in reserve)
    train_mask_ids=sorted(set(train_ids)&set(mask_ct))
    val_mask_ids=sorted(d for d in mask_ct if pfrom[d] in reserve)
    assert set(train_ids).isdisjoint(val_mask_ids) and set(train_mask_ids).issubset(train_ids)
    mx=max(mask_ct[i] for i in train_mask_ids+val_mask_ids)
    print('max paired masks',mx,flush=True)
    dump('split.json',{'train_food_ids':train_ids,'train_mask_ids':train_mask_ids,'holdout_mask_ids':val_mask_ids,
                        'mask_sources':sources,'holdout_groups':sorted(reserve)})
    dump('alignment_audit.json',{'published_seg_images':len(entries),'published_seg_pixel_unique':len(masks),
            'food_photos_with_pixel_match':len(total_links),'matched_seg_files':sum(len(masks[h]) for h in masks.keys()&bypixel.keys()),
            'raw_656_with_pixel_match':sum(int(d.split('_')[1])>2624 for d in total_links),
            'patient_safe_train_with_masks':len(mask_ct),'mask_train':len(train_mask_ids),'mask_holdout':len(val_mask_ids),
            'weight_train_after_seg_holdout':len(train_ids),'holdout_participants':len(reserve),
            'max_instances_paired':mx,'match':'EXIF-oriented decoded RGB, prefixed width & height, SHA-256; no filename-based matches',
            'official_seg_md5':'9be5ff1324e0e1db6d320a22cd75e469','official_density_md5':'bd3045278be348211ba9ebaca02454e0'})
    print((HERE/'alignment_audit.json').read_text())
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--items-only', action='store_true',
                        help='Prepare food names, weights and density tables without segmentation files.')
    main(items_only=parser.parse_args().items_only)
