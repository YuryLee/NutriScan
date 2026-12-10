"""Calibrate a single relative-to-metric depth scale using 64 training plates, evaluate on 24 independent plates, then integrate the test food masks."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar

HERE=Path(__file__).resolve().parent
AREA_CM2=.005957
REFERENCE_Q=90


def geometry(d,sensor=False):
    meta=json.loads((HERE/'relative_depth'/f'{d}.json').read_text()); b=meta['box']
    if b is None:return None
    x0,y0,x1,y1=b; m=np.asarray(Image.open(HERE/'masks_final'/f'{d}.png'))[y0:y1,x0:x1]; food=m==2;plate=m==1
    if food.sum()<20 or plate.sum()<100:return None
    z=np.asarray(Image.open(HERE/'relative_depth'/f'{d}.png'),dtype=np.float32)/65535
    ref_z=float(np.percentile(z[plate],REFERENCE_Q));delta_z=ref_z-z[food]
    result={'area_px':int(food.sum()),'visible_plate_px':int(plate.sum()),'ref_z':ref_z,'delta_z':delta_z}
    if sensor:
        depthfile=HERE/'depth_cache/imagery/realsense_overhead'/d/'depth_raw.png'
        depth=np.asarray(Image.open(depthfile),dtype=np.float32)[y0:y1,x0:x1]/100 # 10,000 units/m
        seen=(depth>0)&(depth<50)
        if (seen&plate).sum()<100 or (seen&food).mean()==0:return None
        ref_cm=float(np.percentile(depth[seen&plate],REFERENCE_Q));result.update(ref_cm=ref_cm,valid_sensor=seen[food],delta_cm=ref_cm-depth[food])
    return result


def volume(delta):
    return float(np.maximum(0,delta).sum(dtype=np.float64)*AREA_CM2)


def main():
    p=argparse.ArgumentParser();p.add_argument('--calibration-only',action='store_true');a=p.parse_args()
    split=json.loads((HERE/'split.json').read_text());xx=[];yy=[];rng=np.random.default_rng(1729)
    for d in split['calibration']:
        v=geometry(d,True)
        if v is None:continue
        idx=np.flatnonzero(v['valid_sensor'])
        idx=rng.choice(idx,size=512,replace=(len(idx)<512));xx.extend(v['delta_z'][idx]);yy.extend(v['delta_cm'][idx]);
    xx=np.asarray(xx,dtype=np.float64);yy=np.asarray(yy,dtype=np.float64);assert len(xx)>=20*512
    def huber(slope):
        err=np.abs(slope*xx-yy)
        return np.where(err<=1, .5*err**2, err-.5).mean()
    fit=minimize_scalar(huber,method='bounded',bounds=(0,100));slope=float(fit.x);assert fit.success and 0<slope<100
    valid=[]
    for d in split['depth_validation']:
        v=geometry(d,True)
        if v is None:continue
        mask=v['valid_sensor'];z=volume(v['delta_z'][mask]*slope);sensor=volume(v['delta_cm'][mask]);valid.append(dict(dish_id=d,model_ml=z,depth_sensor_ml=sensor,valid_fraction=float(mask.mean())))
    x=np.array([r['model_ml'] for r in valid]);y=np.array([r['depth_sensor_ml'] for r in valid]);assert len(x)>10
    summary={'calibration_plates':int(len(xx)/512),'calibration_pool':len(split['calibration']),'cm_per_relative_depth':slope,'visible_plate_quantile':REFERENCE_Q,'pixel_area_cm2':AREA_CM2,'area_reference_distance_cm':35.9,'independent_sensor_validation':{'n':len(x),'pool':len(split['depth_validation']),'mae_ml':float(np.abs(x-y).mean()),'median_abs_error_ml':float(np.median(np.abs(x-y))),'bias_ml':float((x-y).mean()),'pearson_r':float(np.corrcoef(x,y)[0,1]),'rows':valid}}
    (HERE/'calibration.json').write_text(json.dumps(summary,indent=2)+'\n');print('Calibration',slope,'validation',len(x),summary['independent_sensor_validation']['mae_ml'],flush=True)
    if a.calibration_only:return
    rows=[]
    for d in split['target']:
        v=geometry(d)
        if v:rows.append(dict(dish_id=d,volume_ml=volume(v.pop('delta_z')*slope),**v))
        else:rows.append(dict(dish_id=d,volume_ml=None))
    assert len(set(r['dish_id'] for r in rows))==len(rows)==649
    (HERE/'volumes.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));print('Valid volumes',sum(r['volume_ml'] is not None for r in rows),len(rows))

if __name__=='__main__':main()
