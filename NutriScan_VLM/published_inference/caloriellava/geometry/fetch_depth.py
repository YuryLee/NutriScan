"""Get public metric depth for an age-separated, deterministic calibration/validation set."""
import concurrent.futures
import csv
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT/'NutriScan_baseline/scripts'))
from download_data import fetch_object, list_objects


def ids(split):
    with (ROOT/'NutriScan_baseline/manifests'/f'author_{split}_candidate.csv').open() as handle:
        return [r['dish_id'] for r in csv.DictReader(handle)]

if __name__=='__main__':
    test=ids('test')
    times=[int(d[5:]) for d in test]
    train=[d for d in ids('train') if min(abs(int(d[5:])-t) for t in times)>3600]
    train=sorted(train,key=lambda s:hashlib.sha256(('calorievol-2026-'+s).encode()).hexdigest())
    assert len(train)>=88
    calibration, validation=train[:64],train[64:88]
    registry={'calibration':calibration,'depth_validation':validation,'target':test,'excluded_near_test_seconds':3600}
    (HERE/'split.json').write_text(json.dumps(registry,indent=2)+'\n')
    wanted=set(train[:88])
    objects=[x for x in list_objects('imagery/realsense_overhead/','*/depth_raw.png') if x['name'].split('/')[-2] in wanted]
    assert len(objects)==len(wanted),(len(objects),len(wanted))
    (HERE/'depth_checksums.json').write_text(json.dumps(objects,indent=2)+'\n')
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda x:fetch_object(HERE/'depth_cache',x),objects))
    print('Verified downloaded calibration/validation depths:',len(objects),flush=True)
