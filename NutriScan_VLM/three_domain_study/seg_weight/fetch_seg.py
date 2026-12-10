"""Retrieve the public DFoodTJ-Seg v3 release in verified HTTP ranges."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, os, time
import requests

root=Path('/tmp/nutri_seg_v3')
root.mkdir(exist_ok=True)
dst=root/'DFoodTJ-Seg.zip'
url='https://download.scidb.cn/download?fileId=dbb36b5994108ea22ba3be3050463c96&path=/V3/DFoodTJ-Seg.zip&fileName=DFoodTJ-Seg.zip'
total=2712730800; block=16<<20
fd=os.open(dst,os.O_CREAT|os.O_RDWR,0o644)
os.ftruncate(fd,total)
def get(i):
    done=root/('done_'+str(i))
    if done.exists():return
    lo=i*block;hi=min(total,lo+block)-1
    for attempt in range(30):
        try:
            r=requests.get(url,headers={'Range':f'bytes={lo}-{hi}','Accept-Encoding':'identity'},timeout=(12,70))
            if r.status_code==429:
                time.sleep(max(int(r.headers.get('Retry-After','15')),15));continue
            assert r.status_code==206 and r.headers.get('Content-Range')==f'bytes {lo}-{hi}/{total}' and len(r.content)==hi-lo+1,(r.status_code,r.headers.get('Content-Range'),len(r.content))
            assert os.pwrite(fd,r.content,lo)==len(r.content)
            done.touch();print('range',i,flush=True);return
        except Exception as exc:
            print('retry',i,str(exc)[:150],flush=True);time.sleep(min(20,attempt*2+1))
    raise RuntimeError(i)
n=(total+block-1)//block
with ThreadPoolExecutor(6) as pool:list(pool.map(get,[n-1,0]+list(range(n-2,0,-1))))
os.close(fd)
with dst.open('rb') as f: actual=hashlib.file_digest(f,'md5').hexdigest()
assert actual=='9be5ff1324e0e1db6d320a22cd75e469',actual
(root/'verified').write_text(actual+'\n')
