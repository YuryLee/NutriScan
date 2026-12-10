"""Download the released LLaVA base listed in the high-level HF manifest and verify each payload."""
import concurrent.futures as futures
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import requests

HERE=Path(__file__).resolve().parent
OUT=Path(sys.argv[1])
OUT.mkdir(parents=True,exist_ok=True)
meta=json.loads((Path(sys.argv[2]) if len(sys.argv)>2 else HERE/"manifest.json").read_text())
repo=meta["id"]; rev=meta["sha"]
size_chunk=8<<20


def digest(f):
    h=hashlib.sha256()
    with f.open("rb") as s:
        for b in iter(lambda:s.read(8<<20),b""):
            h.update(b)
    return h.hexdigest()


def chunk(task):
    name,lo,hi,sz,fd,mark=task
    for attempt in range(7):
        url=(f"https://modelscope.cn/models/{repo}/resolve/master/{name}" if attempt % 3 != 2 else f"https://huggingface.co/{repo}/resolve/{rev}/{name}")+f"?part={lo}-{hi}"
        try:
            r=requests.get(url,headers={"Range":f"bytes={lo}-{hi}"},timeout=(12,80))
            r.raise_for_status()
            matching = r.headers.get("Content-Range")==f"bytes {lo}-{hi}/{sz}" or (r.status_code==200 and lo==0 and hi+1==sz)
            if not matching or len(r.content)!=hi-lo+1:
                raise ValueError("Unexpected range")
            if os.pwrite(fd,r.content,lo)!=len(r.content):raise ValueError("Short write")
            mark.touch()
            return
        except (requests.RequestException,ValueError):
            if attempt==6:raise
            time.sleep(1+attempt)

pending=[]; toverify=[]
for entry in meta["siblings"]:
    name=entry["rfilename"];sz=entry["size"]; dest=OUT/name
    if name.startswith(".") or name.endswith((".md", ".bin", ".h5", ".msgpack", ".onnx", ".png", ".jpg")):continue
    if 'marigold' in repo and name.endswith('.safetensors') and '.fp16.' not in name:continue
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not entry.get("lfs"):
        if dest.exists():continue
        for attempt in range(6):
            try:
                res=requests.get(f"https://huggingface.co/{repo}/resolve/{rev}/{name}",timeout=40);res.raise_for_status();break
            except requests.RequestException:
                if attempt==5:raise
                time.sleep(1+attempt)
        if hashlib.sha1(f"blob {len(res.content)}\x00".encode()+res.content).hexdigest()!=entry["blobId"]:raise ValueError(name)
        dest.write_bytes(res.content);continue
    h=entry["lfs"]["sha256"]
    if dest.exists() and digest(dest)==h:continue
    marks=OUT/(".progress-"+name.replace('/','_'));marks.mkdir(exist_ok=True)
    partial=dest.with_suffix(".partial");fd=os.open(partial,os.O_CREAT|os.O_RDWR,0o644);os.ftruncate(fd,sz)
    for lo in range(0,sz,size_chunk):
        mark=marks/str(lo)
        if not mark.exists():pending.append((name,lo,min(lo+size_chunk,sz)-1,sz,fd,mark))
    toverify.append((fd,partial,dest,h))
with futures.ThreadPoolExecutor(max_workers=18) as pool:
    jobs=[pool.submit(chunk,x) for x in pending]
    for i,j in enumerate(futures.as_completed(jobs),1):
        j.result()
        if i%40==0: print(f"downloaded {i}/{len(jobs)} ranges",flush=True)
for fd,partial,dest,h in toverify:
    os.close(fd)
    if digest(partial)!=h: raise ValueError(f"SHA-256 mismatch: {dest}")
    partial.replace(dest)
    print("Verified",dest.name,flush=True)
