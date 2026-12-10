"""Fetch official AWQ files, verifying every file against the pinned HF revision."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import requests

MODEL = 'Qwen/Qwen2.5-VL-72B-Instruct-AWQ'
REVISION = 'c8b87d4b81f34b6a147577a310d7e75f0698f6c2'
DEST = Path('/tmp/NutriScan_Qwen2.5-VL-72B-Instruct-AWQ')
CHUNK = 32 * 1024**2
local = threading.local()


def session():
    if not hasattr(local, 'http'):
        local.http = requests.Session()
    return local.http


def get_part(data):
    name, size, offset, tmp, stamps = data
    end = min(size, offset + CHUNK) - 1
    stamp = stamps / str(offset)
    if stamp.is_file():
        return
    source = f'https://modelscope.cn/models/{MODEL}/resolve/master/{name}'
    for attempt in range(6):
        try:
            with session().get(source, params={'part': offset}, headers={'Range':f'bytes={offset}-{end}','Accept-Encoding':'identity'}, stream=True, timeout=(12,85)) as response:
                response.raise_for_status()
                if response.headers.get('Content-Range') != f'bytes {offset}-{end}/{size}':
                    raise RuntimeError(f'Invalid range for {name} {offset}: {response.headers.get("Content-Range")}')
                with tmp.open('r+b',buffering=0) as handle:
                    handle.seek(offset)
                    for part in response.iter_content(1024**2):
                        handle.write(part)
                    if handle.tell() != end+1:
                        raise RuntimeError('Truncated range')
            stamp.touch()
            return
        except (requests.RequestException, OSError, RuntimeError) as exc:
            if attempt == 5:
                raise
            time.sleep(attempt+1)


def main():
    DEST.mkdir(exist_ok=True)
    manifest = session().get(f'https://huggingface.co/api/models/{MODEL}/revision/{REVISION}',params={'blobs':'true'},timeout=30)
    manifest.raise_for_status()
    doc = manifest.json()
    if doc['sha'] != REVISION:
        raise RuntimeError('Revision differs')
    (DEST/'source_manifest.json').write_text(json.dumps(doc,indent=2)+'\n')
    parts = []
    sharded = []
    for f in doc['siblings']:
        name, size = f['rfilename'],f['size']
        final = DEST/name
        if final.exists():
            continue
        if not name.endswith('.safetensors'):
            source=f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}'
            response=session().get(source,timeout=60)
            response.raise_for_status()
            content=response.content
            if len(content)!=size:
                raise RuntimeError(f'Size mismatch {name}')
            if 'lfs' in f:
                digest=hashlib.sha256(content).hexdigest()
                expected=f['lfs']['sha256']
            else:
                digest=hashlib.sha1(f'blob {size}\0'.encode()+content).hexdigest()
                expected=f['blobId']
            if digest!=expected:
                raise RuntimeError(f'Digest mismatch for {name}')
            final.write_bytes(content)
            continue
        tmp = final.with_suffix('.partial')
        if not tmp.exists():
            with tmp.open('wb') as handle:
                handle.truncate(size)
        stamps=DEST/('.ranges-'+name)
        stamps.mkdir(exist_ok=True)
        for offset in range(0,size,CHUNK):
            parts.append((name,size,offset,tmp,stamps))
        sharded.append((tmp,final,f['lfs']['sha256']))
    with ThreadPoolExecutor(max_workers=14) as pool:
        for i,_ in enumerate(pool.map(get_part,parts)):
            if i%60==0:
                print('Verified ranges',i,'/',len(parts),flush=True)
    for tmp,final,want in sharded:
        with tmp.open('rb') as handle:
            h=hashlib.file_digest(handle,'sha256').hexdigest()
        if h!=want:
            raise RuntimeError(f'Digest mismatch for {final.name}')
        tmp.replace(final)
        print('Verified',final.name,flush=True)


if __name__=='__main__':
    main()
