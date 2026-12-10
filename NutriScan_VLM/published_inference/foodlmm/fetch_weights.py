"""Download the two official checkpoints at the revisions specified by HF metadata."""
import concurrent.futures
import argparse
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import requests


ROOT = Path(__file__).resolve().parent
CHUNK = 4 * 1024 * 1024
client = threading.local()


def session():
    if not hasattr(client, 'value'):
        client.value = requests.Session()
    return client.value


def hash_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def get_chunk(task):
    urlpath, fd, start, stop, filesize, mark = task
    if mark.exists():
        return 0
    for attempt in range(12):
        domain = ('huggingface.co', 'hf-mirror.com')[(start // CHUNK + attempt) % 2]
        direct = urlpath.startswith('https://')
        url = urlpath if direct else f'https://{domain}/{urlpath}?foodrange={start}-{stop}'
        try:
            http = session()
            http.trust_env = not direct
            with http.get(url, headers={'Range': f'bytes={start}-{stop}'}, timeout=(18, 110)) as r:
                r.raise_for_status()
                if filesize > CHUNK and r.headers.get('Content-Range') != f'bytes {start}-{stop}/{filesize}':
                    raise ValueError(f'Unexpected range {r.headers.get("Content-Range")}')
                data = r.content
            if len(data) != stop - start + 1:
                raise ValueError(f'Unexpected chunk size {len(data)}')
            assert os.pwrite(fd, data, start) == len(data)
            mark.touch()
            return len(data)
        except (requests.RequestException, ValueError) as e:
            if attempt == 11:
                raise
            if attempt in (3,7):
                print('retry', start, domain, type(e).__name__, flush=True)
            time.sleep(min(attempt + 1, 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--direct-shard1',action='store_true',help='Fetch shard one from the official signed CDN URL, starting at the end.')
    args = parser.parse_args()
    files = []
    for manifest, dest in [('model_manifest.json','checkpoint'),('clip_manifest.json','clip')]:
        meta = json.loads((ROOT / manifest).read_text())
        folder = ROOT / dest
        folder.mkdir(exist_ok=True)
        for row in meta['siblings']:
            name = row['rfilename']
            if name.startswith('.') or name.endswith('.md'):
                continue
            if dest == 'clip' and name not in ('config.json','preprocessor_config.json','model.safetensors'):
                continue
            final = folder / name
            if args.direct_shard1 and name!='pytorch_model-00001-of-00002.bin':
                continue
            path = f"{meta['id']}/resolve/{meta['sha']}/{name}"
            if args.direct_shard1:
                with requests.get('https://huggingface.co/'+path,params={'foodscan':int(time.time())},
                                  allow_redirects=False,timeout=30) as r:
                    r.raise_for_status()
                    path = r.headers['Location']
            files.append((row['size'], path, final, row.get('lfs',{}).get('sha256')))
    tasks, pending, opened = [], [], []
    for size, url, final, sha in sorted(files):
        if final.exists() and final.stat().st_size==size:
            continue
        partial = final.with_suffix(final.suffix+'.partial')
        marks = final.parent / ('.parts-'+final.name)
        marks.mkdir(exist_ok=True)
        fd = os.open(partial, os.O_RDWR | os.O_CREAT, 0o644)
        os.ftruncate(fd, size)
        opened.append(fd)
        for start in range(0, size, CHUNK):
            mark = marks / str(start)
            if not mark.exists():
                tasks.append((url,fd,start,min(start+CHUNK,size)-1,size,mark))
        pending.append((partial,final,sha))
    with concurrent.futures.ThreadPoolExecutor(max_workers=40) as pool:
        total = 0
        clock = time.monotonic()
        todo = {pool.submit(get_chunk,t):t for t in (reversed(tasks) if args.direct_shard1 else tasks)}
        for n, future in enumerate(concurrent.futures.as_completed(todo), 1):
            total += future.result()
            if n % 50 == 0 or n==len(todo):
                print(f'{n}/{len(todo)} chunks, {total/2**30:.2f} GiB, {total/2**20/(time.monotonic()-clock):.1f} MiB/s',flush=True)
    for fd in opened:
        os.close(fd)
    for partial,final,sha in pending:
        if final.exists():
            continue
        if sha and hash_file(partial)!=sha:
            raise ValueError(f'Bad hash {final.name}')
        partial.replace(final)
        print('verified',final.name,flush=True)


if __name__=='__main__':
    main()
