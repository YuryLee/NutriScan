"""Prepare lossless, deduplicated tokenizer outputs for the two Mistral BF16 item conditions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import inspect
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from inputs import annotations, query_ids, read_neighbors


def digest_array(x):
    return hashlib.sha256(x.tobytes(order='C')).hexdigest()


def dump_json(f, val):
    tmp=f.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(val,separators=(',',':')));tmp.replace(f)


def signature(tokenizer_path, ids, refs, training):
    import infer
    from mistral_hf import tokenize_example
    h=hashlib.sha256()
    for value in (tokenizer_path.read_bytes(),inspect.getsource(tokenize_example).encode(),inspect.getsource(infer.messages).encode(),inspect.getsource(infer.photo).encode(),str((infer.FIELDS,infer.ITEM_INSTRUCTION)).encode(),json.dumps(ids).encode(),json.dumps(refs,sort_keys=True).encode(),json.dumps(training,sort_keys=True).encode()):h.update(value)
    return h.hexdigest()


@lru_cache(maxsize=32)
def read_picture(directory,d):
    with np.load(directory/'images'/f'{d}.npz',allow_pickle=False) as archive:
        return archive['pixels']


def read_example(directory,mode,d):
    entry=json.loads((directory/mode/f'{d}.json').read_text())
    return SimpleNamespace(tokens=entry['tokens'],images=[read_picture(directory,s) for s in entry['pictures']])


def main():
    from mistral_hf import tokenize_example
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    ids=query_ids();refs=read_neighbors();training=annotations();modes=('rag_item','vanilla_item');a.cache.mkdir(exist_ok=True,parents=True)
    for n in ('images',*modes):(a.cache/n).mkdir(exist_ok=True)
    stamp=signature(a.model/'tekken.json',ids,refs,training);stamp_file=a.cache/'source_signature';
    if stamp_file.exists() and stamp_file.read_text()!=stamp:raise ValueError('Use a new cache directory for the changed prompt, source labels or tokenizer')
    stamp_file.write_text(stamp)
    tls=threading.local();locks={};guard=threading.Lock();hashes={}
    def job(task):
        mode,d=task
        if not hasattr(tls,'tokenizer'):tls.tokenizer=MistralTokenizer.from_file(str(a.model/'tekken.json'))
        datum=tokenize_example(d,mode,refs,training,tls.tokenizer)
        labels=([r['dish_id'] for r in refs[d]] if mode=='rag_item' else [])+[d]
        assert len(labels)==len(datum.images)
        for name,im in zip(labels,datum.images):
            digest=digest_array(im)
            with guard:lock=locks.setdefault(name,threading.Lock())
            with lock:
                f=a.cache/'images'/f'{name}.npz'
                if name in hashes:assert hashes[name]==digest
                else:
                    if not f.exists():
                        tmp=f.with_suffix(f'.{os.getpid()}.tmp')
                        with tmp.open('wb') as h:np.savez_compressed(h,pixels=im)
                        tmp.replace(f)
                    with np.load(f,allow_pickle=False) as pack:
                        stored=pack['pixels'];assert stored.shape==im.shape and stored.dtype==im.dtype and digest_array(stored)==digest
                    hashes[name]=digest
        path=a.cache/mode/f'{d}.json';record={'tokens':list(datum.tokens),'pictures':labels}
        if path.exists():assert record==json.loads(path.read_text())
        else:dump_json(path,record)
        return mode,len(datum.tokens)
    lengths={m:[] for m in modes}; todo=[(mode,d) for d in ids for mode in modes]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for k,(mode,length) in enumerate(pool.map(job,todo),1):
            lengths[mode].append(length)
            if k%100==0:print(k,'/',len(todo),'encodings,',len(hashes),'verified independent image arrays',flush=True)
    # Independently run the tokenizer again on a deterministic subset and compare the
    # complete arrays, including dtype, not just the inferred food-row order or shape.
    tok=MistralTokenizer.from_file(str(a.model/'tekken.json'));audited=0
    for d in ids[::29]:
        for mode in modes:
            direct=tokenize_example(d,mode,refs,training,tok);saved=read_example(a.cache,mode,d)
            assert direct.tokens==saved.tokens and len(direct.images)==len(saved.images)
            for x,y in zip(direct.images,saved.images):
                assert x.dtype==y.dtype and np.array_equal(x,y)
            audited+=1
    info={'source_signature':stamp,'models':'Mistral Small 3.2-24B-Instruct-2506, official tekken.json','modes':{m:{'n':len(v),'min_tokens':min(v),'max_tokens':max(v)} for m,v in lengths.items()},'unique_images':len(hashes),'image_instances_compared':len(ids)*7,'lossless_storage':'native float64 arrays via NumPy NPZ deflate','independent_complete_input_comparisons':audited}
    dump_json(a.cache/'image_sha256.json',hashes);dump_json(a.cache/'verified.json',info);print(info,flush=True)

if __name__=='__main__':main()
