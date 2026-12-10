"""Use the paper's Nomic CLS cosine retrieval, k=5 and threshold 0.75."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from inputs import BASE, IMAGES, RESULTS, manifest, query_ids

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--official-only", action="store_true", help="Limit both sides to their official depth split")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    ref = [r["dish_id"] for r in manifest("train")]
    query = query_ids()
    assert len(ref)==len(set(ref))==2595 and len(query)==len(set(query))==649 and set(ref).isdisjoint(query)
    if args.official_only:
        splits = BASE/"data/nutrition5k_dataset/dish_ids/splits"
        eligible = set((splits/"depth_train_ids.txt").read_text().split())
        held_out = set((splits/"depth_test_ids.txt").read_text().split())
        ref = [x for x in ref if x in eligible]
        query = [x for x in query if x in held_out]
        assert (len(ref),len(query)) == (2182,90)
    cfg = json.loads((args.encoder / "preprocessor_config.json").read_text())
    size = cfg["size"]
    mean, std = (np.array(cfg[k], dtype=np.float32) for k in ("image_mean","image_std"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 12
    opts.inter_op_num_threads = 1
    s = ort.InferenceSession(str(args.encoder/"onnx/model.onnx"),sess_options=opts,providers=["CPUExecutionProvider"])
    print("Encoder IO",[(io.name,io.shape) for io in s.get_inputs()+s.get_outputs()],flush=True)
    def read(dish):
        with Image.open(IMAGES/dish/"rgb.png") as im:
            img=im.convert("RGB").resize((size["width"],size["height"]),Image.Resampling.BICUBIC)
            pixels=np.asarray(img,dtype=np.float32)*np.float32(cfg["rescale_factor"])
            return ((pixels-mean)/std).transpose(2,0,1)
    ids=ref+query
    out=[]
    with ThreadPoolExecutor(6) as pool:
        for n in range(0,len(ids),12):
            batch=np.stack(list(pool.map(read,ids[n:n+12])))
            states=s.run(None,{s.get_inputs()[0].name:batch})[0]
            vec=states[:,0,:] if states.ndim==3 else states
            assert vec.shape==(len(batch),768) and np.isfinite(vec).all()
            out.append(vec/np.linalg.norm(vec,axis=1,keepdims=True))
            if n%240==0: print(n,len(ids),flush=True)
    vectors=np.concatenate(out)
    sim=vectors[len(ref):]@vectors[:len(ref)].T
    indices=np.argsort(-sim,axis=1,kind="stable")[:,:5]
    neighbors={}
    for i,dish in enumerate(query):
        ranked=[{"dish_id":ref[j],"cosine":float(sim[i,j])} for j in indices[i]]
        neighbors[dish]=[r for r in ranked if r["cosine"]>=.75] or ranked[:1]
    dest=RESULTS/("neighbors_official90.json" if args.official_only else "neighbors.json")
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(neighbors,indent=2)+"\n")
    tmp.replace(dest)
    print("Top-1 similarity quantiles",np.quantile(sim.max(1),[0,.25,.5,.75,1]),flush=True)
if __name__=="__main__":
    main()
