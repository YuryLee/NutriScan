"""Run Marigold v1.0 on plate crops; persist relative (scale-and-shift ambiguous) depth."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from diffusers import MarigoldDepthPipeline

HERE=Path(__file__).resolve().parent
IMAGES=HERE.parents[3]/'NutriScan_baseline/data/nutrition5k_dataset/imagery/realsense_overhead'
WEIGHTS=HERE.parents[2] / "models" / "marigold-depth-v1-0"
SIZE=448


def square_crop(image,box):
    x0,y0,x1,y1=int(np.floor(box[0])),int(np.floor(box[1])),int(np.ceil(box[2])),int(np.ceil(box[3]))
    crop=image.crop((x0,y0,x1,y1)); ratio=SIZE/max(crop.size);w,h=max(1,round(crop.width*ratio)),max(1,round(crop.height*ratio))
    im=np.asarray(crop.resize((w,h),Image.Resampling.BILINEAR));dx=(SIZE-w)//2;dy=(SIZE-h)//2
    im=np.pad(im,((dy,SIZE-h-dy),(dx,SIZE-w-dx),(0,0)),mode='edge')
    return Image.fromarray(im),(x0,y0,x1,y1,dx,dy,w,h)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--batch-size',type=int,default=3);p.add_argument('--limit',type=int);args=p.parse_args()
    out=HERE/'relative_depth';out.mkdir(exist_ok=True); src=HERE/'masks_final';split=json.loads((HERE/'split.json').read_text());ids=(split['calibration']+split['depth_validation']+split['target'])[:args.limit]
    torch.set_num_threads(3);torch.cuda.set_per_process_memory_fraction((6*1024**3)/torch.cuda.get_device_properties(0).total_memory)
    model=MarigoldDepthPipeline.from_pretrained(WEIGHTS,local_files_only=True,torch_dtype=torch.float16,variant='fp16').to('cuda');model.set_progress_bar_config(disable=True)
    for off in range(0,len(ids),args.batch_size):
        entries=[];images=[];generators=[]
        for d in ids[off:off+args.batch_size]:
            if (out/(d+'.json')).exists():continue
            maskfile=src/(d+'.json');timer=time.monotonic()
            while not maskfile.exists():
                if time.monotonic()-timer>900:raise RuntimeError(f'Timed out waiting for {maskfile}')
                time.sleep(1)
            box=json.loads(maskfile.read_text())['plate_box']
            if box is None:
                (out/(d+'.json')).write_text(json.dumps({'dish_id':d,'box':None}));continue
            photo=Image.open(IMAGES/d/'rgb.png').convert('RGB');im,transform=square_crop(photo,box)
            images.append(im);entries.append((d,transform));seed=int.from_bytes(hashlib.sha256(d.encode()).digest()[:4],'big');generators.append(torch.Generator('cuda').manual_seed(seed))
        if entries:
            pred=model(images,num_inference_steps=10,ensemble_size=1,processing_resolution=SIZE,match_input_resolution=True,batch_size=len(entries),generator=generators,output_type='np').prediction
            for (d,tr),result in zip(entries,pred):
                x0,y0,x1,y1,dx,dy,w,h=tr;z=np.asarray(result).squeeze()[dy:dy+h,dx:dx+w]
                z=np.asarray(Image.fromarray(z.astype(np.float32)).resize((x1-x0,y1-y0),Image.Resampling.BILINEAR));pixels=np.rint(np.clip(z,0,1)*65535).astype(np.uint16)
                Image.fromarray(pixels).save(out/(d+'.png'),compress_level=1);tmp=out/(d+'.tmp');tmp.write_text(json.dumps({'dish_id':d,'box':[x0,y0,x1,y1]}));tmp.replace(out/(d+'.json'))
        if (off//args.batch_size)%8==0:print(f'{off+len(ids[off:off+args.batch_size])}/{len(ids)} depth maps, peak {torch.cuda.max_memory_reserved()/1024**3:.2f} GB',flush=True)

if __name__=='__main__':main()
