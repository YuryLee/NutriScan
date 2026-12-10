"""Local Grounding DINO + SAM reconstruction of the plate and food masks."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes
import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SamProcessor, SamModel

HERE=Path(__file__).resolve().parent
IMAGES=HERE.parents[3]/'NutriScan_baseline/data/nutrition5k_dataset/imagery/realsense_overhead'
MODELS=HERE.parents[2] / "models"
PLATE='plate. bowl. food container.'
FOOD='food. vegetables. meat. fruit. bread. pasta. rice. cheese. fish. eggs.'


def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0])); h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    aa=(a[2]-a[0])*(a[3]-a[1]);ab=(b[2]-b[0])*(b[3]-b[1]);return w*h/max(1,aa+ab-w*h)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int);p.add_argument('--start',type=int,default=0);args=p.parse_args()
    split=json.loads((HERE/'split.json').read_text()); ids=split['calibration']+split['depth_validation']+split['target']
    maskdir=HERE/'masks_final';maskdir.mkdir(exist_ok=True)
    device='cuda';torch.set_num_threads(3);torch.cuda.set_per_process_memory_fraction((9*1024**3)/torch.cuda.get_device_properties(0).total_memory)
    di=AutoProcessor.from_pretrained(MODELS/'grounding-dino-tiny',local_files_only=True)
    dm=AutoModelForZeroShotObjectDetection.from_pretrained(MODELS/'grounding-dino-tiny',local_files_only=True).to(device).eval()
    sp=SamProcessor.from_pretrained(MODELS/'sam-vit-base',local_files_only=True)
    sm=SamModel.from_pretrained(MODELS/'sam-vit-base',local_files_only=True,dtype=torch.float16).to(device).eval()

    def detect(img,query):
        batch=di(images=img,text=query,return_tensors='pt').to(device)
        pred=dm(**batch)
        res=di.post_process_grounded_object_detection(pred,batch.input_ids,threshold=.16,text_threshold=.20,target_sizes=[img.size[::-1]])[0]
        output=[]
        for j in torch.argsort(res['scores'],descending=True).tolist():
            box=res['boxes'][j].cpu().numpy();box[[0,2]]=np.clip(box[[0,2]],0,img.width);box[[1,3]]=np.clip(box[[1,3]],0,img.height)
            if box[2]-box[0]<4 or box[3]-box[1]<4:continue
            if any(iou(box,it['box'])>.80 for it in output):continue
            output.append(dict(box=box.tolist(),score=float(res['scores'][j]),label=res['text_labels'][j]))
            if len(output)==8:break
        return output

    for k,d in enumerate(ids[args.start:][:args.limit],args.start):
        dest=maskdir/(d+'.json')
        if dest.exists():continue
        img=Image.open(IMAGES/d/'rgb.png').convert('RGB');h,w=img.height,img.width
        dishes=detect(img,PLATE)
        dishes=[b for b in dishes if (b['box'][2]-b['box'][0])*(b['box'][3]-b['box'][1])>0.18*w*h and .25*w<(b['box'][2]+b['box'][0])/2<.9*w]
        dishes.sort(key=lambda b:b['score']*(((b['box'][2]-b['box'][0])*(b['box'][3]-b['box'][1]))/(w*h))**.5,reverse=True)
        foods=[];plate=np.zeros((h,w),bool);food=plate.copy();box=None
        if dishes:
            box=dishes[0]['box']; crop=(int(np.floor(box[0])),int(np.floor(box[1])),int(np.ceil(box[2])),int(np.ceil(box[3])))
            foods=detect(img.crop(crop),FOOD)
            for det in foods:
                det['box']=[x+crop[i%2] for i,x in enumerate(det['box'])]
            foods=[det for det in foods if det['label'] and iou(det['box'],box)<.87]
            allboxes=[box]+[b['box'] for b in foods]
            batch=sp(images=img,input_boxes=[allboxes],return_tensors='pt')
            output=sm(**batch.to(device=device,dtype=torch.float16),multimask_output=True)
            masks=sp.post_process_masks(output.pred_masks.float().cpu(),batch['original_sizes'].cpu(),batch['reshaped_input_sizes'].cpu())[0]
            scores=output.iou_scores[0].float().cpu().numpy(); masks=masks.numpy()
            plate_options=[binary_fill_holes(m) for m in masks[0]]
            allowed=scores[0]>=scores[0].max()-.16
            plate=plate_options[max((j for j in range(len(allowed)) if allowed[j]),key=lambda j:plate_options[j].sum())]
            for j,det in enumerate(foods,1):
                x0,y0,x1,y1=det['box']; ys=slice(max(0,int(y0)-2),min(h,int(np.ceil(y1))+2));xs=slice(max(0,int(x0)-2),min(w,int(np.ceil(x1))+2))
                for alt in np.argsort(-scores[j]):
                    proposal=masks[j,alt,ys,xs] & plate[ys,xs]
                    if 0<proposal.sum()<.85*plate.sum():
                        food[ys,xs]|=proposal
                        break
        rgb=np.zeros((h,w),dtype=np.uint8);rgb[plate]=1;rgb[food]=2
        Image.fromarray(rgb).save(maskdir/(d+'.png'),compress_level=2)
        meta={'dish_id':d,'plate_box':box,'dish_candidates':dishes,'food_candidates':foods,'plate_px':int(plate.sum()),'food_px':int(food.sum())}
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(meta));tmp.replace(dest)
        if (k+1)%20==0 or k<3:print(k+1,d,meta['plate_px'],meta['food_px'],'peak GB',round(torch.cuda.max_memory_reserved()/1024**3,2),flush=True)

if __name__=='__main__':main()
