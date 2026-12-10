"""Render two pre-specified held-out segmentation examples with training-side held-out subjects."""
from pathlib import Path
import csv,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
HERE=Path(__file__).resolve().parent
fontfile='/usr/share/fonts/truetype/arphic-gbsn00lp/gbsn00lp.ttf'
font=lambda size:ImageFont.truetype(fontfile,size)
colors=[(220,71,49),(45,117,207),(32,157,100),(195,131,39),(134,76,208),(43,161,170),(183,77,146),(125,135,52)]
def overlay(photo,mask):
    base=np.asarray(photo).astype(float)
    m=np.array(Image.fromarray(mask).resize(photo.size,Image.Resampling.NEAREST))
    for v in np.unique(m):
        if v==0:continue
        sel=(m==v);c=np.array(colors[(v-1)%len(colors)])
        base[sel]=.55*base[sel]+.45*c
        edge=sel&~(np.roll(sel,1,axis=0)&np.roll(sel,-1,axis=0)&np.roll(sel,1,axis=1)&np.roll(sel,-1,axis=1))
        base[edge]=c
    return Image.fromarray(base.round().astype('uint8'))
def main():
    paths={r['dish_id']:r['image_path'] for r in csv.DictReader((HERE.parent/'manifests/train_dfood.csv').open())}
    metrics=sorted(csv.DictReader((HERE/'segmentation_per_image.csv').open()),key=lambda r:(float(r['fg_iou']),r['dish_id']))
    pred={r['dish_id']:r for r in map(json.loads,(HERE/'portions.jsonl').open())}
    targets=json.loads((HERE/'train_items.json').read_text());den=json.loads((HERE/'density.json').read_text())
    canvas=Image.new('RGB',(975,867),'#ffffff');draw=ImageDraw.Draw(canvas)
    draw.text((22,10),'真实掩膜与模型分割',fill='#17463c',font=font(31))
    draw.text((22,53),'患者级留出的分割标注图，按前景 IoU 的第 25 与 50 百分位选例。',fill='#374f4b',font=font(18))
    for j,label in enumerate(['餐图','作者实例掩膜','Qwen 模型预测掩膜']):
        draw.text((22+318*j,97),label,fill='#23433b',font=font(22))
    for row,quant in enumerate([.25,.5]):
        r=metrics[round((len(metrics)-1)*quant)];d=r['dish_id'];yy=133+row*356
        im=Image.open(paths[d]);im=ImageOps.pad(ImageOps.exif_transpose(im).convert('RGB'),(275,275),method=Image.Resampling.BILINEAR)
        with np.load(HERE/'aligned_masks'/(d+'.npz')) as f:ref=f['mask']
        m=np.array(Image.open(HERE/'predicted_masks'/(d+'.png')))
        for j,im2 in enumerate([im,overlay(im,ref),overlay(im,m)]):canvas.paste(im2,(22+318*j,yy))
        t='、'.join(den[k]['zh']+f' {g:g} g' for k,g in targets[d].items())
        s='、'.join(v['zh']+f' {v["grams"]:.0f} g' for v in pred[d]['items'])
        draw.text((22,yy+283),d+'    前景 IoU '+f'{float(r["fg_iou"]):.3f}',font=font(17),fill='#255143')
        draw.text((22,yy+307),'真值　'+t,font=font(16),fill='#43524a')
        draw.text((22,yy+329),'预测　'+s,font=font(16),fill='#43524a')
    draw.text((22,843),'颜色在每个面板内区分实例，原始掩膜的编号不对应菜品类别。',font=font(15),fill='#596760')
    canvas.save(HERE/'segmentation_examples.jpg',quality=90)
if __name__=='__main__':main()
