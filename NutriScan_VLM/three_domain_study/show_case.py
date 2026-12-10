"""Render one preselected DFood meal, its predicted instance mask and per-food amounts."""
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import openpyxl
from compare import HERE, VLM, OUTPUT

def main():
    def load_rows(path):
        with path.open() as f: return list(csv.DictReader(f))
    counts={r["dish_id"]:int(r["num_food_types"]) for r in load_rows(VLM/"chinese_external/food_counts.csv")}
    case=next(r for r in load_rows(HERE/"manifests/test_dfood_clean.csv") if counts[r["dish_id"]]>1)
    d=case["dish_id"]
    assert d=="dfood_002629"
    seg=HERE/"seg_weight"
    with (seg/"portions.jsonl").open() as f:rec=next(r for line in f if (r:=json.loads(line))["dish_id"]==d)
    with ZipFile(VLM/"chinese_external/source/DFoodTJ-F-Nutr.zip") as z:
        wb=openpyxl.load_workbook(io.BytesIO(z.read("DFoodTJ-F-Nutr/truth/truth_raw.xlsx")),data_only=True,read_only=True)
        it=iter(wb["Sheet1"].values);cols=next(it);items=[]
        for fields in it:
            r=dict(zip(cols,fields))
            if r["Image ID"] is not None:cur=int(r["Image ID"])
            if cur==2629:items.append(r)
        wb.close()
    def font(n):return ImageFont.truetype("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",n)
    src=ImageOps.pad(ImageOps.exif_transpose(Image.open(case["image_path"])).convert("RGB"),(340,340),method=Image.Resampling.BILINEAR)
    mask=np.array(Image.open(seg/rec["mask_path"]).resize(src.size,Image.Resampling.NEAREST))
    palette=[(240,150,58),(77,159,218),(86,182,96),(214,102,150),(153,121,212),(194,166,81),(98,192,180),(172,200,91),(220,118,84),(144,95,90),(162,130,161),(147,206,150)]
    raw=np.array(src);overlay=raw.copy()
    for i in np.unique(mask):
        if not i:continue
        select=mask==i; rgb=palette[(int(i)-1)%len(palette)]
        overlay[select]=np.rint(.59*raw[select]+.41*np.array(rgb)).astype('uint8')
        b=select.copy();b[1:-1,1:-1]=select[1:-1,1:-1]&(~(select[:-2,1:-1]&select[2:,1:-1]&select[1:-1,:-2]&select[1:-1,2:]))
        overlay[b]=rgb
    h=554+max(len(items),len(rec["items"]))*29
    out=Image.new("RGB",(780,h),"#fbfbf7");draw=ImageDraw.Draw(out)
    def drawtext(x,y,t,n=17,fill="#203c36"):draw.text((x,y),t,font=font(n),fill=fill)
    drawtext(28,18,"中餐估重实例   ·   "+d,24)
    drawtext(28,56,"原图",18);drawtext(411,56,"模型预测的食物区域",18)
    out.paste(src,(28,90));out.paste(Image.fromarray(overlay),(411,90))
    drawtext(28,447,"称重记录   "+f"{float(case['calories']):.1f} kcal",19)
    drawtext(411,447,"查表估计   "+f"{float(rec['totals']['calories']):.1f} kcal",19)
    names=json.loads((seg/"density.json").read_text())
    for j,r in enumerate(items):
        k=str(int(r["Food ID"]));drawtext(28,485+29*j,f"{names[k]['zh']}　{r['Weight (g)']:g} g")
    for j,r in enumerate(rec["items"]):
        y=485+29*j; draw.rounded_rectangle((411,y+5,426,y+20),3,fill=palette[(r['mask_id']-1)%len(palette)])
        drawtext(437,y,f"{r['zh']}　{r['grams']:.1f} g")
    drawtext(28,h-32,"样本取去重评估区中按图号排序的第一张多菜照片。右侧颜色表示不同预测区域。",15)
    OUTPUT.mkdir(exist_ok=True);out.save(OUTPUT/"dfood_002629.png")
if __name__=="__main__":main()
