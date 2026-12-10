"""Trainable region head on frozen pixel- and language-contextual Qwen3.5-9B tokens."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

QUERIES=12
HIDDEN=128

class RegionNutrition(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.local=nn.Sequential(nn.Conv2d(160,80,1),nn.GroupNorm(8,80),nn.GELU())
        self.context=nn.Sequential(nn.Conv2d(256,80,1),nn.GroupNorm(8,80),nn.GELU())
        self.pixel=nn.Sequential(nn.Conv2d(160,HIDDEN,3,padding=1),nn.GroupNorm(8,HIDDEN),nn.GELU(),
                                 nn.Conv2d(HIDDEN,HIDDEN,3,padding=1),nn.GroupNorm(8,HIDDEN),nn.GELU())
        self.coord=nn.Linear(2,HIDDEN)
        self.queries=nn.Parameter(torch.randn(QUERIES,HIDDEN)*0.10)
        self.decoder=nn.TransformerDecoder(nn.TransformerDecoderLayer(HIDDEN,4,256,0.08,batch_first=True,norm_first=True),2)
        self.mask_vec=nn.Sequential(nn.LayerNorm(HIDDEN),nn.Linear(HIDDEN,HIDDEN))
        self.mask_bias=nn.Linear(HIDDEN,1)
        self.obj=nn.Linear(HIDDEN,1)
        self.region=nn.Sequential(nn.Linear(HIDDEN*3+3,HIDDEN),nn.LayerNorm(HIDDEN),nn.GELU(),nn.Dropout(.12))
        self.cls=nn.Linear(HIDDEN,classes+1)
        self.loggrams=nn.Linear(HIDDEN,1)
        self.count=nn.Sequential(nn.Linear(HIDDEN,HIDDEN),nn.GELU(),nn.Dropout(.10),nn.Linear(HIDDEN,QUERIES))
        yy,xx=torch.meshgrid(torch.linspace(-1,1,28),torch.linspace(-1,1,28),indexing='ij')
        self.register_buffer('xy',torch.stack([xx,yy],-1),persistent=False)
    def forward(self,local,lm):
        loc=self.local(local); ctx=self.context(lm)
        pix=self.pixel(torch.cat([loc,F.interpolate(ctx,size=loc.shape[-2:],mode='bilinear',align_corners=False)],1))
        global_feat=pix.mean((-2,-1))
        mem=F.avg_pool2d(pix,2).flatten(2).transpose(1,2)
        pos=self.xy.view(14,2,14,2,2).mean((1,3)).reshape(196,2)
        mem=mem+self.coord(pos).unsqueeze(0)
        q=self.decoder(self.queries.unsqueeze(0).expand(len(lm),-1,-1)+global_feat[:,None],mem)
        logits=torch.einsum('bkc,bchw->bkhw',self.mask_vec(q),pix)/math.sqrt(HIDDEN)+self.mask_bias(q).unsqueeze(-1)
        soft=logits.sigmoid()
        # Weighted ROI pooling and predicted area are used for both class and grams.
        weights=soft/soft.sum((-2,-1),keepdim=True).clamp_min(1e-5)
        roi=torch.einsum('bkhw,bchw->bkc',weights,pix)
        center=torch.einsum('bkhw,hwd->bkd',weights,self.xy)
        geom=torch.cat((soft.mean((-2,-1),keepdim=False).unsqueeze(-1),center),-1)
        fused=self.region(torch.cat((q,roi,global_feat[:,None].expand_as(q),geom),-1))
        return {'mask':logits,'obj':self.obj(q).squeeze(-1),'class':self.cls(fused),
                'residual':self.loggrams(fused).squeeze(-1), 'count':self.count(global_feat)}

def match(cost):
    i,j=linear_sum_assignment(cost.detach().float().cpu().numpy())
    return torch.as_tensor(i,device=cost.device),torch.as_tensor(j,device=cost.device)

def food_loss(out, cats, grams, prior):
    bs,k,n=out['class'].shape
    pred=out['class'].log_softmax(-1)
    labels=torch.full((bs,k),n-1,dtype=torch.long,device=pred.device)
    all_res=[];all_true=[];masserr=[]
    for b,(food,wt) in enumerate(zip(cats,grams)):
        y=wt.log(); logmass=out['residual'][b,:,None]+prior[food][None,:]
        i,j=match(-pred[b,:,food]+.6*(logmass-y).abs())
        labels[b,i]=food[j]
        est=logmass[i,j];all_res.append(est);all_true.append(y[j])
        masserr.append((est.clamp(max=8.).exp().sum()-wt.sum()).abs()/(wt.sum()+35.))
    class_weights=torch.ones(n,device=pred.device);class_weights[-1]=.20
    cls=F.cross_entropy(out['class'].transpose(1,2),labels,weight=class_weights)
    mass=F.smooth_l1_loss(torch.cat(all_res),torch.cat(all_true),beta=.30)
    count=F.cross_entropy(out['count'],torch.tensor([len(v)-1 for v in cats],device=pred.device))
    return cls+1.25*mass+.30*torch.stack(masserr).mean()+.55*count

def spatial_loss(out, masks):
    z=out['mask'];bs,k,h,w=z.shape;label=torch.zeros((bs,k),device=z.device)
    maskloss=[];filled=[]
    for b,target in enumerate(masks):
        tgt=target.flatten(1)
        raw=z[b].flatten(1);p=raw.sigmoid()
        intersection=p@tgt.T
        dice=1-(2*intersection+1)/(p.sum(-1,keepdim=True)+tgt.sum(-1)[None,:]+1)
        bce=F.softplus(raw).mean(-1,keepdim=True)-(raw@tgt.T)/(h*w)
        i,j=match(2*dice+bce-.25*out['obj'][b].sigmoid()[:,None])
        label[b,i]=1
        maskloss.append((2*dice[i,j]+bce[i,j]).mean())
        prob=(p*out['obj'][b,:,None].sigmoid()).amax(0)
        fg=tgt.amax(0)
        filled.append(1-(2*(prob*fg).sum()+1)/(prob.sum()+fg.sum()+1))
    return (torch.stack(maskloss).mean()+.50*F.binary_cross_entropy_with_logits(out['obj'],label)+.50*torch.stack(filled).mean())
