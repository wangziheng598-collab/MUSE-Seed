"""Frozen v0.2 camera -> two object slots -> shared relation workspace."""
import sys, math, json, time, argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v0.2'))
from evaluate import models
from vision import D,rng,world,ROOT,MID,R,HI,LO,load
import torch
from torch import nn
from torch.nn import functional as F

def directory():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='release')
    folder=HERE/p.parse_args().out
    folder.mkdir(exist_ok=True,parents=True)
    return folder

def save_report(path,report):
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    print(report,flush=True)

def fit(model,objective,folder,name,steps,lr=.0025):
    path=folder/(name+'.pt')
    if path.exists(): raise FileExistsError('Use a new --out directory')
    opt=torch.optim.AdamW(model.parameters(),lr=lr,fused=D=='cuda')
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,lr,steps,pct_start=.08)
    start=time.perf_counter()
    for i in range(1,steps+1):
        opt.zero_grad(set_to_none=True)
        loss=objective(i)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        sched.step()
        if i%500==0 or i==steps or i==1:
            row=dict(stage=name,step=i,loss=loss.item(),seconds=round(time.perf_counter()-start,2))
            if not math.isfinite(row['loss']): raise ValueError(row)
            print(row,flush=True)
            with (folder/'train.jsonl').open('a') as f: print(json.dumps(row),file=f)
    torch.save(model.state_dict(),path)
    model.eval()

def gap(p):
    return (p[...,0,:]-p[...,1,:]).norm(dim=-1)

def labels(p,p4):
    diff=p[...,0,:]-p[...,1,:]
    return torch.stack([diff[...,0]<0,diff[...,1]<0,gap(p)<10,gap(p4)<gap(p),gap(p4)<5],-1).float()

@torch.no_grad()
def observe(eye,tracker,img):
    obs=eye.sense(img)
    b,t=img.shape[:2]
    p=obs[...,:2]
    c=obs[...,2:].expand_as(p)
    seq=torch.stack([p*c,c,c.square()],-1).permute(0,2,3,1,4).reshape(b*4,t,3)
    z=tracker.rnn(seq)[0]
    head=tracker.head(z).reshape(b,2,2,t,3).permute(0,3,1,2,4)
    xy=head[...,0]*R+MID
    h=z.reshape(b,2,2,t,96).permute(0,3,1,2,4).reshape(b,t,2,192)
    return torch.cat([xy,obs[...,2:],h],-1), (obs[...,2]>.72).int().cumsum(1)>=3

def truth(p):
    # When the previous step straddles a reflection, the next step gives the signed velocity.
    a=p[:,1:-1]-p[:,:-2]
    b=p[:,2:]-p[:,1:-1]
    return torch.where(b.abs()>a.abs()+.0001,b,a)

@torch.no_grad()
def data(n,seed,opts=None):
    eye,tracker=models(ROOT/'weights')
    g=rng(seed)
    batches=[]
    for i in range(n):
        img,p,_=world(96,30,g,**(opts or {}))
        x,ready=observe(eye,tracker,img[:,:22])
        sl=slice(6,22)
        batches.append((x[:,sl],ready[:,sl].all(-1),p[:,sl],truth(p)[:,5:21],p[:,10:26],p[:,14:30]))
    return tuple(torch.cat(col) for col in zip(*batches))

class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.decode=nn.Sequential(nn.Linear(97,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
        self.workspace=nn.Sequential(nn.Linear(14,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,24))
        self.readout=nn.Linear(24,5)
    def forward(self,x):
        p=(x[...,:2]-MID)/R
        h=x[...,3:].unflatten(-1,(2,96))
        vel=self.decode(torch.cat([p.unsqueeze(-1),h],-1)).squeeze(-1)
        slots=torch.cat([p,vel*.5,x[...,2:3]],-1)
        z=self.workspace(torch.cat([slots.flatten(-2),slots[...,0,:4]-slots[...,1,:4]],-1))
        return vel,z,self.readout(z)

def state(model,x):
    v,z,l=model(x)
    return torch.cat([x[...,:2],v],-1),z,l

def concepts(z):
    return F.normalize(z,dim=-1)

@torch.no_grad()
def graph(net,batch,path):
    x,r,*_=batch
    z=concepts(net(x)[1])
    bank=z[r][:60000]
    centers=bank[torch.linspace(0,len(bank)-1,48,device=D).long()]
    for _ in range(25):
        idx=(bank@centers.T).argmax(1)
        centers=concepts(F.one_hot(idx,48).float().T@bank)
    ids=(z@centers.T).argmax(-1)
    eligible=r[:,1:]&r[:,:-1]
    links=(ids[:,:-1]*48+ids[:,1:])[eligible]
    counts=torch.bincount(links,minlength=48**2).view(48,48)
    torch.save(dict(centers=centers,counts=counts),path)
    print('concepts, directed edges',len(centers),int((counts>0).sum()))

@torch.no_grad()
def score(net,batch):
    x,r,p,v,p4,_=batch
    y=labels(p,p4)
    def test(x,mask):
        pred,_,l=net(x)
        acc=((l>0)==y.bool()).float()[mask].mean(0)
        return dict(n=int(mask.sum()),acc=acc.tolist(),velocity_mae=float((pred-v).abs()[mask].mean()))
    mixed=x.clone()
    mixed[...,3:]=mixed[...,3:].roll(1,0)
    return dict(coverage=float(r.float().mean()),ready=test(x,r),all=test(x,torch.ones_like(r)),swapped_history=test(mixed,r),
        positive_fraction=y[r].mean(0).tolist())

def main():
    folder=directory()
    torch.manual_seed(105)
    g=rng(155)
    net=Core().to(D)
    batch=data(96,3021)
    x,r,p,v,p4,_=batch
    x,v,y=x[r],v[r],labels(p,p4)[r]
    print('training frames',len(x),flush=True)
    def loss(i):
        ii=torch.randint(len(x),(768,),device=D,generator=g)
        vel,z,logits=net(x[ii])
        return 2*F.smooth_l1_loss(vel,v[ii],beta=.07)+F.binary_cross_entropy_with_logits(logits,y[ii])
    fit(net,loss,folder,'v03',3500)
    graph(net,batch,folder/'graph.pt')
    save_report(folder/'v03.json',dict(standard=score(net,data(20,488)),fast=score(net,data(10,489,dict(speed=1.65)))))
if __name__=='__main__':main()

