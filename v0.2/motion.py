"""Causal recurrent state per axis and shape. Shared weights, separate memories."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from vision import D, ROOT, Eye, MID, R, load, train, rng, world
import argparse, torch, time
from torch import nn
from torch.nn import functional as F

class Tracker(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn=nn.GRU(3,96,batch_first=True)
        self.head=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Linear(96,3))
    def forward(self,obs,h=None):
        b,t,k,_=obs.shape
        p=obs[...,:2]
        c=obs[...,2:].expand_as(p)
        features=torch.stack([p*c,c,c.square()],-1)
        sequence=features.permute(0,2,3,1,4).reshape(b*k*2,t,3)
        x,h=self.rnn(sequence,h)
        y=self.head(x).reshape(b,k,2,t,3).permute(0,3,1,4,2)
        # Current position, one-step and four-step forecasts. No wall law supplied.
        y=torch.cat([y[...,:1,:],y[...,:1,:]+y[...,1:,:]],-2)
        return y*R+MID,h

@torch.no_grad()
def make_data(folder):
    g=rng(8712)
    eye=load(Eye().to(D,memory_format=torch.channels_last),folder/'eye.pt')
    obs,truth=[],[]
    start=time.perf_counter()
    for i in range(256):
        img,p,_=world(96,28,g,width=0 if i%4==0 else None)
        obs.append(eye.sense(img[:,:24]))
        truth.append(torch.stack([p[:,:24],p[:,1:25],p[:,4:]],3))
    print('Encoded scenes:',len(obs)*96, 'seconds',time.perf_counter()-start,flush=True)
    return torch.cat(obs),torch.cat(truth)

def train_motion(folder,steps=4600):
    torch.manual_seed(8369)
    g=rng(917)
    tracker=Tracker().to(D)
    obs,truth=make_data(folder)
    clock=torch.arange(24,device=D).view(1,24,1,1)
    def loss(i):
        b=160
        index=torch.randint(len(obs),(b,),generator=g,device=D)
        x,y=obs[index],truth[index]
        # Random sensor interruption in addition to physical occlusion.
        onset=torch.randint(5,32,(b,1,1,1),generator=g,device=D)
        length=torch.randint(1,9,(b,1,1,1),generator=g,device=D)
        x=x.masked_fill((clock>=onset)&(clock<onset+length),0)
        pred,_=tracker(x)
        valid=(x[...,2]>.72).int().cumsum(1)>=3
        weight=valid.float()*(1+.65*(x[...,2]<.5))
        error=F.smooth_l1_loss(pred,y,beta=.22,reduction='none')
        return (error.mean((-2,-1))*weight).mean()
    train(tracker,loss,steps,'tracker',folder,.0025)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='weights')
    train_motion(ROOT/parser.parse_args().out)
