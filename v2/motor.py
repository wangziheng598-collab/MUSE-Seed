"""Prediction-first motor representation. No regime IDs or action labels in training."""
from pathlib import Path
import torch,math,time,json
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(1)
WINDOW=8

def physics(v,u,angle,drag,strength):
    c,s=angle.cos(),angle.sin()
    a,b=u.unbind(-1)
    return v*drag[...,None]+strength[...,None]*torch.stack((a*c-b*s,a*s+b*c),-1)

def sample(n,g,angle=None,drag=.69,strength=.53):
    def rand(*dims):return torch.rand(*dims,device=g.device,generator=g)
    if angle is None:
        t=(rand(n,1)-.5)*2.8
        d=.52+.29*rand(n,1)
        k=.32+.39*rand(n,1)
    else:
        t=torch.full((n,1),float(angle),device=g.device)
        d=torch.full_like(t,drag)
        k=torch.full_like(t,strength)
    v=(rand(n,WINDOW+1,2)-.5)*3.5
    rad=rand(n,WINDOW+1)*math.tau
    u=torch.stack([rad.cos(),rad.sin()],-1)
    y=physics(v,u,t,d,k)
    rows=torch.cat([v,u,y],-1)
    return rows[:,:WINDOW],rows[:,-1,:4],y[:,-1]

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(6,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.bottleneck=nn.Sequential(nn.Linear(64,48),nn.SiLU(),nn.Linear(48,3))
        self.motor=nn.Sequential(nn.Linear(7,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,2))
    def encode(self,memory):
        return self.bottleneck(self.encoder(memory).mean(-2))
    def predict(self,z,x):
        return self.motor(torch.cat([z,x],-1))
    def forward(self,h,x):return self.predict(self.encode(h),x)

def load(folder=ROOT):
    m=Model()
    m.load_state_dict(torch.load(folder/'base.pt',weights_only=True,map_location='cpu'))
    return m.eval()

def train(folder):
    path=folder/'base.pt'
    if path.exists(): raise FileExistsError('Use a new folder')
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(312)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    g=torch.Generator(device=device).manual_seed(814)
    m=Model().to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,fused=device=='cuda')
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,.003,5000,pct_start=.06)
    start=time.perf_counter()
    history=[]
    for i in range(1,5001):
        h,x,y=sample(768,g)
        loss=F.mse_loss(m(h,x),y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
        if i==1 or i%500==0:
            rec=dict(step=i,mse=loss.item(),seconds=round(time.perf_counter()-start,2))
            history.append(rec)
            print(rec,flush=True)
    torch.save(m.cpu().state_dict(),path)
    g=torch.Generator().manual_seed(1895)
    with torch.no_grad():
        h,x,y=sample(8192,g)
        z=m.encode(h)
        err=lambda z:(m.predict(z,x)-y).norm(dim=1).mean().item()
        result=dict(device=device,history=history,mean_error=err(z),swapped=err(z.roll(1,0)),std=z.std(0).tolist())
        print(result)
        (folder/'pretrain.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    import sys
    train(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
