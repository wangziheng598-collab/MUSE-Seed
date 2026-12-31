"""MUSE-Seed 0.2. Pixel perception and causal tracking. No language inputs."""
import argparse, json, time, math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
D='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(3)
torch.set_float32_matmul_precision('high')
N=32
LO,HI=2.5,28.5
MID=(HI+LO)/2
R=(HI-LO)/2
axis=torch.arange(N,device=D,dtype=torch.float32)
grid=torch.stack(torch.meshgrid(axis,axis,indexing='xy'),-1)
def rng(seed):
    return torch.Generator(device=D).manual_seed(seed)

def world(b,t,g,width=None,speed=1.,noise=.065,blank=False,detail=False):
    """Two equal-brightness shapes. Walls reflect. Objects may cross one another."""
    def u(*s): return torch.rand(*s,generator=g,device=D)
    start=u(b,1,2,2)*2*R
    velocity=(u(b,1,2,2)*1.5+.45)*speed*torch.sign(u(b,1,2,2)-.5)
    raw=start+torch.arange(t,device=D)[None,:,None,None]*velocity
    p=HI-((raw%(4*R))-2*R).abs()
    dim=(u(b,1,1,1)>.5)
    w=(u(b,1,1,1)*6+5 if width is None else torch.full((b,1,1,1),float(width),device=D))
    center=u(b,1,1,1)*10+MID-5
    screen=(torch.where(dim,grid[...,0],grid[...,1])-center).abs()<w/2
    if width is None: screen=screen & (u(b,1,1,1)>.18)
    dx=(grid[...,0]-p[...,0,None,None]).abs()
    dy=(grid[...,1]-p[...,1,None,None]).abs()
    dist=torch.stack([(dx[:,:,0].square()+dy[:,:,0].square()).sqrt(),torch.maximum(dx[:,:,1],dy[:,:,1])],2)
    shape=(2.75-dist).clamp(0,1)
    if blank:
        shape=shape*(u(b,1,2,1,1)>.12)
    exposed=shape*(~screen[:,:,None])
    # Only count pixels that distinguish the object from the OTHER shape.
    fraction=(exposed*(1-shape.flip(2))).sum((-1,-2))/shape.sum((-1,-2)).clamp_min(1)
    image=exposed.amax(2)*.88+screen*.31+noise*u(b,t,N,N)
    if detail: return image,p,fraction,exposed.sum((-1,-2))==0
    return image,p,fraction

class Eye(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.PixelUnshuffle(2),nn.Conv2d(4,32,3,padding=1),nn.SiLU(),
            nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),
            nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,8,1),nn.PixelShuffle(2))
    def forward(self,image):
        z=self.net(image.reshape(-1,1,N,N).contiguous(memory_format=torch.channels_last))
        # Two spatial probability distributions, each with an extra null outcome.
        return F.pad(z.flatten(2).float(),(0,1)).log_softmax(-1)
    def sense(self,image):
        prob=self(image).exp()
        mass=prob[...,:-1]
        confidence=mass.sum(-1,keepdim=True)
        pos=mass@grid.view(-1,2)/confidence.clamp_min(1e-7)
        obs=torch.cat([((pos-MID)/R).clamp(-1,1),confidence],-1)
        return obs.view(*image.shape[:2],2,3)

def eye_loss(model,img,p,vis):
    q=model(img)
    p=p.reshape(-1,2,2)
    v=vis.reshape(-1,2,1)
    dist=(grid.reshape(1,1,-1,2)-p[:,:,None,:]).square().sum(-1)
    target=(-dist/.52).softmax(-1)
    weight=((v-.45)/.38).clamp(0,1)
    return -(weight*(q[...,:-1]*target).sum(-1,keepdim=True)+(1-weight)*q[...,-1:]).mean()

def load(model,file):
    model.load_state_dict(torch.load(file,map_location=D,weights_only=True))
    return model.eval()

def train(module,loss_fn,steps,name,folder,lr):
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/(name+'.pt')
    if path.exists(): raise FileExistsError('Choose a new output folder')
    opt=torch.optim.AdamW(module.parameters(),lr=lr,fused=D=='cuda')
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,lr,steps,pct_start=.08,div_factor=6)
    begin=time.perf_counter()
    for i in range(1,steps+1):
        opt.zero_grad(set_to_none=True)
        loss=loss_fn(i)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(),2.)
        opt.step()
        schedule.step()
        if i==1 or i%200==0 or i==steps:
            value=loss.item()
            if not math.isfinite(value): raise ValueError('non-finite loss')
            row=dict(module=name,step=i,loss=value,seconds=round(time.perf_counter()-begin,3),
                peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20,1) if D=='cuda' else None)
            print(row,flush=True)
            with (folder/'training.jsonl').open('a') as f: print(json.dumps(row),file=f)
    torch.save(module.state_dict(),path)

def train_eye(folder,steps=2400):
    torch.manual_seed(720)
    g=rng(701)
    eye=Eye().to(D,memory_format=torch.channels_last)
    def loss(i):
        img,p,vis=world(192,1,g,blank=True)
        with torch.autocast(D,dtype=torch.bfloat16,enabled=D=='cuda'):
            return eye_loss(eye,img,p,vis)
    train(eye,loss,steps,'eye',folder,.003)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='weights')
    train_eye(ROOT/parser.parse_args().out)

