"""Cooperative workbench. Teacher labels never enter the receiver or its messages."""
from pathlib import Path
import torch,math
from torch import nn
from torch.nn import functional as F
HOME=Path(__file__).resolve().parent
torch.set_num_threads(2)
def hot(i,k):
    return (i[...,None]==torch.arange(k,device=i.device)).float()
def get(x,j):
    return x[torch.arange(len(x),device=x.device),j]
def adjacency(n,device):
    i=torch.arange(n*n,device=device)
    r,c=i//n,i%n
    return torch.stack([r*n+(c-1)%n,r*n+(c+1)%n,((r-1)%n)*n+c,((r+1)%n)*n+c],1)

def batch(b,g,split='train',hops=1):
    dev=g.device
    def u(*dims):return torch.rand(*dims,generator=g,device=dev)
    nums=torch.arange(16,device=dev)
    objects=u(b,16).argsort(1)
    obj=torch.cat([hot(objects//4,4),hot(objects%4,4)],-1)
    # One of the four operators is withheld for every pair of attributes.
    a=(u(b)*16).long()
    codes=objects.gather(1,a[:,None]).squeeze(1)
    color,shape=codes//4,codes%4
    test=(color+shape)%4
    ops=(u(b,hops)*4).long()
    if split=='train':ops[:,0]=(test+1+(u(b)*3).long())%4
    elif split=='held':ops[:,0]=test
    adj=adjacency(4,dev)
    ptr=a
    for k in range(hops):ptr=adj[ptr,ops[:,k]]
    order=torch.cat([color[:,None],shape[:,None],ops],1)
    mech=(u(b,16)*3).long()
    load=.23+u(b,16)*.86
    locks=torch.cat([hot(mech,3),load[...,None]],-1)
    # Nine tools, permuted, with distinct efficiencies. A helper provides extra force.
    ids=u(b,9).argsort(1)
    strength=.43+.30*(ids%3)+.06*(u(b,9)-.5)
    tools=torch.cat([hot(ids//3,3),strength[...,None]],-1)
    cap=.56+.74*u(b,3)
    probes=.45+.5*u(b,3,4)
    obs=torch.cat([probes,probes*cap[:,:,None]+.018*(u(b,3,4)-.5)],-1)
    need=get(mech,ptr)
    demand=get(load,ptr)
    kinds=ids//3
    helper=(torch.arange(18,device=dev)%2).float()
    force=(cap.gather(1,kinds)*strength).repeat_interleave(2,1)+helper*.56
    valid=(kinds==need[:,None]).repeat_interleave(2,1)&(force>=demand[:,None])
    price=strength.repeat_interleave(2,1)+helper*.94
    best=price.masked_fill(~valid,9).argmin(1)
    return dict(order=order,obj=obj,adj=adj,locks=locks,tools=tools,obs=obs,
        anchor=a,ptr=ptr,valid=valid,price=price,best=best,cap=cap,force=force,ids=ids,objects=objects)

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.seq=nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,d))
    def forward(self,x):return x+.3*self.seq(x)
def head(i,d,o):
    return nn.Sequential(nn.Linear(i,d),nn.SiLU(),Block(d),Block(d),nn.Linear(d,o))
class Team(nn.Module):
    def __init__(self):
        super().__init__()
        # Slots have fixed roles. Which signal carries each value is learned jointly.
        self.scout=nn.Parameter(.3*torch.randn(3,4,4))
        self.locate=head(16,192,1)
        self.relation=head(4,128,4)
        self.body=head(8,128,1)
        self.judge=head(12,320,2)
    def lexicon(self,temp=1.):
        p=(self.scout/temp).clamp(-12,12).exp()
        for _ in range(4):
            p=p/p.sum(1,keepdim=True)
            p=p/p.sum(2,keepdim=True)
        return p
    def speak(self,order,temp=1.,hard=False):
        lex=self.lexicon(temp)
        pos=torch.arange(order.size(1),device=order.device).clamp_max(2)
        p=lex[pos,order]
        return hot(p.argmax(-1),4) if hard else p
    def listen(self,obj,adj,msg):
        cue=msg[:,:2].flatten(1)[:,None].expand(-1,obj.size(1),-1)
        anchor=self.locate(torch.cat([obj,cue],-1)).float().squeeze(-1)
        p=anchor.softmax(-1)
        turns=self.relation(msg[:,2:]).float().softmax(-1)
        for k in range(turns.size(1)):
            # For each destination, gather the four possible predecessor probabilities.
            p=(p[:,adj[:,[1,0,3,2]]]*turns[:,k,None,:]).sum(-1)
        return anchor,p
    def decide(self,lock,tools,obs):
        ability=self.body(obs).float().squeeze(-1)
        b=obs.size(0)
        assist=(torch.arange(18,device=obs.device)%2).float().view(1,18,1)
        z=torch.cat([lock[:,None].expand(-1,18,-1),tools.repeat_interleave(2,1),
                     ability[:,None].expand(-1,18,-1),assist.expand(b,-1,-1)],-1)
        s=self.judge(z).float()
        return ability,s[:,:,0],s[:,:,1]
    def forward(self,d,msg):
        anchor,p=self.listen(d['obj'],d['adj'],msg)
        lock=(p[...,None]*d['locks']).sum(1)
        ability,score,valid=self.decide(lock,d['tools'],d['obs'])
        return anchor,p,ability,score,valid

def objective(team,d,temp):
    msg=team.speak(d['order'],temp)
    a,p,cap,score,ok=team(d,msg)
    # The actuator calibration loss supervises measured efficacy, not a linguistic label.
    L=F.cross_entropy(a,d['anchor'])-get(p,d['ptr']).clamp_min(1e-8).log().mean()
    L=L+F.cross_entropy(score,d['best'])+2*F.binary_cross_entropy_with_logits(ok,d['valid'].float())
    L=L+8*F.mse_loss(cap,d['cap'])
    return L+.06*(msg*(1-msg)).sum(-1).mean()

def load(folder=HOME):
    t=Team()
    t.load_state_dict(torch.load(folder/'team.pt',map_location='cpu',weights_only=True))
    return t.requires_grad_(False).eval()
