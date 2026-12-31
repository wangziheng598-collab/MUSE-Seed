"""Predict responses to new interventions from small sets of coupled observations."""
from pathlib import Path
import torch,math
from torch import nn
from torch.nn import functional as F
HOME=Path(__file__).resolve().parent
torch.set_num_threads(2)
def unit(theta):return torch.stack([theta.cos(),theta.sin()],-1)
def turn(x):
    return torch.stack([-x[...,1],x[...,0]],-1)
def sample(n,g,hold=False):
    def rand(*dims):return torch.rand(*dims,device=g.device,generator=g)
    theta,k,d,spin,shear,wind=(rand(6,n,1,1)-.5).unbind()
    theta=theta*math.tau
    k=.55+.5*k
    d=.67+.32*d
    spin=.24*spin
    shear=shear*(.55 if hold else .3)
    wind=wind*.88
    if hold:
        # Outside training range: stronger cross-axis coupling.
        shear=shear.sign()*(.17+.16*shear.abs())
    v=(rand(n,16,2)-.5)*3.6
    u=unit(rand(n,16)*math.tau)
    base=d*v+spin*turn(v)
    effect=k*(theta.cos()*u+theta.sin()*turn(u))+shear*u.flip(-1)
    # A nuisance simultaneously drives the observed action and the background force.
    # Flipping the actuator in a simulator fork leaves this other force unchanged.
    noise=wind*u[:,:8]+.04*(rand(n,8,2)-.5)
    a=base[:,:8]+effect[:,:8]+noise
    b=base[:,:8]-effect[:,:8]+noise
    history=torch.cat([v[:,:8],u[:,:8],a,b,torch.ones_like(b[...,:1])],-1)
    return history,torch.cat([v[:,8:],u[:,8:]],-1),torch.cat([base[:,8:],effect[:,8:]],-1)

class Skip(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,d))
    def forward(self,x):return x+.35*self.net(x)

class Brain(nn.Module):
    def __init__(self):
        super().__init__()
        self.events=nn.Sequential(nn.Linear(9,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),Skip(256))
        self.rules=nn.Sequential(nn.Linear(256,512),nn.SiLU(),Skip(512),Skip(512),nn.Linear(512,32))
        self.decode=nn.Sequential(nn.Linear(36,384),nn.SiLU(),Skip(384),Skip(384),nn.Linear(384,4))
    def encode(self,h):
        return self.rules(self.events(h).mean(-2))
    def predict(self,z,x):
        return self.decode(torch.cat([z[:,None].expand(-1,x.size(1),-1),x],-1))
    def forward(self,h,x):return self.predict(self.encode(h),x)
def load(folder=HOME):
    m=Brain()
    m.load_state_dict(torch.load(folder/'brain.pt',map_location='cpu',weights_only=True))
    return m.requires_grad_(False).eval()
