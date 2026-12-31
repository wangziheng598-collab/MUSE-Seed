"""Counterfactual trajectories. The simulator is used for labels and scoring only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
A=16

def turn(s):
    # Circle may change direction. Square continues as before.
    angle=torch.arange(A,device=D)*math.tau/A
    c,d=angle.cos(),angle.sin()
    rot=torch.stack([c,d,-d,c],-1).reshape(A,2,2)
    v=s[:,0,2:]
    circle=(v[:,None,None,:]@rot).squeeze(2)
    return torch.stack([circle,s[:,1,None,2:].expand_as(circle)],2)

def exact(x,v,t,drag=1.):
    d=torch.as_tensor(drag,device=D)
    dt=torch.where(d==1.,t,(1-d**t)/(1-d).clamp_min(1e-7))
    return HI-(((x-LO+v*dt)%(4*R))-2*R).abs()

class Imagine(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(4,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),
            nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))
    def forward(self,x,v,t,drag=1.):
        x,v,t,d=torch.broadcast_tensors(x,v,t,torch.as_tensor(drag,device=D))
        u=torch.stack([(x-MID)/R,v/3,t/12,(d-1)*5],-1)
        return self.net(u).squeeze(-1)*R+MID

def branches(fn,s,t=8,drag=1.):
    return fn(s[:,None,:,:2],turn(s),torch.as_tensor(t,device=D),drag)

def outcomes(fn,s,drag=1.):
    return torch.cat([gap(branches(fn,chunk,8,drag)) for chunk in s.split(1024)])

def chosen(cost,action):
    return cost.gather(1,action[:,None]).squeeze(1)

def compare(cost,pred):
    score=chosen(cost,pred.argmin(1))
    far=chosen(cost,pred.argmax(1))
    return dict(n=len(cost),unaltered=cost[:,0].mean().item(),random_mean=cost.mean().item(),
        nearest=score.mean().item(),farthest=far.mean().item(),oracle_min=cost.amin(1).mean().item(),
        oracle_max=cost.amax(1).mean().item(),near_hit=(score<5).float().mean().item(),
        no_turn_hit=(cost[:,0]<5).float().mean().item(),mean_abs_error=(cost-pred).abs().mean().item())

@torch.no_grad()
def assess(core,net,batch):
    x,r,p,v,_,p8=batch
    observed=state(core,x[r])[0]
    true=torch.cat([p[r],v[r]],-1)
    costs=outcomes(exact,true)
    pred=outcomes(net,observed)
    torch.testing.assert_close(costs[:,0],gap(p8[r]),rtol=.0001,atol=.0001)
    return dict(ready_fraction=float(r.float().mean()),normal=compare(costs,pred),
        simulator_state=compare(costs,outcomes(net,true)),
        drag_090=compare(outcomes(exact,true,.9),outcomes(net,observed,.9)))

def main():
    folder=directory()
    torch.manual_seed(149)
    g=rng(5120)
    net=Imagine().to(D)
    def loss(i):
        x,v,t,d=torch.rand(4,3072,device=D,generator=g)
        x=x*2*R+LO
        v=(v-.5)*6
        t=(t*12).floor()+1
        d=torch.where(d>.45,1.,.8+d*.45)
        pred=net(x,v,t,d)
        return F.smooth_l1_loss(pred,exact(x,v,t,d),beta=.15)
    fit(net,loss,folder,'v04',5000,.003)
    core=load(Core().to(D),folder/'v03.pt')
    save_report(folder/'v04.json',assess(core,net,data(12,57021)))
if __name__=='__main__':main()

