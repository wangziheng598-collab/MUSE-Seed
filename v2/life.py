"""Persistent visual environment and rolling imagination. CPU only for the live process."""
import sys,os,random
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='-1'
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
sys.path.insert(0,str(BASE.parent/'lab'))
from learning import *
from core import Core,models,ROOT as OLD
from vision import grid
from imagine import Imagine

def frozen(model,file):
    model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
    return model.requires_grad_(False).eval()

def bounce(p,v):
    q=p+v
    return 28.5-((q-2.5)%52-26).abs(),torch.where((q<2.5)|(q>28.5),-v,v)

def render(p,s):
    d=(grid-p).norm(dim=-1)
    b=(grid-s).abs().amax(-1)
    return (2.75-torch.minimum(d,b)).clamp(0,1)*.88+.03

class Camera:
    def __init__(self):
        self.eye,self.tracker=models(OLD/'weights')
        self.core=frozen(Core(),BASE.parent/'lab/release/v03.pt')
        self.future=frozen(Imagine(),BASE.parent/'lab/release/v04.pt')
        self.h=None
    @torch.no_grad()
    def read(self,img):
        x=self.eye.sense(img[None,None])
        pred,self.h=self.tracker(x,self.h)
        slots=torch.cat([pred[:,0,:,0],x[:,0,:,2:],self.h.reshape(1,2,192)],-1)
        v=self.core(slots)[0][0,1]
        q=slots[0,1,:2]
        t=torch.arange(1,13)[:,None]
        return self.future(q,v,t).clamp(2.5,28.5)

def vec(angle):return torch.stack([angle.cos(),angle.sin()],-1)

class World:
    # World parameters stay internal to the simulator; only the command response enters training.
    def __init__(self):
        self.p=torch.tensor([7.,12.])
        self.v=torch.tensor([.5,.35])
        self.square=torch.tensor([22.,20.])
        self.speed=torch.tensor([-1.13,.84])
        self.clock=0
        self.season=0
        self.rules=[(-.35,.68,.53),(2.24,.61,.56),(-2.33,.69,.59),(.93,.78,.42)]
    def rule(self):
        r=self.rules[self.season%4]
        drift=.19*math.sin(self.season*.83)
        return (r[0]+drift,r[1],r[2])
    def step(self,u):
        y=physics(self.v,u,*map(torch.tensor,self.rule()))
        self.p,self.v=bounce(self.p,y)
        self.square,self.speed=bounce(self.square,self.speed)
        self.clock+=1
        self.season=self.clock//240
        return y

class Life:
    def __init__(self,seed=517):
        self.cam=Camera()
        self.student=Student(seed)
        self.w=World()
        self.g=torch.Generator().manual_seed(seed)
        self.history=torch.empty(0,6)
        self.visits=torch.zeros(8,8)
        self.trail=[]
        self.errors=[]
        self.dreams=[]
        self.skills=[]
        self.plan=None
        self.lines=[]
        self.goal=None
        self.aim='search'
        self.predicted=None
        self.last_z=None
        self.pred_errors=[]
        self.goal_count=0
        self.spawn=[]
        self.journal=[]
        self.idea_count=0

    def candidates(self,n=48):
        # Continuous angle sequences: smooth primitives plus crossover and mutation.
        t=torch.arange(12)/11
        a,b,c,d,e,f=torch.rand(6,n,1,generator=self.g)*2-1
        angles=math.pi*(a+b*t+.6*c*torch.sin((2+d)*t*math.pi)+e*t.square()+f*t**3)
        if len(self.skills)>1:
            bank=torch.stack(self.skills)
            k=n//2
            i,j=torch.randint(len(bank),(2,k),generator=self.g)
            cut=torch.randint(2,11,(k,1),generator=self.g)
            recombined=torch.where(torch.arange(12)<cut,bank[i],bank[j])
            angles[:k]=recombined+torch.randn(k,1,generator=self.g)*.55+torch.randn(k,12,generator=self.g)*.14
        if self.plan is not None:angles[-1]=self.plan.roll(-3)
        return angles

    @torch.no_grad()
    def roll(self,z,angles):
        u=vec(angles)
        p=self.w.p.expand(len(angles),2)
        v=self.w.v.expand_as(p)
        paths=[]
        for a in u.unbind(1):
            v=self.student.model.predict(z.expand(len(angles),3),torch.cat([v,a],1)).clamp(-4,4)
            p,v=bounce(p,v)
            paths.append(p)
        return torch.stack(paths,1)

    def density(self,path):
        ix=((path-2.5)/26*8).long().clamp(0,7)
        return self.visits[ix[...,1],ix[...,0]]

    @torch.no_grad()
    def imagine(self,z):
        bank=self.student.lib
        if bank.size<2:return
        # Blend two learned motor contexts. Dream data NEVER enters the replay buffer.
        i,j=torch.randperm(bank.size,generator=self.g)[:2].tolist()
        weight=.2+.6*float(torch.rand((),generator=self.g))
        alt=bank.centers[i].lerp(bank.centers[j],weight)
        candidates=self.candidates(64)
        dream=self.roll(alt,candidates)
        ordinary=self.roll(z,candidates)
        score=(dream-ordinary).norm(dim=-1).mean(1)+5/(1+self.density(dream[:,-1])).sqrt()
        k=int(score.argmax())
        self.idea_count+=1
        self.dreams=(self.dreams+[dict(time=self.w.clock,parents=[i,j],ratio=weight,
            path=dream[k].tolist(),control=ordinary[k].tolist(),source='imagined')])[-32:]
        self.goal=dream[k,-1].clone()

    @torch.no_grad()
    def decide(self,z,square):
        if self.w.clock%96==0:self.imagine(z)
        if self.goal is not None and self.w.clock%96<18:
            self.aim='dream'
        elif self.w.clock%72<24:self.aim='search'
        else:self.aim='follow'
        actions=self.candidates()
        paths=self.roll(z,actions)
        if self.aim=='search':
            cost=self.density(paths).log1p().mean(1)-.07*(paths[:,-1]-self.w.p).norm(dim=-1)
        else:
            target=square if self.aim=='follow' else self.goal
            distance=(paths-target).norm(dim=-1)
            cost=distance[:,4:].mean(1)+distance[:,-1]*.6
        k=int(cost.argmin())
        self.plan=actions[k].clone()
        self.lines=paths[::4].tolist()+[paths[k].tolist()]
        self.predicted=paths[k,2].clone()
        self.skills=(self.skills+[self.plan])[-96:]

    def tick(self):
        w=self.w
        t=w.clock
        student=self.student
        sq=self.cam.read(render(w.p,w.square))
        if t%3==0 and self.predicted is not None:
            self.pred_errors=(self.pred_errors+[float((self.predicted-w.p).norm())])[-256:]
        if len(self.history)==WINDOW:
            z=student.model.encode(self.history)
            self.last_z=z
            count=student.lib.size
            concept=student.lib.add(z)
            if student.lib.size>count:self.spawn.append(t)
            if t%3==0:self.decide(z,sq)
        # Brief exploration also generates varied evidence when motion is uncertain.
        if self.plan is None or float(torch.rand((),generator=self.g))<.045:
            u=vec(torch.rand((),generator=self.g)*math.tau)
        else:u=vec(self.plan[t%3])
        x=torch.cat([w.v,u])
        if self.last_z is not None:
            with torch.no_grad():forecast=student.model.predict(z,x)
        y=w.step(u)
        if self.last_z is not None:
            err=float((forecast-y).norm())
            self.errors=(self.errors+[err])[-512:]
            student.learn(z,x,y)
        self.history=torch.cat([self.history,torch.cat([x,y])[None]])[-WINDOW:].clone()
        self.visits*=.9996
        i,j=((w.p-2.5)/26*8).long().clamp(0,7).tolist()
        self.visits[j,i]+=1
        self.trail=(self.trail+[w.p.tolist()])[-96:]
        if self.aim=='dream' and self.goal is not None and (w.p-self.goal).norm()<2.5:
            self.goal=None
            self.goal_count+=1
        if w.clock%120==0:
            self.journal=(self.journal+[dict(tick=w.clock,prototypes=student.lib.size,
                recent_error=sum(self.errors[-96:])/96,dreams=self.idea_count,updates=student.updates)])[-256:]

    def pack(self):
        extra={k:v for k,v in vars(self).items() if k not in ('w','cam','student','g')}
        return dict(version=2,world=vars(self.w),hidden=self.cam.h,g=self.g.get_state(),
                    learning=self.student.pack(),extra=extra)
    def save(self,path):
        tmp=path.with_suffix('.tmp')
        torch.save(self.pack(),tmp)
        os.replace(tmp,path)

    @classmethod
    def resume(cls,path):
        a=torch.load(path,map_location='cpu',weights_only=True)
        if a['version']!=2:raise ValueError('Checkpoint version')
        obj=cls()
        vars(obj.w).update(a['world'])
        obj.cam.h=a['hidden']
        obj.g.set_state(a['g'])
        obj.student.restore(a['learning'])
        vars(obj).update(a['extra'])
        return obj
