"""Branch the persistent v2 world. Action feedback is paired by a simulator-side intervention."""
import os,sys,math
from pathlib import Path
V3=Path(__file__).resolve().parent
V2=V3.parent/'v2'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
sys.path.insert(0,str(V2))
sys.path.insert(0,str(V3))
from life import Life,World,bounce,vec,physics,torch
from alphabet import Alphabet
from neural import load as load_brain

def glyph(code):
    return 'ABCDEFGHJKLMNPQR'[code//16]+'·'+format(code%16,'X')

class Fork(World):
    def step(self,u):
        # Negative action from the identical pre-action state. This branch has no side effects.
        reverse=physics(self.v,-u,*map(torch.tensor,self.rule()))
        row=torch.cat([self.v,u])
        forward=super().step(u)
        self.measurement=torch.cat([row,forward,reverse,torch.ones(1)])
        return forward

class Agent(Life):
    @classmethod
    def branch(cls,path=V3/'origin.pt'):
        a=Life.resume(path)
        a.__class__=cls
        a.w.__class__=Fork
        a.base_tick=a.w.clock
        a.base_updates=a.student.updates
        a.pairs=torch.empty(0,9)
        a.code=-1
        a.drift=0.
        a.current_map=None
        a.wordstream=[]
        a.sequence={}
        a.compounds={}
        a.counts=torch.zeros(256,dtype=torch.long)
        a.goal=None
        a.aim='free'
        a.value=torch.zeros(3)
        a.trials=torch.zeros(3)
        a.wins=torch.zeros(3)
        a.goals=[]
        a.dreams=[]
        a.idea_count=0
        a.goal_count=0
        a.start_at=a.base_tick
        a.active=-1
        a.plan_mode='adaptive'
        a.causal_log=[]
        a.draws=0
        a.scores=[]
        a.attach()
        return a

    @torch.no_grad()
    def attach(self):
        self.brain=load_brain()
        self.alphabet=Alphabet.read()
        self.mapping=self.matrix(self.alphabet.fine.flatten(0,1))
    def matrix(self,z):
        # Estimate the local action and inertia maps via symmetric unit probes of the decoder.
        eye=torch.eye(4)
        q=torch.cat([eye,-eye]).expand(len(z),-1,-1)
        ans=self.brain.predict(z,q)
        y=ans[...,:2]+ans[...,2:]
        return (y[:,:4]-y[:,4:])*.5
    def pack(self):
        payload=super().pack()
        for k in ('brain','alphabet','mapping'):payload['extra'].pop(k,None)
        payload['version']=3
        return payload
    @classmethod
    def resume(cls,path):
        obj=cls()
        obj.w.__class__=Fork
        a=torch.load(path,map_location='cpu',weights_only=True)
        if a['version']!=3:raise ValueError('Expected v3')
        vars(obj.w).update(a['world'])
        obj.cam.h=a['hidden']
        obj.g.set_state(a['g'])
        obj.student.restore(a['learning'])
        vars(obj).update(a['extra'])
        obj.attach()
        return obj

    @torch.no_grad()
    def symbolize(self):
        z=self.brain.encode(self.pairs[None])
        k=int(self.alphabet.code(z)[0])
        self.current_map=self.matrix(z)[0]
        self.counts[k]+=1
        if self.code!=k:
            if self.code>=0:
                link=(self.code,k)
                self.sequence[link]=self.sequence.get(link,0)+1
                if self.sequence[link]>=3 and link not in self.compounds and len(self.compounds)<512:
                    self.compounds[link]=len(self.compounds)
            self.code=k
            self.wordstream=(self.wordstream+[k])[-40:]

    @torch.no_grad()
    def rollout(self,acts,maps):
        p=self.w.p.expand(len(acts),2)
        v=self.w.v.expand_as(p)
        path=[]
        for u,m in zip(vec(acts).unbind(1),maps):
            x=torch.cat([v,u],-1)
            v=x@m if m.ndim==2 else (x[:,None]@m).squeeze(1)
            p,v=bounce(p,v.clamp(-4,4))
            path.append(p)
        return torch.stack(path,1)

    @torch.no_grad()
    def imagine(self,z=None):
        if self.code<0:return
        n=64
        ids=torch.randint(256,(n,2),generator=self.g)
        if self.compounds:
            words=torch.tensor(list(self.compounds))
            ids[:16]=words[torch.randint(len(words),(16,),generator=self.g)]
        ids[16:32,0]=self.code
        one,two=self.mapping[ids].unbind(1)
        split=torch.randint(3,10,(n,1,1),generator=self.g)
        acts=self.candidates(n)
        mixed=self.rollout(acts,[torch.where(t<split,one,two) for t in range(12)])
        left=self.rollout(acts,[one]*12)
        right=self.rollout(acts,[two]*12)
        control=self.rollout(acts,[self.current_map]*12)
        divergence=torch.minimum((mixed-left).norm(dim=-1).mean(1),(mixed-right).norm(dim=-1).mean(1))
        diff=(mixed-control).norm(dim=-1).mean(1)
        score=divergence+.25*diff+2.5/(1+self.density(mixed[:,-1])).sqrt()
        k=int(score.argmax())
        self.idea_count+=1
        self.dreams=(self.dreams+[dict(time=self.w.clock,parents=ids[k].tolist(),switch=int(split[k]),
            path=mixed[k].tolist(),control=control[k].tolist(),actions=acts[k].tolist(),
            distinction=float(divergence[k]),difference=float(diff[k]),source='imagined')])[-48:]

    def finish(self):
        if self.goal is None:return
        dist=float((self.w.p-self.goal).norm())
        won=dist<=2.5
        if not won and self.w.clock-self.start_at<18:return
        i=self.active
        self.trials[i]+=1
        self.wins[i]+=int(won)
        reward=.55*int(won)+.45*max(-1.,1-dist/self.initial_distance)
        self.value[i]=.82*self.value[i]+.18*reward
        self.goal_count+=int(won)
        self.goals=(self.goals+[dict(step=self.w.clock,source=i,hit=won,start=self.initial_distance,end=dist,
            symbol=self.code,duration=self.w.clock-self.start_at)])[-512:]
        self.goal=None

    def choose_goal(self,paths,square):
        self.imagine()
        novelty=(1+self.density(paths[:,-1])).rsqrt()
        travel=(paths[:,-1]-self.w.p).norm(dim=-1)
        frontier=paths[int((novelty+.012*travel).argmax()),-1]
        possible=torch.stack([frontier,square[-1],torch.tensor(self.dreams[-1]['path'][-1])])
        distance=(possible-self.w.p).norm(dim=-1)
        reachable=torch.cdist(possible,paths[:,-1]).amin(1)
        bonus=.57*((self.trials.sum()+2).log()/(1+self.trials)).sqrt()
        utility=.65*self.value+bonus+1.3*(1+self.density(possible)).rsqrt()+.45*torch.exp(-reachable/4)
        utility+=.27*torch.exp(-((distance-12)/8).square())-2*(distance<4).float()
        self.scores=utility.tolist()
        self.active=int(utility.argmax()) if self.plan_mode=='adaptive' else int(torch.randint(3,(),generator=self.baseline_g))
        self.aim=['frontier','target','invent'][self.active]
        self.goal=possible[self.active].clone()
        self.initial_distance=max(.01,float(distance[self.active]))
        self.start_at=self.w.clock

    @torch.no_grad()
    def decide(self,z,square):
        if self.current_map is None:return
        actions=self.candidates()
        neural=self.rollout(actions,[self.current_map]*12)
        memory=self.roll(z,actions)
        # Use the continually fitted v2 model as a second estimator.
        paths=neural*.78+memory*.22
        if self.goal is None:self.choose_goal(paths,square)
        dist=(paths-self.goal).norm(dim=-1)
        k=int((dist[:,:4].mean(1)*.25+dist.amin(1)+.12*dist[:,-1]).argmin())
        self.plan=actions[k].clone()
        self.lines=paths[::4].tolist()+[paths[k].tolist()]
        self.predicted=paths[k,2].clone()
        self.skills=(self.skills+[self.plan])[-96:]

    def tick(self):
        if len(self.pairs)==8 and self.w.clock%3==0:self.symbolize()
        super().tick()
        r=self.w.measurement
        if self.current_map is not None:
            err=float(((r[4:6]-r[6:8])*.5-r[2:4]@self.current_map[2:]).norm())
            self.causal_log=(self.causal_log+[err])[-256:]
        self.pairs=torch.cat([self.pairs,r[None]])[-8:].clone()
        self.finish()
