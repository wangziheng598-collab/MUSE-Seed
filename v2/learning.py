"""Online prototype formation and bounded reservoir replay, independent of the world."""
import sys, math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from motor import *

class Library:
    def __init__(self):
        self.centers=torch.zeros(64,3)
        self.hits=torch.zeros(64,dtype=torch.long)
        self.links=torch.zeros(64,64,dtype=torch.long)
        self.size=0
        self.pending=[]
        self.current=-1

    def nearest(self,z):
        if not self.size:return -1,float('inf')
        d=(self.centers[:self.size]-z).norm(dim=-1)
        j=int(d.argmin())
        return j,float(d[j])

    def add(self,z):
        idx,d=self.nearest(z)
        if d>.82 and self.size<len(self.centers):
            if self.pending and (self.pending[0]-z).norm()>.55:self.pending.clear()
            self.pending.append(z.clone())
            if len(self.pending)<5:return -1
            idx=self.size
            self.size+=1
            self.centers[idx]=torch.stack(self.pending).mean(0)
        self.pending.clear()
        self.hits[idx]+=1
        self.centers[idx].lerp_(z,1/min(200,int(self.hits[idx])+5))
        if self.current>=0:self.links[self.current,idx]+=1
        self.current=idx
        return idx

class Student:
    def __init__(self,seed=801,replay=True):
        self.model=load()
        self.model.requires_grad_(False)
        self.model.motor.requires_grad_(True)
        self.opt=torch.optim.AdamW(self.model.motor.parameters(),lr=.00085)
        self.lib=Library()
        self.g=torch.Generator().manual_seed(seed)
        self.replay=replay
        self.recent=torch.empty(0,9)
        self.buffer=torch.zeros(4096,9)
        self.seen=0
        self.updates=0
    def learn(self,z,x,y):
        row=torch.cat([z,x,y]).detach()
        self.recent=torch.cat([self.recent,row[None]])[-32:]
        self.seen+=1
        n=min(len(self.buffer),self.seen)
        k=self.seen-1 if self.seen<=len(self.buffer) else int(torch.randint(self.seen,(1,),generator=self.g))
        if k<n: self.buffer[k]=row
        if self.seen%2:return
        # Identical total batch size for replay and recent-only control.
        idx=torch.randint(n,(32,),generator=self.g)
        j=torch.randint(len(self.recent),(32,),generator=self.g)
        b=torch.cat([self.recent,self.buffer[idx] if self.replay else self.recent[j]])
        self.opt.zero_grad(set_to_none=True)
        loss=F.smooth_l1_loss(self.model.motor(b[:,:7]),b[:,7:],beta=.065)
        if not torch.isfinite(loss):raise ValueError('non-finite update')
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.motor.parameters(),.6)
        self.opt.step()
        self.updates+=1
    def pack(self):
        return dict(model=self.model.state_dict(),opt=self.opt.state_dict(),library=vars(self.lib),
            generator=self.g.get_state(),recent=self.recent,buffer=self.buffer,seen=self.seen,updates=self.updates)
    def restore(self,a):
        self.model.load_state_dict(a['model'])
        self.opt.load_state_dict(a['opt'])
        vars(self.lib).update(a['library'])
        self.g.set_state(a['generator'])
        for k in ['recent','buffer','seen','updates']:setattr(self,k,a[k])

def curriculum(seed):
    g=torch.Generator().manual_seed(seed)
    agents=[Student(seed,True),Student(seed,False)]
    rules=[(-2.23,.66,.59),(.13,.79,.37),(2.34,.58,.62),(-1.17,.62,.47)]
    targets=[sample(512,g,*r) for r in rules]
    @torch.no_grad()
    def errors(a):
        return [round(float((a.model(h,x)-y).norm(dim=-1).mean()),5) for h,x,y in targets]
    rows=[list(map(errors,agents))]
    for r in rules:
        h,x,y=sample(480,g,*r)
        z=agents[0].model.encode(h).detach()
        for i in range(len(y)):
            for a in agents:
                a.lib.add(z[i])
                a.learn(z[i],x[i],y[i])
        rows.append(list(map(errors,agents)))
    lib=agents[0].lib
    by_rule=torch.stack([torch.cdist(agents[0].model.encode(h),lib.centers[:lib.size]).argmin(1).bincount(minlength=lib.size) for h,x,y in targets])
    return dict(seed=seed,error=rows,prototypes=lib.size,assignments=by_rule.tolist())
if __name__=='__main__':
    result=[curriculum(i) for i in (412,982,735)]
    path=ROOT/'retention.json'
    path.write_text(json.dumps(result,indent=2))
    for r in result:print(r)
