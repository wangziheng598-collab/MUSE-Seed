"""Persistent 4x4 workbench and two bounded, differently informed control policies."""
import os,sys,math
from pathlib import Path
ROOT4=Path(__file__).resolve().parent
os.environ['CUDA_VISIBLE_DEVICES']='-1'
sys.path.insert(0,str(ROOT4.parent/'v3'))
sys.path.insert(0,str(ROOT4))
from mind import Agent,Fork,torch,glyph
from team import load,batch,get,adjacency,hot
TOOLS=['扳手','千斤顶','电池']
LOCKS=['旋扣','压板','电闸']
COLORS=['青','橙','紫','粉']
SHAPES=['圆','方','菱','三角']
ARROWS='←→↑↓'
SIGNALS='◇△○□'
DOCK=torch.tensor([28.,15.5])
RACKS=torch.tensor([[3.3,6.],[3.3,15.5],[3.3,25.]])
SITES=torch.tensor([(7.+5.65*(i%4),6.+6.3*(i//4)) for i in range(16)])
def name(obj):
    return COLORS[obj//4]+SHAPES[obj%4]
def meaning(order):
    return name(order[0]*4+order[1])+'   '+'  '.join(ARROWS[j] for j in order[2:])

class Carrier(Agent):
    def finish(self):
        # The bench verifies pickup, actual tool contact and final delivery.
        return
    def decide(self,z,square):
        if self.goal is None:return
        super().decide(z,square)
    def load_payload(self,d):
        self.w.__class__=Fork
        vars(self.w).update(d['world'])
        self.cam.h=d['hidden']
        self.g.set_state(d['g'])
        self.student.restore(d['learning'])
        vars(self).update(d['extra'])
        self.attach()

class Bench:
    def __init__(self,folder=ROOT4,seed=4441,source=None):
        self.net=load(folder)
        self.g=torch.Generator().manual_seed(seed)
        if source is not None:
            d=torch.load(source,map_location='cpu',weights_only=True)
            if d['version']!=4:raise ValueError('Expected a MUSE 4.0 checkpoint')
            self.car=Carrier()
            self.car.load_payload(d['carrier'])
            self.g.set_state(d['random'])
            vars(self).update(d['bench'])
            return
        self.car=Carrier.resume(folder/'origin.pt')
        self.start_tick=self.car.w.clock
        self.start_updates=self.car.student.updates
        self.car.aim='work'
        self.car.plan=None
        self.car.predicted=None
        self.episodes=0
        self.success=0
        self.calls=0
        self.assisted=0
        self.optimal=0
        self.journal=[]
        self.past=[]
        self.message_counts={}
        self.curriculum=torch.zeros(3)
        self.mastery=torch.zeros(3)
        self.broken=False
        self.instrument=0
        self.new_task()

    def encode(self):
        extra={k:v for k,v in vars(self).items() if k not in ('net','car','g')}
        return dict(version=4,carrier=self.car.pack(),random=self.g.get_state(),bench=extra)
    def save(self,path):
        tmp=path.with_suffix('.tmp')
        torch.save(self.encode(),tmp)
        os.replace(tmp,path)

    def to(self,stage,point):
        self.stage=stage
        self.car.goal=point.clone()
        self.phase_tick=self.car.w.clock

    @torch.no_grad()
    def new_task(self):
        # Select task complexity by uncertainty and difficulty, without using the action answer.
        weight=(self.curriculum+1).rsqrt()+.32*(1-self.mastery)
        hops=1+int(torch.multinomial(weight,1,generator=self.g))
        self.hops=hops
        self.d=batch(1,self.g,'any',hops)
        self.order=self.d['order'][0].tolist()
        self.objects=self.d['objects'][0].tolist()
        self.goaltruth=int(self.d['ptr'][0])
        self.need=int(self.d['locks'][0,self.goaltruth,:3].argmax())
        self.demand=float(self.d['locks'][0,self.goaltruth,3])
        self.anchor=int(self.d['anchor'][0])
        self.sent=self.net.speak(self.d['order'],.08,True)[0].argmax(1).tolist()
        self.message_counts[tuple(self.sent)]=self.message_counts.get(tuple(self.sent),0)+1
        self.started=self.car.w.clock
        self.override=False
        self.calibrate()
        self.dispatch()
    def calibrate(self,replace=False):
        # Controller gets noisy probe responses only. No capability label enters decision making.
        if replace or self.episodes%5==0 or not hasattr(self,'capacity'):
            self.capacity=.56+.74*torch.rand(1,3,generator=self.g)
            self.instrument+=1
        effort=.45+.5*torch.rand(1,3,4,generator=self.g)
        result=effort*self.capacity[:,:,None]+.018*(torch.rand(1,3,4,generator=self.g)-.5)
        self.traces=torch.cat((effort,result),-1)
    def refresh_body(self):
        if self.stage=='result':return
        self.calibrate(True)
        self.override=True
        self.dispatch()
    def scramble(self):
        if self.stage=='result':return
        self.broken=not self.broken
        self.override=True
        self.dispatch()
    @torch.no_grad()
    def dispatch(self):
        # No task ID, scout target, true capability, or correct tool supplied to listener.
        self.heard=list(self.sent)
        if self.broken:self.heard[0]=(self.heard[0]+1)%4
        msg=hot(torch.tensor(self.heard)[None],4)
        a,p=self.net.listen(self.d['obj'],self.d['adj'],msg)
        self.selected=int(p.argmax(1))
        cap,score,ok=self.net.decide(get(self.d['locks'],p.argmax(1)),self.d['tools'],self.traces)
        self.estimate=cap[0].clone()
        self.action=int(score.argmax(1))
        self.ask=bool(self.action%2)
        tool=self.action//2
        ident=int(self.d['ids'][0,tool])
        self.kind=ident//3
        self.grade=ident%3
        self.scale=float(self.d['tools'][0,tool,3])
        self.expect=float(self.estimate[self.kind])*self.scale+.56*self.ask
        self.picked=False
        self.opened=False
        self.feedback=''
        self.to('fetch',RACKS[self.kind])

    def finalize(self,win,reason):
        self.feedback=reason
        self.stage='result'
        self.phase_tick=self.car.w.clock
        self.episodes+=1
        self.success+=int(win)
        self.calls+=int(self.ask)
        self.assisted+=int(win and self.ask)
        self.won=win
        optimal=win and self.action==self.optimum()
        self.optimal+=int(optimal)
        self.curriculum[self.hops-1]+=1
        self.mastery[self.hops-1]=.85*self.mastery[self.hops-1]+.15*win
        self.journal=(self.journal+[dict(id=self.episodes,tick=self.phase_tick,duration=self.phase_tick-self.started,
            target=self.goaltruth,selected=self.selected,role=self.kind,need=self.need,ask=self.ask,
            altered=self.override or self.broken,hops=self.hops,success=win,optimal=optimal,reason=reason)])[-256:]
        self.past=(self.past+[self.sent])[-8:]

    def optimum(self):
        # Diagnostic computed after the decision; tool efficacy depends on the live actuator.
        tools=self.d['tools'][0]
        price=tools[:,3].repeat_interleave(2)+.94*(torch.arange(18)%2)
        valid=(tools[:,self.need]>.5).repeat_interleave(2)
        valid&=(tools[:,3]*self.capacity[0,self.need]).repeat_interleave(2)+.56*(torch.arange(18)%2)>=self.demand
        return int(price.masked_fill(~valid,9).argmin())

    def tick(self):
        w=self.car.w
        if self.stage=='result' and w.clock-self.phase_tick>=7:
            self.new_task()
        # Supporter acts on the request bit and the receiver's chosen site, never on the answer.
        destination=SITES[self.selected] if self.ask and self.stage in ('fetch','unlock') else DOCK
        delta=destination-w.square
        w.speed=delta/delta.norm().clamp_min(1)*1.22
        self.car.tick()
        if self.stage=='result':return
        if w.clock-self.phase_tick>74:
            self.finalize(False,'超过本阶段时限')
            return
        if float((w.p-self.car.goal).norm())>2.25:return
        if self.stage=='fetch':
            self.picked=True
            self.to('unlock',SITES[self.selected])
        elif self.stage=='unlock':
            if self.ask and float((w.square-SITES[self.selected]).norm())>2.1:return
            lock=self.d['locks'][0,self.selected]
            actual=float(self.capacity[0,self.kind])*self.scale+.56*self.ask
            if not self.picked or self.kind!=int(lock[:3].argmax()):
                self.finalize(False,'工具与机关不匹配')
            elif actual<float(lock[3]):
                self.finalize(False,'实际出力不足')
            else:
                self.opened=True
                self.to('carry',DOCK)
        elif self.stage=='carry':
            ok=self.opened and self.selected==self.goaltruth
            self.finalize(ok,'正确交付' if ok else '交付的物体不符合任务')

def train(folder=ROOT4,n=96):
    file=folder/'seed.pt'
    if file.exists():raise FileExistsError('Seed already exists')
    b=Bench(folder)
    while b.episodes<n:
        b.tick()
        if b.stage=='result' and b.phase_tick==b.car.w.clock and b.episodes%24==0:
            print(b.episodes,b.success,b.calls,b.car.w.clock,flush=True)
    b.new_task()
    b.save(file)
    import json
    result=dict(start=b.start_tick,end=b.car.w.clock,online_updates=b.car.student.updates-b.start_updates,
        episodes=b.episodes,deliveries=b.success,optimal=b.optimal,requests=b.calls,assisted=b.assisted,
        messages=len(b.message_counts),calibrations=b.instrument,log=b.journal)
    (folder/'live.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':train()
