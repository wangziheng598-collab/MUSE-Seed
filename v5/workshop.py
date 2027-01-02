"""Non-destructive v4 integration. A five-command priming cycle precedes tool use."""
from pathlib import Path
import sys,os,itertools,json,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from design import Designer, Diagnosis
from pulse import ROOT, PAIRS, KEYS, measure, torch
from reader import tree, diagnose
V4=ROOT.parent/'v4'
sys.path.insert(0,str(V4))
from arena import Bench

def label(h):
    if h is None:return '尚未确定'
    return ' + '.join(PAIRS[i] for i in h) if h else '正常'

def repair(h, original=KEYS):
    """Every pulse is required once. Prefer the fewest changed positions."""
    choices=(''.join(p) for p in itertools.permutations(original))
    valid=(p for p in choices if not measure(p,h))
    return min(valid,key=lambda p:sum(a!=b for a,b in zip(p,original)))

class Workshop(Bench):
    def tick(self):
        # Affect the actual force only at contact. Restore calibration immediately.
        old=self.capacity
        if self.stage=='unlock' and measure(self.cycle,self.hidden):
            self.capacity=old*.40
        try:super().tick()
        finally:self.capacity=old

class Session:
    def __init__(self,file=None,seed=101):
        self.design=Designer()
        self.random=random.Random(seed)
        self.file=file
        if file and file.exists():
            snapshot=torch.load(file,map_location='cpu',weights_only=True)
            self.bench=Workshop(source=file)
            q=snapshot['lab']
            self.random.setstate(q['rng'])
            self.round,self.solved,self.completed,self.phase,self.noise=q['values']
            self.diag=Diagnosis(self.design,self.noise)
            for index,value in q['readings']:self.diag.update(index,value)
            self.start=q['start']
        else:
            self.bench=Workshop(source=V4/'seed.pt')
            self.round=self.solved=self.completed=0
            self.noise=0.
            self.new()
    def save(self):
        if self.file is None:return
        snapshot=self.bench.encode()
        snapshot['lab']=dict(rng=self.random.getstate(),start=self.start,
            values=[self.round,self.solved,self.completed,self.phase,self.noise],
            readings=[row[:2] for row in self.diag.history])
        tmp=self.file.with_suffix('.tmp')
        torch.save(snapshot,tmp)
        os.replace(tmp,self.file)
    def new(self):
        b=self.bench
        if b.stage=='result':b.new_task()
        self.round+=1
        b.hidden=self.random.choice(self.design.hypotheses)
        b.cycle=KEYS
        self.start=b.car.w.clock
        self.diag=Diagnosis(self.design,self.noise)
        self.phase='probe'
    def step(self):
        b=self.bench
        if self.phase=='probe':
            q=self.diag.next()
            bit=measure(self.design.programs[q],b.hidden)
            self.diag.update(q,bit ^ int(self.random.random()<self.noise))
            h=self.diag.result()
            if h is not None:
                self.solved+=int(h==b.hidden)
                b.cycle=repair(h)
                self.phase='execute'
            elif len(self.diag.history)>=self.budget:
                self.phase='uncertain'
        elif self.phase=='execute':
            b.tick()
            if b.stage=='result':
                self.completed+=int(b.won)
                self.phase='result'
        else:self.new()
    @property
    def budget(self):return 18 if self.noise else 9
    def change_noise(self):
        # Changing the sensor mode only restarts the diagnostic experiment.
        if self.phase!='probe':return
        self.noise=0. if self.noise else .05
        self.diag=Diagnosis(self.design,self.noise)

def paired_replay():
    """Replay from identical v4 states before contact, without modifying v4 on disk."""
    import copy
    b=Workshop(source=V4/'seed.pt')
    d=Designer()
    protocol=tree()
    rows=[]
    for h in d.hypotheses:
        # Advance a clean controller to the instant it is ready to attempt unlocking.
        b.hidden=()
        b.cycle=KEYS
        if b.stage=='result':b.new_task()
        while b.stage not in ('unlock','result'):b.tick()
        keys,_=diagnose(protocol,lambda p:measure(p,h))
        fix=repair(tuple(PAIRS.index(k) for k in keys))
        before=copy.deepcopy(b)
        before.hidden=h
        b.hidden=h
        b.cycle=fix
        for sim in (before,b):
            while sim.stage!='result':sim.tick()
        rows.append(dict(hidden=label(h),route=fix,original=before.won,reordered=b.won,
                        base_loses_force=bool(measure(KEYS,h)),fixed_loses_force=bool(measure(fix,h)),
                        original_feedback=before.feedback,reordered_feedback=b.feedback))
    return dict(tasks=len(rows),original=sum(x['original'] for x in rows),
        reordered=sum(x['reordered'] for x in rows),affected=sum(x['base_loses_force'] for x in rows),
        uncorrected=sum(x['fixed_loses_force'] for x in rows),rows=rows)

if __name__=='__main__':
    r=paired_replay()
    print({k:v for k,v in r.items() if k!='rows'})
    (ROOT/'delivery.json').write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf8')
