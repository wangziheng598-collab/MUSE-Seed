"""Enumerate legal experiments, then use the learned response table to split hypotheses."""
import sys, json
from pathlib import Path
from itertools import combinations
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from pulse import ROOT, PAIRS, programs, load, encode


class Designer:
    def __init__(self, max_faults=2):
        self.hypotheses=[()] + [(i,) for i in range(20)]
        if max_faults==2:
            self.hypotheses+=list(combinations(range(20),2))
        self.programs=programs(6)
        self.x=encode(self.programs)
        # The neural surrogate only knows single faults. Combine by an explicit OR prior.
        model=load()
        with torch.no_grad():
            self.logits=torch.cat([model(x) for x in self.x.split(512)])
            single=self.logits>0
        mask=torch.tensor([[float(i in h) for i in range(20)] for h in self.hypotheses])
        self.table=((single.float() @ mask.T)>0).float()

    def fixed(self,budget):
        # Greedy non-adaptive control: separate as many indistinguishable pairs as possible.
        n=len(self.hypotheses)
        same=torch.ones(n,n)
        tests=[]
        for _ in range(budget):
            score=((self.table@same)*(1-self.table)).sum(1)
            if tests:score[tests]=-1
            k=int(score.argmax())
            tests.append(k)
            bit=self.table[k]
            same*=bit[:,None]==bit[None,:]
        return tests

    def choose(self,belief):
        # A binary test with mass nearest 1/2 maximizes its expected information gain
        # under symmetric independent readout errors with a common flip probability.
        mass=self.table@belief
        return int((mass-.5).abs().argmin())

    def protocol(self):
        # No simulator labels or hardware observations are used to create this tree.
        def build(ids):
            if len(ids)==1:
                return dict(faults=[PAIRS[k] for k in self.hypotheses[ids[0]]])
            votes=self.table[:,ids].sum(1)
            q=int((votes-len(ids)*.5).abs().argmin())
            yes,no=[],[]
            for i,bit in zip(ids,self.table[q,ids].tolist()):
                (yes if bit else no).append(i)
            if not yes or not no:raise ValueError('Some hypotheses are indistinguishable')
            return dict(test=self.programs[q],normal=build(no),drop=build(yes))
        return build(list(range(len(self.hypotheses))))


class Diagnosis:
    def __init__(self,designer,flip=0.):
        if not 0<=flip<.5:raise ValueError('Expected a symmetric error rate under .5')
        self.design=designer
        self.flip=flip
        n=len(designer.hypotheses)
        self.p=torch.full((n,),1/n,dtype=torch.float64)
        self.history=[]
        self.inconsistent=False
    def next(self):
        return self.design.choose(self.p.float())
    def update(self,q,reading):
        if reading not in (0,1):raise ValueError('Expected a binary reading')
        before=int((self.p>0).sum())
        consistent=self.design.table[q].eq(reading)
        weight=torch.where(consistent,1-self.flip,self.flip)
        post=self.p*weight
        self.history.append((q,reading,before,int((post>0).sum())))
        if not post.sum():
            self.inconsistent=True
            return
        self.p=post/post.sum()
    def result(self):
        if self.inconsistent or self.p.max()<.99:return None
        return self.design.hypotheses[int(self.p.argmax())]


if __name__=='__main__':
    (ROOT/'protocol.json').write_text(json.dumps(Designer().protocol(),indent=2))
