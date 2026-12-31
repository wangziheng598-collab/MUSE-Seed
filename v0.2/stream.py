"""Small streaming API for downstream experiments and offline replay export."""
import sys, json, base64
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from evaluate import models
from vision import D,ROOT,world,rng

class Stream:
    """Use one Stream per batch. Reset between unrelated scenes."""
    def __init__(self,folder=ROOT/'weights'):
        self.eye,self.tracker=models(folder)
        self.reset()

    def reset(self):
        self.h=None
        self.seen=None

    @torch.inference_mode()
    def step(self,frame):
        if frame.ndim!=3 or frame.shape[1:]!=(32,32):
            raise ValueError('Expected float images [batch,32,32] in [0,1]')
        x=self.eye.sense(frame.to(device=D,dtype=torch.float32)[:,None])
        y,self.h=self.tracker(x,self.h)
        confidence=x[:,0,:,2]
        valid=(confidence>.72).int()
        self.seen=valid if self.seen is None else self.seen+valid
        # Slot 0 is circle, slot 1 square. Embedding includes both axis states.
        return dict(xy=y[:,0,:,0],next1=y[:,0,:,1],next4=y[:,0,:,2],confidence=confidence,
            ready=self.seen>=3,embedding=self.h[0].reshape(len(frame),2,192))

@torch.inference_mode()
def export():
    s=Stream()
    cases=[]
    for i,opts in enumerate([dict(width=10),dict(width=15),dict(width=9,speed=1.65)]):
        s.reset()
        # Select demonstration clips using separate seeds, not benchmark scenes.
        img,p,visibility,hidden=world(96,52,rng(7211+i),detail=True,**opts)
        steps=[s.step(frame) for frame in img[:,:48].unbind(1)]
        xy,forecast,ready=[torch.stack([a[k] for a in steps],1) for k in ('xy','next4','ready')]
        mask=hidden[:,:48]&ready
        mask[:,:10]=False
        mask[:,40:]=False
        err=(xy-p[:,:48]).norm(dim=-1)
        score=err.masked_fill(~mask,-1).amax((1,2))
        if i==0:
            mask=mask & (visibility[:,:48].flip(2)>.95)
            score=err.masked_fill(~mask,-1).amax((1,2))
            score=(score-.5).abs().neg().masked_fill(mask.sum((1,2))<3,-100)
        j=score.argmax().item()
        frame=err[j].masked_fill(~mask[j],-1).amax(1).argmax().item()
        assert mask[j,frame].any()
        def clean(x):return (x[j]*1000).round().div(1000).tolist()
        cases.append(dict(index=j,frame=frame,images=base64.b64encode(
            (img[j,:48]*255).round().byte().cpu().numpy().tobytes()).decode(),
            truth=clean(p),hidden=hidden[j].tolist(),xy=clean(xy),future=clean(forecast),
            ready=ready[j].tolist()))
        print(i,j,frame,err[j,frame].tolist())
    html=(ROOT/'template.txt').read_text(encoding='utf-8-sig')
    (ROOT/'replay.html').write_text(html.replace('__CASES__',json.dumps(cases)),encoding='utf-8')
if __name__=='__main__':export()

