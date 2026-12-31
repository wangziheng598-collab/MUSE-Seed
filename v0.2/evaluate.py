"""Held-out tests. All estimators get only past/current image measurements."""
import sys, argparse, json, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from motion import Tracker
from vision import D,ROOT,Eye,load,rng,world,R,MID,LO,HI
import torch

def models(folder):
    return load(Eye().to(D,memory_format=torch.channels_last),folder/'eye.pt'),load(Tracker().to(D),folder/'tracker.pt')

def baselines(obs):
    """Last observation and two-observation velocity plus known elastic walls."""
    t=torch.arange(obs.shape[1],device=D)[None,:,None]
    ok=obs[...,2]>.72
    idx=torch.where(ok,t,-1).cummax(1).values
    before=torch.cat([idx[:,:1]*0-1,idx[:,:-1]],1)
    prev=before.gather(1,idx.clamp_min(0))
    def at(i):
        return obs[...,:2].gather(1,i.clamp_min(0)[...,None].expand(-1,-1,-1,2))*R+MID
    last=at(idx)
    velocity=(last-at(prev))/(idx-prev).clamp_min(1)[...,None]
    def extrapolate(dt):
        raw=last+velocity*(t-idx+dt)[...,None]
        return HI-(((raw-LO)%(4*R))-2*R).abs()
    return last,extrapolate,ok.int().cumsum(1)

@torch.inference_mode()
def check(eye,tracker):
    img,_,_=world(6,18,rng(645))
    x=eye.sense(img)
    full=tracker(x)[0]
    h=None
    for i in range(18):
        step,h=tracker(eye.sense(img[:,i:i+1]),h)
        torch.testing.assert_close(step,full[:,i:i+1],rtol=.001,atol=.002)
    return True

@torch.inference_mode()
def evaluate(eye,tracker,g,options,batches):
    data={}
    def add(key,values,mask):
        data.setdefault(key,[]).append((values.flatten(),mask.flatten()))
    def measure(key,p,q,mask):
        add(key,(p-q).norm(dim=-1),mask)
    for _ in range(batches):
        b,t=96,32
        img,p,v,hidden=world(b,t+4,g,detail=True,**options)
        obs=eye.sense(img[:,:t])
        pred=tracker(obs)[0]
        current=pred[:,:,:,0]
        vis=v[:,:t]>.95
        hidden=hidden[:,:t]
        seen=obs[...,2]>.72
        position=obs[...,:2]*R+MID
        offsets=(position-p[:,:t]).norm(dim=-1)
        add('detect_within_1px_rate',((offsets<=1)&seen).float(),vis)
        add('false_visible_rate',seen.float(),hidden)
        last,wall,count=baselines(obs)
        warm=(torch.arange(t,device=D)[None,:,None]>=6)
        ready=warm&(count>=3)
        for case,mask in [('visible',vis&ready),('hidden',hidden&ready)]:
            measure(case,current,p[:,:t],mask)
            measure(case+'_hold',last,p[:,:t],mask)
            measure(case+'_physics',wall(0),p[:,:t],mask)
        measure('hidden_all_after_warmup',current,p[:,:t],warm&hidden)
        add('hidden_coverage_rate',ready.float(),warm&hidden)
        for k,j in [(1,1),(4,2)]:
            target=p[:,k:k+t]
            measure('future'+str(k),pred[:,:,:,j],target,ready)
            measure('future'+str(k)+'_hold',last,target,ready)
            measure('future'+str(k)+'_physics',wall(k),target,ready)
        # Same black frames for every scene; swap histories to probe causal memory.
        blind=obs[:,:14].clone()
        blind[:,10:]=0
        y=tracker(blind)[0][:,13,:,0]
        mask=ready[:,9]&vis[:,9]
        measure('blackout4',y,p[:,13],mask)
        measure('blackout4_swapped',y.roll(1,0),p[:,13],mask)
        measure('blackout4_hold',last[:,9],p[:,13],mask)
    out={}
    for k,pairs in data.items():
        val,mask=map(torch.cat,zip(*pairs))
        x=val[mask]
        if x.numel()==0: continue
        out[k]={'n':x.numel(),'mean':round(x.mean().item(),5)}
        if not k.endswith('_rate'):
            out[k].update(p90=round(torch.quantile(x,.90).item(),5),within2=round((x<=2).float().mean().item(),5))
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='weights')
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    folder=ROOT/args.out
    eye,tracker=models(folder)
    result=dict(device=D,torch=str(torch.__version__),streaming_matches=check(eye,tracker),
        params={key:sum(x.numel() for x in net.parameters()) for key,net in [('eye',eye),('tracker',tracker)]},
        sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.glob('*.pt')})
    print(result)
    for i,(name,options,nb) in enumerate([('standard',{},32),('wide',dict(width=15),16),('fast',dict(speed=1.65),16)]):
        r=evaluate(eye,tracker,rng(91234+i),options,nb)
        result[name]=dict(scenes=96*nb,**r)
        print(name,{k:v['mean'] for k,v in r.items()})
    if args.save:
        (folder/'metrics.json').write_text(json.dumps(result,indent=2))
    else:
        ref=json.loads((folder/'metrics.json').read_text())
        if result['sha256']!=ref['sha256']: raise RuntimeError('Weights changed')
        if result['device']==ref['device']:
            for case in ('standard','wide','fast'):
                for key in ('hidden','future4','blackout4'):
                    assert abs(result[case][key]['mean']-ref[case][key]['mean'])<.02,(case,key)
        print('Checks passed.')
if __name__=='__main__':main()
