"""Independent held-out, intervention, and self-calibration evaluations."""
from pathlib import Path
import sys,json,csv,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from team import *

def evaluate_case(team,d,mode):
    msg=team.speak(d['order'],.08,True)
    obs=d['obs']
    if mode=='wrong_message':msg=msg.roll(1,0)
    if mode=='no_message':msg=msg*0
    if mode=='no_operator':msg[:,2:]=0
    if mode=='swapped_slots':msg[:,[0,1]]=msg[:,[1,0]]
    if mode=='wrong_body':obs=obs.roll(1,0)
    if mode=='average_body':
        obs=obs.clone()
        obs[:,:,4:]=obs[:,:,:4]*.93
    a,p=team.listen(d['obj'],d['adj'],msg)
    lock=get(d['locks'],p.argmax(1))
    cap,s,feasible=team.decide(lock,d['tools'],obs)
    if mode=='no_partner':s[:,1::2]=-1e6
    action=s.argmax(1)
    if mode=='wrong_tool':action=(action+2)%18
    correct=p.argmax(1)==d['ptr']
    valid=get(d['valid'],action)&correct
    if mode=='no_tools':valid=torch.zeros_like(valid)
    # Average accuracy includes both failures and over-spending.
    optimal=(action==d['best'])&valid
    forced=~d['valid'][:,::2].any(1)
    return torch.stack([correct.float().mean(),valid.float().mean(),optimal.float().mean(),
       (cap-d['cap']).abs().mean(),(action%2).float().mean(),forced.float().mean(),
       (valid&forced).float().sum()/forced.float().sum().clamp_min(1),
       ((feasible>0)==d['valid']).float().mean(),(a.argmax(1)==d['anchor']).float().mean()])

def experiment(folder,n=16,device='cpu'):
    team=load(folder).to(device)
    keys='target execute optimal self_mae ask need_help assisted_success feasible_accuracy anchor'.split()
    results={}
    with torch.no_grad():
        for index,(name,split,hops) in enumerate([('familiar','train',1),('new','held',1),('double','held',2),('triple','held',3)]):
            g=torch.Generator(device=device).manual_seed(74470+index)
            modes=['normal']
            if name=='new':modes+='no_message wrong_message no_operator swapped_slots wrong_body average_body no_partner wrong_tool no_tools'.split()
            output={k:[] for k in modes}
            for i in range(n):
                d=batch(1024,g,split,hops)
                for mode in modes:output[mode].append(evaluate_case(team,d,mode))
            results[name]={m:dict(zip(keys,torch.stack(x).mean(0).tolist())) for m,x in output.items()}
            print(name,{k:round(v['execute'],4) for k,v in results[name].items()},flush=True)
        results['lexicon']=team.lexicon(.08).argmax(2).tolist()
        results['n_per_case']=n*1024
        results['hash']=hashlib.sha256((folder/'team.pt').read_bytes()).hexdigest()
    return results

if __name__=='__main__':
    folder=HOME
    if '--report' in sys.argv:
        r=experiment(folder,32,'cuda' if torch.cuda.is_available() else 'cpu')
        rows=torch.tensor([[float(n) for n in row] for row in csv.reader((folder/'gpu.csv').read_text().splitlines())])
        r.update(gpu_avg=rows.mean(0).tolist(),gpu_max=rows.max(0).values.tolist())
        (folder/'report.json').write_text(json.dumps(r,indent=2))
    else:
        ref=json.loads((folder/'report.json').read_text())
        r=experiment(folder,3)
        assert ref['hash']==r['hash']
        for case in ['familiar','new','double','triple']:
            assert abs(ref[case]['normal']['execute']-r[case]['normal']['execute'])<.04
        print('Weights and benchmark checks passed')
