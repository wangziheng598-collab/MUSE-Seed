"""Repeat embodied evaluation on two fresh task streams and one corrupted channel."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from arena import Bench,ROOT4

def test(seed,noise=False):
    b=Bench(seed=seed)
    if noise:b.scramble()
    while b.episodes<48:b.tick()
    reasons={}
    for row in b.journal:
        key=row['reason']
        reasons[key]=reasons.get(key,0)+1
    r=dict(seed=seed,scramble_first=noise,n=b.episodes,success=b.success,assists=b.assisted,reasons=reasons)
    print(r,flush=True)
    return r

if __name__=='__main__':
    r=[test(8801),test(603),test(8801,True)]
    (ROOT4/'replicas.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
