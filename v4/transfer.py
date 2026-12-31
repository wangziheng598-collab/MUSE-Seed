"""Transfer to a larger board, keeping the same relations and changing object counts."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from team import *

@torch.no_grad()
def test(net,n=8):
    g=torch.Generator().manual_seed(9501)
    results=[]
    for _ in range(n):
        b=512
        d=batch(b,g,'held',3)
        idx=torch.arange(b)
        # 36 slots. The reference is unique; other colors/shapes may repeat.
        other=torch.randint(1,16,(b,36),generator=g)
        anchor=torch.randint(36,(b,),generator=g)
        other[idx,anchor]=0
        order=d['order']
        codes=(other+(order[:,0]*4+order[:,1])[:,None])%16
        o=torch.cat([hot(codes//4,4),hot(codes%4,4)],-1)
        adj=adjacency(6,'cpu')
        target=anchor
        for op in order[:,2:].T:target=adj[target,op]
        msg=net.speak(order,.08,True)
        _,p=net.listen(o,adj,msg)
        sel=p.argmax(1)
        # Put the original target's mechanism on the new target, keep other sites independent.
        obstacles=torch.cat([hot(torch.randint(3,(b,36),generator=g),3),.23+.86*torch.rand(b,36,1,generator=g)],-1)
        obstacles[idx,target]=get(d['locks'],d['ptr'])
        _,decision,_=net.decide(get(obstacles,sel),d['tools'],d['obs'])
        action=decision.argmax(1)
        # Permute slot order without changing adjacency or intrinsic tool features.
        perm=torch.rand(b,9,generator=g).argsort(1)
        tools=d['tools'][idx[:,None],perm]
        _,decision2,_=net.decide(get(obstacles,sel),tools,d['obs'])
        j=decision2.argmax(1)
        raw=perm[idx,j//2]*2+j%2
        results.append(torch.stack([sel==target,(sel==target)&get(d['valid'],action),
                                    (sel==target)&(action==d['best']),raw==action],1))
    return torch.cat(results).float().mean(0).tolist()
if __name__=='__main__':
    r=dict(zip(['target','execute','optimal','tool_permutation_consistency'],test(load(),32)))
    r['n']=16384
    print(r)
    (HOME/'transfer.json').write_text(json.dumps(r,indent=2))
