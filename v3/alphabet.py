"""A rule gets a two-part nonlinguistic name. Both dictionaries are learned."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from neural import *

def assign(x,centers):
    return (2*x@centers.T-centers.square().sum(-1)).argmax(-1)
def kmeans(x,k,g):
    centers=x[torch.randperm(len(x),generator=g,device=x.device)[:k]]
    for _ in range(24):
        idx=assign(x,centers)
        weight=F.one_hot(idx,k).float()
        counts=weight.sum(0)[:,None]
        centers=torch.where(counts>0,weight.T@x/counts.clamp_min(1),centers)
    return centers
class Alphabet:
    def __init__(self,coarse,fine):
        self.coarse,self.fine=coarse,fine
    def code(self,x):
        a=assign(x,self.coarse)
        b=(self.fine[a]-x.unsqueeze(-2)).square().sum(-1).argmin(-1)
        return a*16+b
    def fetch(self,k):return self.fine.flatten(0,1)[k]
    @classmethod
    def read(cls,path=HOME):
        return cls(**torch.load(path/'symbols.pt',map_location='cpu',weights_only=True))

@torch.no_grad()
def evaluate(net,ab,device,seed,hold):
    g=torch.Generator(device=device).manual_seed(seed)
    records=[]
    for _ in range(8):
        h,x,y=sample(2048,g,hold)
        z=net.encode(h)
        k=ab.code(z)
        obs=h.clone()
        obs[:,:,6:]=0
        flipped=h.clone()
        flipped[:,:,6:8]=flipped[:,:,6:8].roll(1,0)
        def err(latent):
            return (net.predict(latent,x)[:,:,2:]-y[:,:,2:]).norm(dim=-1).mean(1)
        records.append(torch.stack([err(a) for a in [z,net.encode(obs),net.encode(flipped),
            ab.coarse[k//16],ab.fetch(k),ab.fetch(k.roll(1,0)),z.roll(1,0)]]+[k.float()],-1))
    vals=torch.cat(records)
    keys=['paired','observed_only','bad_pair','parent','leaf','shuffled_leaf','shuffled_context']
    return dict(n=len(vals),effects=len(vals)*8,used=int(vals[:,-1].unique().numel()),
                **dict(zip(keys,vals.mean(0)[:-1].tolist())))

@torch.no_grad()
def build(folder):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=load(folder).to(device)
    g=torch.Generator(device=device).manual_seed(5008)
    z=torch.cat([net.encode(sample(4096,g)[0]) for _ in range(24)])
    coarse=kmeans(z,16,g)
    a=assign(z,coarse)
    fine=torch.stack([kmeans(z[a==j],16,g) for j in range(16)])
    ab=Alphabet(coarse,fine)
    torch.save(dict(coarse=coarse.cpu(),fine=fine.cpu()),folder/'symbols.pt')
    result=dict(train=len(z),standard=evaluate(net,ab,device,22004,False),unseen_shear=evaluate(net,ab,device,22005,True))
    print(result,flush=True)
    (folder/'symbols.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':build(Path(sys.argv[1]) if len(sys.argv)>1 else HOME)
