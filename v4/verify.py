import sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from arena import *
def same(a,b):
    if torch.is_tensor(a):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:same(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    else:assert a==b
def test():
    a=Bench(source=ROOT4/'seed.pt')
    assert a.episodes==96 and a.success>70
    for _ in range(9):a.tick()
    with tempfile.TemporaryDirectory(dir=ROOT4) as f:
        snapshot=Path(f)/'checkpoint.pt'
        a.save(snapshot)
        b=Bench(source=snapshot)
        for _ in range(114):
            a.tick()
            b.tick()
        same(a.encode(),b.encode())
    print('Exact 114-step resume verified')
    if b.stage=='result':b.new_task()
    expected=(b.selected,b.action)
    b.scramble()
    assert b.selected!=expected[0]
    b.scramble()
    assert (b.selected,b.action)==expected
    old=b.capacity.clone()
    b.refresh_body()
    assert not torch.equal(old,b.capacity)
    assert (b.capacity[0]-b.estimate).abs().mean()<.10
    print('Message intervention and recalibration passed')
    # A missing tool cannot open a mechanism, even standing directly at its location.
    b.to('unlock',SITES[b.selected])
    b.picked=False
    b.car.w.p=b.car.goal.clone()
    b.car.w.v.zero_()
    b.car.w.square=b.car.goal.clone()
    b.tick()
    assert b.stage=='result' and not b.won and not b.opened
    print('No-tool negative control passed')
if __name__=='__main__':test()
