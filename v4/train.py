import sys,time,json,subprocess,threading,os,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from team import *

def main():
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else HOME
    folder.mkdir(exist_ok=True,parents=True)
    assert not (folder/'team.pt').exists()
    assert torch.cuda.is_bf16_supported()
    g=torch.Generator(device='cuda').manual_seed(32101)
    torch.manual_seed(83219)
    net=Team().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,fused=True)
    print('parameters',sum(p.numel() for p in net.parameters()),flush=True)
    def update(n):
        opt.zero_grad(set_to_none=True)
        d=batch(n,g)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=objective(net,d,temperature)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return loss
    temperature=1.
    bench=[]
    for n in [768,2048,4096,8192,12288,16384]:
        torch.cuda.empty_cache()
        free,total=torch.cuda.mem_get_info()
        if bench and bench[-1]['mib']*n/bench[-1]['batch']>min(5500,free/2**20*.81):break
        torch.cuda.reset_peak_memory_stats()
        try:
            for _ in range(4):update(n)
            torch.cuda.synchronize()
            t=time.perf_counter()
            for _ in range(14):update(n)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            break
        bench.append(dict(batch=n,contexts_sec=round(n*14/(time.perf_counter()-t)),mib=round(torch.cuda.max_memory_allocated()/2**20)))
        print(bench[-1],flush=True)
    fastest=max(b['contexts_sec'] for b in bench)
    n=next(b['batch'] for b in bench if b['contexts_sec']>=fastest*.96)
    steps=max(4000,min(10500,round(37000000/n)))
    print('selected',n,steps,flush=True)
    # Reset weights after tuning, so the benchmark isn't counted as training.
    del net,opt
    torch.cuda.empty_cache()
    torch.manual_seed(621)
    g.manual_seed(621)
    net=Team().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,fused=True)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,.001,steps,pct_start=.07,div_factor=6)
    stop=threading.Event()
    hot=threading.Event()
    def monitor():
        while not stop.wait(2):
            try:
                row=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits'],text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).splitlines()[0]
                with (folder/'gpu.csv').open('a') as f:print(round(time.perf_counter()-start,1),row,sep=',',file=f)
                if int(row.split(',')[2])>=85:hot.set()
                else:hot.clear()
            except Exception:pass
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    threading.Thread(target=monitor,daemon=True).start()
    best=1e5
    rows=[]
    for i in range(1,steps+1):
        if hot.is_set():time.sleep(1.)
        temperature=max(.08,1-i/(steps*.44))
        loss=update(n)
        sch.step()
        if i==1 or i%400==0 or i==steps:
            with torch.no_grad():
                d=batch(4096,torch.Generator(device='cuda').manual_seed(9927),'train')
                msg=net.speak(d['order'],.08,True)
                _,p,cap,s,_=net(d,msg)
                error=float(1-((p.argmax(1)==d['ptr'])&(s.argmax(1)==d['best'])).float().mean())
                language=net.lexicon(.08).argmax(2).tolist()
            rec=dict(step=i,loss=float(loss.detach()),lexicon=language,valid_error=error,seconds=round(time.perf_counter()-start,2))
            if not math.isfinite(error):raise ValueError(rec)
            print(rec,flush=True)
            rows.append(rec)
            if error<best:
                torch.save(net.state_dict(),folder/'partial.pt')
                (folder/'partial.pt').replace(folder/'team.pt')
                best=error
            (folder/'training.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(),batch=n,steps=steps,benchmark=bench,
                contexts=i*n,params=sum(p.numel() for p in net.parameters()),peak_mib=torch.cuda.max_memory_allocated()/2**20,log=rows),indent=2))
    stop.set()
if __name__=='__main__':main()

