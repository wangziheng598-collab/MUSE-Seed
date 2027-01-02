"""Train the response model on lengths 2 to 4. Keep longer programs for evaluation."""
import sys, json, time, subprocess, threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse import *
from torch.nn.functional import binary_cross_entropy_with_logits

def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'response.pt').exists():raise FileExistsError('Use a fresh output directory')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    mixed=device=='cuda' and torch.cuda.is_bf16_supported()
    gen=torch.Generator(device=device).manual_seed(509)
    def init():
        torch.manual_seed(830)
        model=Response().to(device)
        return model,torch.optim.AdamW(model.parameters(),lr=.002,fused=device=='cuda')
    model,opt=init()
    def update(n,length):
        x=torch.randint(5,(n,length),generator=gen,device=device)
        y=simulate(x).float()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device,dtype=torch.bfloat16,enabled=mixed):
            loss=binary_cross_entropy_with_logits(model(x),y)
        loss.backward()
        opt.step()
        return float(loss.detach()) if device=='cpu' else loss.detach()
    bench=[]
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    if device=='cuda':
        for n in [2048,8192,16384,32768,65536,98304]:
            if n*40000>torch.cuda.mem_get_info()[0]*.68:break
            torch.cuda.reset_peak_memory_stats()
            for _ in range(3):update(n,4)
            sync()
            t=time.perf_counter()
            for _ in range(12):update(n,4)
            sync()
            bench.append(dict(n=n,per_sec=int(n*12/(time.perf_counter()-t)),
                              peak_mib=int(torch.cuda.max_memory_allocated()/2**20)))
            print(bench[-1],flush=True)
        torch.cuda.empty_cache()
    n=max(bench,key=lambda row:row['per_sec'])['n'] if bench else 512
    model,opt=init()
    gen.manual_seed(413)
    steps=900
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    print('Selected',n,flush=True)
    stop=threading.Event()
    temperature=[]
    start=time.perf_counter()
    def monitor():
        while not stop.wait(1.5):
            try:
                s=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits'],text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).splitlines()[0]
                temperature.append([float(v) for v in s.split(',')])
            except (OSError,ValueError,subprocess.CalledProcessError):break
    if device=='cuda':threading.Thread(target=monitor,daemon=True).start()
    trace=[]
    for i in range(steps):
        if temperature and temperature[-1][2]>=84:time.sleep(1)
        loss=update(n,2+i%3)
        schedule.step()
        if (i+1)%150==0:
            trace.append([i+1,float(loss)])
            print(trace[-1],flush=True)
    sync()
    stop.set()
    seconds=time.perf_counter()-start
    torch.save(model.cpu().state_dict(),folder/'response.pt')
    meta=dict(bench=bench,device=torch.cuda.get_device_name() if device=='cuda' else device,
              bfloat16=mixed,parameters=sum(x.numel() for x in model.parameters()),batch=n,steps=steps,
              examples=n*steps,unique_possible=775,seconds=seconds,trace=trace,
              samples_gpu_util_memory_mib_temp_power=temperature)
    (folder/'train.json').write_text(json.dumps(meta,indent=2))
    print('Seconds',seconds)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
