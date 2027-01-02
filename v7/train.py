"""Train graph analogy on paired transition observations with known simulator relabeling."""
import argparse
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matcher import Matcher, ACTIONS


def sample(b, n, gen, device, damage):
    def draw(*shape):
        return torch.rand(shape, device=device, generator=gen)
    def graph():
        return torch.randint(n, (b, n, ACTIONS), device=device, generator=gen)
    first = graph()
    signal = draw(b, n) < .5
    perm = draw(b, n).argsort(1)
    changed = draw(b, n, ACTIONS) < damage*draw(b, 1, 1)
    damaged = torch.where(changed, graph(), first)
    rows = torch.arange(b, device=device)[:, None]
    second = perm.argsort(1)[rows[:, :, None], damaged[rows, perm]]
    return second, first, signal[rows, perm], signal, perm


def monitor(stop, readings):
    while not stop.wait(1.5):
        try:
            s = subprocess.check_output(['nvidia-smi', '--id=0',
                '--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw',
                '--format=csv,noheader,nounits'], text=True, timeout=4,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            readings.append([float(t) for t in s.strip().split(',')])
        except (OSError, ValueError, subprocess.SubprocessError):
            break


def main(folder, steps, pilot):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'matcher.pt').exists():
        raise FileExistsError('Choose a new output directory')
    gpu = torch.cuda.is_available()
    device = 'cuda' if gpu else 'cpu'
    bf = gpu and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    graph_mode = gpu and not pilot
    gen = None if graph_mode else torch.Generator(device=device).manual_seed(702)
    damage = .25 if pilot else .48
    width = 128 if pilot else 256
    rate = torch.tensor(.0015, device=device) if graph_mode else .0015

    def init():
        torch.manual_seed(701)
        model = Matcher(width).to(device)
        return model, torch.optim.AdamW(model.parameters(), lr=rate, fused=gpu, capturable=graph_mode)

    def step(b, n):
        a, ref, x, y, label = sample(b, n, gen, device, damage)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf):
            scores = net(a, ref, x, y)
            loss = F.cross_entropy(scores.flatten(0, 1), label.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        return loss.detach(), (scores.detach().argmax(2) == label).float().mean()

    net, opt = init()
    bench = []
    if gpu:
        free = torch.cuda.mem_get_info()[0]
        for batch in ((64, 128, 256, 512, 1024, 1536) if pilot else (512, 1024, 1536, 2048)):
            if batch*(3500000 if pilot else 2250000) > (torch.cuda.mem_get_info()[0] if pilot else free)*.72:
                break
            torch.cuda.reset_peak_memory_stats()
            for _ in range(3):
                step(batch, 12)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                step(batch, 12)
            torch.cuda.synchronize()
            bench.append(dict(batch=batch, pairs_per_sec=round(10*batch/(time.perf_counter()-t0)),
                              peak_mib=torch.cuda.max_memory_allocated()//2**20))
            print(bench[-1], flush=True)
        torch.cuda.empty_cache()
    b = max(bench, key=lambda r:r['pairs_per_sec'])['batch'] if bench else 32
    net, opt = init()
    if graph_mode:
        torch.cuda.manual_seed(704)
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(5):
                step(b, 12)
        torch.cuda.current_stream().wait_stream(warm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            loss, acc = step(b, 12)
    else:
        gen.manual_seed(703)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00003)
    trace, readings = [], []
    stop = threading.Event()
    if gpu:
        threading.Thread(target=monitor, args=(stop, readings), daemon=True).start()
    start = time.perf_counter()
    lengths = (8, 10, 12) if pilot else (12,)
    for i in range(steps):
        if readings and readings[-1][2] >= 84:
            time.sleep(2)
        if graph_mode:
            if i % 25 == 0:
                rate.fill_(.00003+.00147*(1+math.cos(math.pi*i/steps))*.5)
            graph.replay()
        else:
            loss, acc = step(b, lengths[i % len(lengths)])
            sched.step()
        if (i+1) % 300 == 0 or i+1 == steps:
            trace.append([i+1, float(loss), float(acc), round(time.perf_counter()-start, 2)])
            print(trace[-1], flush=True)
            if not torch.isfinite(loss):
                raise ArithmeticError('Non-finite loss')
    stop.set()
    seconds = time.perf_counter()-start
    torch.save(net.cpu().state_dict(), folder/'matcher.pt')
    meta = dict(device=torch.cuda.get_device_name() if gpu else 'cpu', torch_version=str(torch.__version__),
                parameters=sum(p.numel() for p in net.parameters()), bf16=bf, bench=bench, batch=b,
                damage=damage, cuda_graph=graph_mode, warmup_updates=5 if graph_mode else 0,
                steps=steps, pairs=b*steps, labels=b*sum(lengths[i%len(lengths)] for i in range(steps)),
                seconds=seconds, trace_step_loss_accuracy_seconds=trace, gpu_util_memory_mib_temp_watts=readings)
    (folder/'train.json').write_text(json.dumps(meta, indent=2))
    print('Training completed', b*steps, 'graph pairs', seconds, 'seconds')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    main(args.folder, args.steps, args.pilot)
