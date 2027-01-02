"""Pretrain a causal search heuristic on randomized hidden truth tables."""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from surveyor import WIDTH, Surveyor, features, torch


def sample(b, n, gen, device):
    # Each training world has between two and five inputs wired to a random truth table.
    def draw(high, *shape):
        return torch.randint(high, shape, generator=gen, device=device)
    idx = torch.rand((b, WIDTH), generator=gen, device=device).argsort(-1)[:, :5]
    k = 2 + draw(4, b, 1)
    bits = torch.arange(5, device=device)
    weight = (1 << bits) * (bits < k)
    truth = draw(2, b, 32)
    x = draw(2, b, n, WIDTH)
    code = (x.gather(2, idx[:, None].expand(-1, n, -1)) * weight[:, None]).sum(2)
    y = truth.gather(1, code)
    # Labels come from exhaustive paired interventions, including irrelevant wired inputs.
    keys = torch.arange(32, device=device)[None, None] & ((1 << k[:, :, None]) - 1)
    table = truth[:, None, :].expand(-1, 5, -1)
    changes = table.gather(2, keys ^ weight[:, :, None]) != truth.gather(1, keys[:, 0])[:, None]
    influence = changes.float().mean(-1)
    target = torch.zeros(b, WIDTH, device=device).scatter_(1, idx, influence)
    return features(x, y), target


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


def main(folder, steps):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'surveyor.pt').exists():
        raise FileExistsError('Choose a new output directory')
    gpu = torch.cuda.is_available()
    device = 'cuda' if gpu else 'cpu'
    bf = gpu and torch.cuda.is_bf16_supported()
    gen = torch.Generator(device=device).manual_seed(601)
    torch.set_num_threads(4)

    def init():
        torch.manual_seed(602)
        net = Surveyor().to(device)
        return net, torch.optim.AdamW(net.parameters(), lr=.002, fused=gpu)

    def step(b, n):
        a, t = sample(b, n, gen, device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf):
            pred = net(a)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(pred, t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        return loss.detach()

    net, opt = init()
    bench = []
    if gpu:
        for batch in (512, 1024, 2048, 4096, 8192, 12288):
            if batch * 245000 > torch.cuda.mem_get_info()[0] * .70:
                break
            torch.cuda.reset_peak_memory_stats()
            for _ in range(3):
                step(batch, 32)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(12):
                step(batch, 32)
            torch.cuda.synchronize()
            rate = batch * 12 / (time.perf_counter() - t0)
            bench.append(dict(batch=batch, worlds_per_sec=round(rate),
                              peak_mib=torch.cuda.max_memory_allocated() // 2**20))
            print(bench[-1], flush=True)
        torch.cuda.empty_cache()
    b = max(bench, key=lambda row: row['worlds_per_sec'])['batch'] if bench else 128
    net, opt = init()
    gen.manual_seed(603)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00004)
    trace, readings = [], []
    stop = threading.Event()
    if gpu:
        threading.Thread(target=monitor, args=(stop, readings), daemon=True).start()
    start = time.perf_counter()
    lengths = (12, 16, 24, 32)
    for i in range(steps):
        if readings and readings[-1][2] >= 84:
            time.sleep(1.5)
        loss = step(b, lengths[i % 4])
        sched.step()
        if (i+1) % 250 == 0 or i+1 == steps:
            trace.append([i+1, float(loss), round(time.perf_counter() - start, 2)])
            print(trace[-1], flush=True)
    stop.set()
    seconds = time.perf_counter() - start
    torch.save(net.cpu().state_dict(), folder/'surveyor.pt')
    meta = dict(device=torch.cuda.get_device_name() if gpu else 'cpu', torch_version=str(torch.__version__),
                parameters=sum(p.numel() for p in net.parameters()), bf16=bf, bench=bench, batch=b,
                steps=steps, worlds=b*steps, observations=b*sum(lengths[i%4] for i in range(steps)),
                seconds=seconds, trace_step_loss_seconds=trace, gpu_util_memory_mib_temp_watts=readings)
    (folder/'train.json').write_text(json.dumps(meta, indent=2))
    print('Training completed', b * steps, 'worlds', seconds, 'seconds')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--steps', type=int, default=5000)
    args = parser.parse_args()
    main(args.folder, args.steps)
