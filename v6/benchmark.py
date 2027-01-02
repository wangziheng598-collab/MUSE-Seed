"""Exhaustive external scoring, held-out mechanisms, transfer and unannounced changes."""
import json
import random
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from concepts import Library, project
from scientist import Scientist
from surveyor import ROOT, SIZE, WIDTH, load, torch
from world import Box, device, stream_box


def run(agent, box, count):
    for _ in range(count):
        agent.observe(box.read(agent.propose()))


def score(agent, box):
    # Prediction depends only on projected coordinates. Expand it over all 4096 inputs.
    dots = set(agent.support) | set(box.wiring)
    axes = sorted(dots)
    predicted = {}
    errors = 0
    for j in range(1 << len(axes)):
        x = sum(((j >> i) & 1) << a for i, a in enumerate(axes))
        key = x & sum(1 << a for a in agent.support)
        if key not in predicted:
            predicted[key] = agent.predict(x)
        errors += int(predicted[key] != box.read(x))
    return 1-errors/(1 << len(axes))


def passive(box, seed, budget):
    # A strong passive control. Find a smallest sufficient subset on random data,
    # then interpolate unseen rows by nearest Hamming distance.
    rows = [(x, box.read(x)) for x in random.Random(seed).sample(range(SIZE), budget)]
    diffs = sorted({a ^ b for a, ya in rows for b, yb in rows if ya != yb},
                   key=int.bit_count)
    mask = next(m for m in sorted(range(SIZE), key=int.bit_count) if all(m & d for d in diffs))
    s = Scientist(None)
    s.support = [j for j in range(WIDTH) if mask >> j & 1]
    s.table = {project(x, s.support): y for x, y in rows}
    return score(s, box)


def measure(net, box, seed, trace=False, pilot=False):
    s = Scientist(net, seed, pilot=pilot)
    run(s, box, 36)
    early = len(s.support)
    run(s, box, 60)
    for j, x, y in s.certificates:
        assert (x ^ y) == 1 << j and box.read(x) != box.read(y)
    acc = score(s, box)
    result = dict(found36=early, all36=early == 6, exact96=acc == 1,
                  accuracy96=acc, complete96=bool(s.model), causes96=len(s.support))
    if trace:
        s.early_log = s.log.copy()
    return result, s


def summary(rows):
    return {k: (sum(r[k] for r in rows) if isinstance(rows[0][k], bool)
                else round(mean(r[k] for r in rows), 5)) for k in rows[0]}


def benchmark(net, count, output, pilot=False):
    results = {}
    for flat in (False, True):
        ranked, unranked, baseline, transfer, cold = [], [], [], [], []
        name = 'unstructured' if flat else 'composed'
        for i in range(count):
            split = 0 if pilot else 50000
            seed = 1921 + split + i + 1000*int(flat)
            box = device(seed, 911+split+i, flat)
            r, s = measure(net, box, seed, output and i == 0 and not flat and not pilot, pilot)
            ranked.append(r)
            unranked.append(measure(None, box, seed, pilot=pilot)[0])
            baseline.append(passive(box, seed, 96))
            new = device(seed, 9011+split+i, flat)
            for memory, group in [(Library(s.library.records.copy()), transfer), (Library(), cold)]:
                a = Scientist(net, seed+7919, memory, pilot=pilot)
                run(a, new, 48)
                acc = score(a, new)
                group.append(dict(accuracy48=acc, exact48=acc == 1, matched48=bool(a.matches)))
            if not pilot:
                run(s, box, 96)
                r['exact192'] = score(s, box) == 1
                if hasattr(s, 'early_log'):
                    example = dict(history=s.early_log+s.log[-96:], concepts=s.library.records,
                                   expression=s.hypothesis(), model=s.model,
                                   certificates=s.certificates, result=r)
                    (ROOT/'example.json').write_text(json.dumps(example, indent=2))
        results[name] = dict(n=count, active=summary(ranked), no_net=summary(unranked),
                             passive96=round(mean(baseline), 5), passive_exact96=baseline.count(1.),
                             rewire=summary(transfer), cold=summary(cold))
        print(name, results[name], flush=True)
    return results


def continual(net, seed=800, stages=9, period=192, pilot=False):
    s = Scientist(net, seed, pilot=pilot)
    events = []
    for i in range(stages):
        box = stream_box(i, seed)
        detected = None
        for t in range(1, period+1):
            e = s.observe(box.read(s.propose()))
            if e['drift'] and detected is None:
                detected = t
        events.append(dict(stage=i+1, delay=detected, accuracy=score(s, box),
                           concepts=len(s.library.records), rule=s.hypothesis()))
    return dict(period=period, detections=s.drifts, exact=sum(r['accuracy']==1 for r in events),
                stages=events)


def stress(net):
    streams = []
    for seed in (800, 1337, 1994, 2048, 2500):
        stats = continual(net, seed=seed, stages=30)
        streams.append(dict(seed=seed, detected=stats['detections'], exact=stats['exact'],
                            delays=[e['delay'] for e in stats['stages'][1:]]))
    # A rare exception defeats high average accuracy as a measure of discovery.
    rare, extended = [], []
    for seed in range(64):
        box = Box(1 << 63, random.Random(seed).sample(range(WIDTH), 6))
        s = Scientist(net, 9000+seed)
        run(s, box, 192)
        rare.append(score(s, box))
        run(s, box, 192)
        extended.append(score(s, box))
    return dict(streams=streams, rare=dict(worlds=len(rare), exact192=rare.count(1.),
                                           accuracy192=mean(rare), exact384=extended.count(1.)))


if __name__ == '__main__':
    torch.set_num_threads(1)
    net = load()
    save = '--report' in sys.argv
    pilot = '--pilot' in sys.argv
    results = benchmark(net, 64 if '--quick' not in sys.argv else 8, save, pilot)
    results['stream'] = continual(net, pilot=pilot)
    print(results['stream'])
    if not pilot and '--quick' not in sys.argv:
        results['stress'] = stress(net)
        print(results['stress'])
    if save:
        (ROOT/('pilot.json' if pilot else 'report.json')).write_text(json.dumps(results, indent=2))
