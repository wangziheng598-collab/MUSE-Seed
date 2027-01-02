"""Fixed-budget external evaluation. The research agenda cannot read scoring labels."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from machines import family
from matcher import ROOT, load, torch
from representation import Reference
from research import Researcher, prepare


def assemble(seed, n, stress=False, hard=False):
    sources, targets = family(seed, n, stress, hard)
    refs = [Reference(d.scene, d.values) for d in sources]
    return sources, refs, targets


def structural(prepared, sources, refs, targets):
    matches, both, roles, size, lengths = 0, 0, 0, 0, []
    for (alphabet, match), device in zip(prepared, targets):
        key = match['source']
        matches += key == device.source
        both += key == device.source and match['buttons'] == device.buttons
        for i, m in enumerate(match['mapping']):
            state = refs[key].alphabet.members[m][0]
            answer = device.roles[alphabet.members[i][0]]
            roles += key == device.source and sources[key].roles[state] == answer
            size += 1
        lengths.append(len(alphabet.words))
    return dict(source=matches/4, source_and_actions=both/4, correspondence=roles/size,
                tests=mean(lengths))


def perform(agent, targets):
    i, state = agent.propose()
    return agent.observe(targets[i].read(state))


def accuracy(agent, targets):
    y = [int(a == b) for t, d in zip(agent.theories, targets)
         for a, b in zip(t.predictions(), d.values)]
    return mean(y)


def run(prepared, targets, seed, mode, trace=False):
    agent = Researcher(prepared, seed=seed, mode=mode)
    result = {}
    for step in range(97):
        if step in (0, 16, 32, 48, 64, 96):
            result[str(step)] = accuracy(agent, targets)
            size = sum(len(t.values) for t in targets)
            if step in (48, 96):
                # All queries are distinct, and observed states replay their exact values.
                result['unseen'+str(step)] = (size*result[str(step)]-step)/(size-step)
        if step < 96:
            perform(agent, targets)
    result['discoveries'] = sum(bool(t.programs) for t in agent.theories)
    result['outliers'] = sum(len(t.exceptions) for t in agent.theories)
    result['revisions'] = sum(len(t.revisions) for t in agent.theories)
    if trace:
        details = [dict(words=a.words, codes=a.codes, match=m, shifts=t.shifts,
                        concepts=t.programs, rejected=sorted(t.rejected))
                   for (a, m), t in zip(prepared, agent.theories)]
        record = dict(seed=seed, devices=details, concepts=agent.library.records,
                      history=agent.log, scores=result)
        (ROOT/'example.json').write_text(json.dumps(record, indent=2))
    return result


def aggregate(rows):
    return {k:round(mean(r[k] for r in rows), 6) for k in rows[0]}


def compare(nets, start, count, stress=False, trace=False, selection=False):
    rows = defaultdict(list)
    for i in range(count):
        seed = start + i
        n = 14 if i % 2 == 0 else 18
        sources, refs, targets = assemble(seed, n, stress, hard=selection)
        for name, net in nets.items():
            prepared = prepare(net, refs, [d.scene for d in targets])
            rows[name+'_alignment'].append(structural(prepared, sources, refs, targets))
            if selection:
                continue
            modes = ['active', 'cycle', 'random', 'rigid', 'cold', 'weak_audit'] if name == 'main' else ['active']
            for mode in modes:
                label = mode if name == 'main' else name
                rows[label].append(run(prepared, targets, seed, mode,
                    trace=trace and label=='active' and i == 0))
    summary = {label:aggregate(data) for label,data in rows.items()}
    if not selection:
        for mode in ('cycle', 'random'):
            delta = [round(a['48']-b['48'], 7) for a,b in zip(rows['active'], rows[mode])]
            summary['paired_vs_'+mode] = dict(win=sum(v > 0 for v in delta),
                                               tie=delta.count(0), loss=sum(v < 0 for v in delta))
        summary['total_revisions'] = sum(r['revisions'] for r in rows['active'])
    return dict(first_seed=start, sets=count, targets=4*count, summary=summary)


def main():
    torch.set_num_threads(1)
    net = load()
    save = '--report' in sys.argv
    if '--quick' in sys.argv and save:
        raise SystemExit('A quick run cannot replace the full report.')
    count = 4 if '--quick' in sys.argv else 48
    nets = {'main':net, 'pilot':load(ROOT/'pilot/matcher.pt'), 'local':None}
    results = dict(selection=compare(nets, 7000, 16, selection=True))
    print('selection', results['selection'], flush=True)
    results['standard'] = compare({'main':net,'local':None}, 17100, count, trace=save)
    print('standard', results['standard'], flush=True)
    results['stress'] = compare({'main':net}, 18100, count//2, stress=True)
    print('stress', results['stress'], flush=True)
    if save:
        (ROOT/'report.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
