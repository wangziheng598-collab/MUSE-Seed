"""Replayable desktop trace with an external, withheld-state scoring stream."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import Lab, BUDGET
from matcher import ROOT


def trace():
    lab = Lab()
    lab.change(True)
    frames = []
    for step in range(1, BUDGET+1):
        e = lab.step()
        theories = lab.agent.theories
        t = theories[e['device']]
        # Scores are computed after each decision for display only.
        correct = sum(y == p for u, d in zip(theories, lab.targets)
                      for y, p in zip(d.values, u.predictions()))
        size = sum(len(d.values) for d in lab.targets)
        frames.append(dict(e, code=t.alphabet.codes[e['role']],
                           unseen=round((correct-step)/(size-step), 5),
                           budget=[len(u.facts) for u in theories],
                           offsets=[t.shifts.get(c) for c in range(8)],
                           revisions=sum(len(u.revisions) for u in theories)))
    devices = [dict(words=[''.join('XYZ'[a] for a in word) or '•' for word in u.alphabet.words],
                    buttons=''.join('XYZ'[a] for a in u.match['buttons']),
                    source=u.match['source']+1) for u in lab.agent.theories]
    return json.loads(json.dumps(dict(devices=devices, frames=frames)))


if __name__ == '__main__':
    page = ROOT/'replay.html'
    html = page.read_text(encoding='utf8')
    data = json.dumps(trace(), ensure_ascii=False, separators=(',', ':'))
    start = html.index('const run=')+len('const run=')
    page.write_text(html[:start]+data+html[html.index(';', start):], encoding='utf8')
