"""Regression checks independent from a user's live session."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import Lab
from matcher import ROOT, torch
from research import Researcher, prepare
from timeline import trace


def verify_alphabet(lab):
    for t in lab.agent.theories:
        a = t.alphabet
        assert len(a.codes) == len(set(a.codes))
        assert len(a.roles) == 8*len(a.codes)
        for s, r in enumerate(a.roles):
            assert a.read_code(s) == a.codes[r]
            assert [a.roles[x] for x in a.scene.edges[s]] == a.graph[r]
            assert t.states[r, a.scene.marks[s]] == s
        assert len(set(t.states.values())) == len(a.roles)


def check_stream(file):
    lab = Lab(file)
    verify_alphabet(lab)
    for _ in range(96):
        i, s = lab.agent.propose()
        assert lab.agent.propose() == (i, s)
        event = lab.step()
        assert event['device'] == i and event['state'] == s
        assert event['observed'] == lab.targets[i].values[s]
    assert len({(e['device'], e['state']) for e in lab.agent.log}) == 96
    expected = json.loads((ROOT/'example.json').read_text())
    assert json.loads(json.dumps(lab.agent.log)) == expected['history']
    assert abs(lab.evaluate()-expected['scores']['unseen96']) < 1e-6
    assert lab.library.records
    lab.change(True)
    assert lab.before and all(t.memory for t in lab.agent.theories)
    # Equal initial observations, same weights and seed, with and without previous concepts.
    empty = Researcher(prepare(lab.net, lab.sources, [d.scene for d in lab.targets]), seed=18101)
    for _ in range(43):
        lab.step()
        i, x = empty.propose()
        empty.observe(lab.targets[i].read(x))
    assert lab.agent.log != empty.log
    lab.agent.propose()
    lab.save()
    recovered = Lab(file)
    for _ in range(90):
        assert lab.step() == recovered.step()
    assert lab.library.records == recovered.library.records
    assert lab.round == recovered.round == 3
    for t in lab.agent.theories:
        for c, shift in t.shifts.items():
            assert t.shift(c) == shift
        for (r,c), y in t.facts.items():
            assert t.predict(r,c) == y


def check_replay():
    page = (ROOT/'replay.html').read_text(encoding='utf8')
    data = json.loads(page.split('const run=', 1)[1].split(';', 1)[0])
    assert data == trace()
    assert data['frames'][80]['revision'] == [2, 2, 3]
    assert data['frames'][-1]['revisions'] > 0


if __name__ == '__main__':
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        check_stream(Path(folder)/'lab-state.json')
    check_replay()
    print('OK: role codes, observations, old concepts, revisions, replay and continuing after restart')
