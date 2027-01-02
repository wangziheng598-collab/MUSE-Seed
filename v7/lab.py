"""Continual multi-device experiment stream with replayable local state."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from machines import family
from matcher import load, torch
from representation import Reference
from research import Library, Researcher, prepare

BUDGET = 96


class Lab:
    def __init__(self, path=None):
        torch.set_num_threads(1)
        self.path = path
        self.net = load()
        self.round = 1
        self.library = Library()
        self.stress = False
        events = []
        if path and path.exists():
            data = json.loads(path.read_text(encoding='utf8'))
            if data.get('version') != 7:
                raise ValueError('Expected v7 session data')
            self.round, self.stress = data['round'], data['stress']
            self.library = Library(data['before'])
            events = data['events']
        self.start()
        for event in events:
            i, s = self.agent.propose()
            if (i, s) != (event['device'], event['state']):
                raise ValueError('Replay mismatch. Preserve your snapshot and check the installed weights.')
            self.agent.observe(event['observed'])

    def start(self):
        seed = (18100 if self.stress else 17100) + self.round-1
        src, self.targets = family(seed, 14 if self.round % 2 else 18, self.stress)
        self.before = self.library.records.copy()
        self.sources = [Reference(d.scene, d.values) for d in src]
        prepared = prepare(self.net, self.sources, [d.scene for d in self.targets])
        self.agent = Researcher(prepared, seed, library=self.library)

    def change(self, stress=None):
        self.round += 1
        self.stress = self.round % 3 == 0 if stress is None else stress
        self.start()
        self.save()

    def step(self):
        if len(self.agent.log) >= BUDGET:
            self.change()
        i, x = self.agent.propose()
        event = self.agent.observe(self.targets[i].read(x))
        if len(self.agent.log) % 16 == 0:
            self.save()
        return event

    def evaluate(self):
        # Only the observer sees the final score. It is never available as a query.
        if len(self.agent.log) != BUDGET:
            return None
        n = sum(len(d.values) for d in self.targets)
        correct = sum(x == y for t, d in zip(self.agent.theories, self.targets)
                      for x, y in zip(t.predictions(), d.values))
        return (correct-BUDGET)/(n-BUDGET)

    def save(self):
        if self.path:
            data = dict(version=7, round=self.round, stress=self.stress,
                        before=self.before, events=self.agent.log)
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
            os.replace(tmp, self.path)
