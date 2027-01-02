"""A persistent experiment stream. Only this outer loop can read the device."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from concepts import Library
from scientist import Scientist
from surveyor import load, torch
from world import stream_box

PERIOD = 192


class Lab:
    def __init__(self, path=None):
        torch.set_num_threads(1)
        self.path = path
        self.agent = Scientist(load(), seed=800)
        self.index = self.elapsed = 0
        self.automatic = True
        if path and path.exists():
            data = json.loads(path.read_text(encoding='utf8'))
            if data.get('version') != 6:
                raise ValueError('Unsupported v6 snapshot')
            self.index, self.elapsed, self.automatic = data['world']
            a = self.agent
            a.library = Library(data['library'])
            version, state, gaussian = data['random']
            a.rng.setstate((version, tuple(state), gaussian))
            for name, value in data['state'].items():
                if name not in vars(a) and name != 'intervention':
                    raise ValueError('Unexpected state entry')
                if name in ('net', 'rng', 'library'):
                    raise ValueError('Invalid state entry')
                if name in ('table', 'obs', 'matches'):
                    value = {int(k): v for k, v in value.items()}
                setattr(a, name, value)
        self.box = stream_box(self.index)

    def save(self):
        if not self.path:
            return
        a = self.agent
        state = {k: v for k, v in vars(a).items() if k not in ('net', 'library', 'rng')}
        data = dict(version=6, world=[self.index, self.elapsed, self.automatic],
                    library=a.library.records, state=state, random=a.rng.getstate())
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
        os.replace(tmp, self.path)

    def replace(self):
        self.index += 1
        self.elapsed = 0
        self.box = stream_box(self.index)

    def step(self):
        if self.automatic and self.elapsed >= PERIOD:
            self.replace()
        x = self.agent.propose()
        event = self.agent.observe(self.box.read(x))
        self.elapsed += 1
        if event['drift'] or self.agent.clock % 32 == 0:
            self.save()
        return event
