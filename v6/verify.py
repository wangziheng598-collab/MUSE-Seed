"""Regression checks. No live experiment is opened or modified."""
import json
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from concepts import Library
from lab import Lab
from scientist import Scientist
from surveyor import SIZE, load, torch
from world import device


def check_memory():
    rng = random.Random(735)
    lib = Library()
    for k in range(7):
        for _ in range(4):
            bits = rng.getrandbits(1 << k)
            name, order = lib.learn(k, bits)
            for x in range(1 << k):
                assert lib.call(name, [(x >> i) & 1 for i in order]) == (bits >> x) & 1
    # With arbitrary unannounced wiring and internal structure, check a factored program.
    box = device(800, 24800)
    name, order = lib.learn(6, box.bits)
    assert lib.records[name]['recipe']
    for x in range(SIZE):
        assert lib.call(name, [(x >> box.wiring[i]) & 1 for i in order]) == box.read(x)


def check_session(file):
    live = Lab(file)
    for n in (5, 21, 44, 93, 50, 115, 105):
        live.save()
        restored = Lab(file)
        live.path = None
        restored.path = None
        for _ in range(n):
            assert json.dumps(live.step()) == json.dumps(restored.step())
        assert live.agent.hypothesis() == restored.agent.hypothesis()
        assert live.agent.rng.getstate() == restored.agent.rng.getstate()
        assert live.agent.library.records == restored.agent.library.records
        live.path = file
    assert live.agent.drifts == 2


def check_refutation():
    s = Scientist(load(), seed=101)
    for _ in range(40):
        s.propose()
        s.observe(0)
    assert s.model and not s.support
    for _ in range(200):
        x = s.propose()
        assert x == s.propose()
        s.observe(1)
        if s.drifts:
            break
    assert s.drifts == 1 and len(s.obs) == 1 and s.model is None
    for _ in range(50):
        s.propose()
        s.observe(1)
    assert s.model and all(s.predict(x) == 1 for x in range(SIZE))


def check_example():
    record = json.loads(Path(__file__).with_name('example.json').read_text())
    box = device(51921, 50911)
    lib = Library(record['concepts'])
    name, order = record['model']
    for x in range(SIZE):
        assert lib.call(name, [(x >> j) & 1 for j in order]) == box.read(x)
    assert len(record['history']) == 192
    page = Path(__file__).with_name('replay.html').read_text(encoding='utf8')
    assert json.loads(page.split('const data=', 1)[1].split(';', 1)[0]) == record['history']
    for e in record['history']:
        assert e['observed'] == box.read(e['x'])
    for j, x, y in record['certificates']:
        assert (x ^ y) == 1 << j and box.read(x) == 0 and box.read(y) == 1


if __name__ == '__main__':
    torch.set_num_threads(1)
    check_memory()
    check_refutation()
    check_example()
    with TemporaryDirectory() as folder:
        check_session(Path(folder)/'lab-state.json')
    print('OK: executable concepts, refutation, full example, restart and unannounced changes')
