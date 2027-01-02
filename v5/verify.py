"""Regression checks for the diagnostic controller, persistence and v4 handoff."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from workshop import Session, KEYS, measure, repair, torch
from design import Diagnosis


def compare(left, right):
    assert left.phase == right.phase and left.random.getstate() == right.random.getstate()
    assert left.bench.hidden == right.bench.hidden and left.bench.cycle == right.bench.cycle
    assert left.diag.history == right.diag.history and torch.equal(left.diag.p, right.diag.p)
    assert left.bench.car.w.clock == right.bench.car.w.clock
    assert torch.equal(left.bench.car.w.p, right.bench.car.w.p)
    assert (left.round,left.solved,left.completed) == (right.round,right.solved,right.completed)


def check(path):
    s = Session(path)
    for h in s.design.hypotheses:
        p = repair(h)
        assert sorted(p) == list(KEYS) and not measure(p, h)
        if not measure(KEYS, h):
            assert p == KEYS
    bad = Diagnosis(s.design)
    bad.update(0, 0)
    bad.update(0, 1)
    assert bad.inconsistent and bad.result() is None

    s.step()
    s.change_noise()
    assert not s.diag.history and s.budget == 18
    for _ in range(4):
        s.step()
    s.save()
    resumed = Session(path)
    for _ in range(5):
        compare(s, resumed)
        s.step()
        resumed.step()
    compare(s, resumed)

    s = Session()
    s.file = path
    s.bench.hidden = (0, 7)
    for _ in range(9):
        if s.phase != 'probe':
            break
        s.step()
    assert s.phase == 'execute' and s.bench.cycle != KEYS
    s.step()
    s.save()
    resumed = Session(path)
    for _ in range(240):
        compare(s, resumed)
        s.step()
        resumed.step()
        if s.round == 2:
            break
    compare(s, resumed)
    assert s.round == 2 and s.solved == 1 and s.completed == 1
    print('OK: 211 reorderings, contradictory readings, noisy resume, delivery and next round')


if __name__ == '__main__':
    with TemporaryDirectory() as folder:
        check(Path(folder) / 'world.pt')
