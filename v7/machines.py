"""External simulator. Only Scene and a one-state readout cross the learner boundary."""
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Scene:
    edges: tuple
    lights: tuple
    marks: tuple


@dataclass
class Device:
    scene: Scene
    values: list
    roles: list
    source: int
    buttons: list

    def read(self, state):
        return self.values[state]


def separable(edges, lights):
    """Generate observable reference systems. This test is never passed to the learner."""
    p = lights
    for _ in edges:
        signatures = [(p[i],) + tuple(p[j] for j in row) for i, row in enumerate(edges)]
        kinds = sorted(set(signatures))
        if len(kinds) == len(edges):
            return True
        if len(kinds) == len(set(p)):
            return False
        p = [kinds.index(t) for t in signatures]
    return False


def render(rng, graph, lights, values, source, buttons):
    # The alias reached after an action is unrelated to its public mark.
    replicas = len(values[0])
    order = [(r, c) for r in range(len(graph)) for c in range(replicas)]
    rng.shuffle(order)
    indices = {pair: i for i, pair in enumerate(order)}
    edges = tuple(tuple(indices[graph[r][a], rng.randrange(replicas)] for a in buttons)
                  for r, _ in order)
    scene = Scene(edges, tuple(lights[r] for r, _ in order), tuple(c for _, c in order))
    return Device(scene, [values[r][c] for r, c in order], [r for r, _ in order], source, buttons)


def family(seed, n=14, stress=False, hard=False):
    rng = random.Random(seed)
    templates, sources, devices = [], [], []
    for i in range(3):
        while True:
            graph = [[rng.randrange(n) for _ in range(3)] for _ in range(n)]
            lights = [rng.randrange(2) for _ in range(n)]
            if separable(graph, lights):
                break
        status = [rng.randrange(4) for _ in range(n)]
        templates.append((graph, lights, status))
        sources.append(render(rng, graph, lights, [[v]*2 for v in status], i, [0, 1, 2]))
    rates = (.30, .36, .42, .48) if hard else (0., .08, .18, .27)
    for kind, rate in enumerate(rates):
        origin = rng.randrange(3)
        ref, lights, status = templates[origin]
        while True:
            graph = [[rng.randrange(n) if rng.random() < rate else t for t in row] for row in ref]
            if separable(graph, lights):
                break
        buttons = rng.sample(range(3), 3)
        # A related graph does not guarantee an identical readout mechanism.
        base = [(v+rng.randrange(1, 4)) % 4 if rng.random() < (0., .05, .20, .60)[kind] else v
                for v in status]
        offsets = [0]*8
        if kind in (1, 2):
            for c in rng.sample(range(1, 8), rng.randrange(2, 7)):
                offsets[c] = rng.randrange(1, 4)
        values = [[(v+d) % 4 for d in offsets] for v in base]
        if stress:
            for row in values:
                for c in rng.sample(range(1, 8), 2):
                    row[c] = (row[c]+rng.randrange(1, 4)) % 4
        devices.append(render(rng, graph, lights, values, origin, buttons))
    rng.shuffle(devices)
    return sources, devices
