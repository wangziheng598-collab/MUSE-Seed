"""Observation-only learner. It has no import of the simulator or its rule generator."""
import random

from concepts import Library, expand, pack, project
from surveyor import WIDTH, SIZE, rank

LABELS = 'ABCDEFGHIJKL'
WARMUP = 24


def indices(mask):
    return [i for i in range(WIDTH) if mask >> i & 1]


class Scientist:
    def __init__(self, net, seed=101, library=None, pilot=False):
        self.net = net
        self.pilot = pilot
        self.rng = random.Random(seed)
        self.library = library if library is not None else Library()
        self.clock = self.drifts = self.refutations = 0
        self.log = []
        self.reset()

    def reset(self):
        self.obs = {}
        self.support = []
        self.certificates = []
        self.scores = [0.5]*WIDTH
        self.model = None
        self.matches = {}
        self.table = {}
        self.conflict = None
        self.audits = 0
        self.watch = []
        self.archive_size = len(self.library.records)
        self.pending = None
        self.phase = 'survey'
        self.deck = self.rng.sample(range(SIZE), WARMUP)

    def hypothesis(self):
        if self.model:
            name, args = self.model
            return self.library.expression(name, [LABELS[i] for i in args])
        if self.matches:
            name, p = next(iter(self.matches.values()))
            return name+'('+','.join(LABELS[self.support[i]] for i in p)+') ?'
        return 'f(' + ','.join(LABELS[i] for i in self.support) + ')'

    def predict(self, x):
        if self.model:
            name, order = self.model
            return self.library.call(name, [(x >> j) & 1 for j in order])
        z = project(x, self.support)
        if z in self.table:
            return self.table[z]
        if self.matches:
            return int(2*sum((v >> z) & 1 for v in self.matches) > len(self.matches))
        if not self.table:
            return 0
        nearest = min(self.table, key=lambda i: (z ^ i).bit_count())
        return self.table[nearest]

    def infer(self):
        # A pair with different outputs at the same projection refutes sufficiency.
        while True:
            buckets = {}
            for x, y in self.obs.items():
                buckets.setdefault(project(x, self.support), [[], []])[y].append(x)
            self.table = {z: int(len(b) > len(a)) for z, (a, b) in buckets.items()}
            pairs = [(x, y) for a, b in buckets.values() for x in a for y in b]
            if not pairs:
                break
            def priority(pair):
                mask = pair[0] ^ pair[1]
                return (mask.bit_count(), -max(self.scores[j] for j in indices(mask)))
            x, y = min(pairs, key=priority)
            self.matches = {}
            self.model = None
            self.audits = 0
            if (x ^ y).bit_count() > 1:
                self.conflict = x, y
                if not self.pilot:
                    self.intervention = self.choose_intervention(pairs, (x ^ y).bit_count())
                self.phase = 'isolate'
                return
            j = (x ^ y).bit_length()-1
            self.certificates.append((j, x, y))
            self.support.append(j)
            self.refutations += 1
        self.conflict = None
        k = len(self.support)
        if len(self.table) == 1 << k:
            if not self.model:
                bits = pack(self.table[i] for i in range(1 << k))
                name, order = self.library.learn(k, bits)
                self.model = (name, [self.support[i] for i in order])
                if not self.watch:
                    self.watch = list(self.obs)
                self.matches = {}
            self.phase = 'audit'
            return
        self.phase = 'fill'
        if k <= 6:
            mask = sum(1 << z for z in self.table)
            wanted = sum(y << z for z, y in self.table.items())
            self.matches = {v: info for v, info in self.library.candidates(k).items()
                            if v & mask == wanted}

    def choose_intervention(self, pairs, distance):
        # Share a query between as many adjacent controlled comparisons as possible.
        # Under either answer every chosen point shortens a minimum conflict.
        choices = {}
        for a, b in pairs:
            if (a ^ b).bit_count() != distance:
                continue
            for j in indices(a ^ b):
                for x in (a ^ (1 << j), b ^ (1 << j)):
                    choices.setdefault(x, (a, b))
        unknown = [j for j in range(WIDTH) if j not in self.support]
        def utility(x):
            evidence = [0., 0.]
            for j in unknown:
                neighbor = x ^ (1 << j)
                if neighbor in self.obs:
                    evidence[self.obs[neighbor]] += .15 + self.scores[j]
            return min(evidence) + .5*sum(evidence)
        best = max(choices, key=utility)
        self.conflict = choices[best]
        return best

    def propose(self):
        if self.pending is not None:
            return self.pending
        if not self.pilot and not self.watch and len(self.obs) >= 96 and self.clock % 6 == 5:
            x = self.rng.choice(list(self.obs))
        elif self.watch and self.clock % 6 == 5:
            x = self.rng.choice(self.watch)
        elif self.phase == 'survey':
            while self.deck and self.deck[-1] in self.obs:
                self.deck.pop()
            x = self.deck.pop() if self.deck else self.fresh()
        elif self.phase == 'isolate' and not self.pilot:
            x = self.intervention
            assert x not in self.obs
        elif self.phase == 'isolate':
            lo, hi = self.conflict
            diff = indices(lo ^ hi)
            diff.sort(key=lambda i: -self.scores[i])
            # First test the most promising switch. If scores are flat, bisect.
            take = 1 if self.scores[diff[0]] > 1.6*self.scores[diff[-1]] else len(diff)//2
            x = lo ^ sum(1 << i for i in diff[:take])
            # Minimal-distance opposing pairs have no observed interior point.
            assert x not in self.obs
        elif self.phase == 'fill':
            available = [z for z in range(1 << len(self.support)) if z not in self.table]
            self.rng.shuffle(available)
            if len(self.matches) > 1:
                def margin(i):
                    return abs(2*sum((m >> i) & 1 for m in self.matches)-len(self.matches))
                available.sort(key=margin)
            outside = (SIZE-1) ^ sum(1 << i for i in self.support)
            x = expand(available[0], self.support) | (self.rng.randrange(SIZE) & outside)
        else:
            # Retest a previously observed state to separate drift from missing causes.
            x = self.fresh()
        self.pending = x
        return x

    def fresh(self):
        x = self.rng.randrange(SIZE)
        while len(self.obs) < SIZE and x in self.obs:
            x = (x+1) % SIZE
        return x

    def observe(self, value):
        if self.pending is None or value not in (0, 1):
            raise ValueError('Call propose(), then supply one binary observation')
        x, self.pending = self.pending, None
        self.clock += 1
        before = self.predict(x)
        phase = 'retest' if x in self.obs else self.phase
        previous = self.model
        old = len(self.support)
        drift = x in self.obs and self.obs[x] != value
        if not self.pilot and self.model and before != value:
            # Withdraw a disproved draft and its dependent fragments before re-fitting.
            while len(self.library.records) > self.archive_size:
                self.library.records.popitem()
        if drift:
            self.drifts += 1
            self.reset()
            old = 0
        self.obs[x] = value
        if self.phase == 'survey' and len(self.obs) == WARMUP and self.net is not None:
            self.scores = rank(self.net, list(self.obs.items()))
        if self.phase == 'audit' and before == value:
            self.audits += 1
            if self.audits >= 6:
                self.archive_size = len(self.library.records)
        elif len(self.obs) >= WARMUP:
            self.infer()
        event = dict(t=self.clock, action=phase, x=x, predicted=before, observed=value,
                     evidence=self.certificates[old:], drift=drift,
                     concept=self.hypothesis() if previous != self.model else None)
        self.log.append(event)
        self.log = self.log[-160:]
        return event
