"""State-only research agenda. No simulator import or latent labels."""
import random
import sys
from collections import Counter
from pathlib import Path

from representation import Alphabet, align

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'v6'))
from concepts import Library, pack


class Theory:
    def __init__(self, scene, match, alphabet, library, revise, skeptical):
        self.scene, self.match, self.alphabet = scene, match, alphabet
        self.library = library
        self.revise = revise
        self.skeptical = skeptical and revise
        self.n = len(alphabet.members)
        self.states = {(r, scene.marks[i]): i for i, r in enumerate(alphabet.roles)}
        self.anchor = {}
        self.shifts = {0: 0}
        self.facts = {}
        self.exceptions = []
        self.revisions = []
        self.programs = []
        self.rejected = set()
        self.origin = match['prior']
        self.memory = list(library.candidates(3))

    def shift(self, c):
        if self.programs:
            args = [(c >> i) & 1 for i in range(3)]
            return sum(self.library.call(name, [args[i] for i in order]) << bit
                       for bit, (name, order) in enumerate(self.programs))
        return self.shifts.get(c, 0)

    def predict(self, r, c):
        if (r, c) in self.facts:
            return self.facts[r, c]
        base = self.anchor.get(r, self.origin[r])
        return (base + self.shift(c)) % 4

    def predictions(self):
        return [self.predict(r, self.scene.marks[i]) for i, r in enumerate(self.alphabet.roles)]

    def questions(self):
        # Scores approximate the number of predictions a measurement might repair.
        # Base-rate estimates shrink towards structural mismatch on sparse evidence.
        out = []
        fit = self.match['fit']
        prior = min(.75, .035+1.7*(1-fit))
        role_risk = (len(self.rejected)+4*prior)/(4+len(self.anchor))
        for r in range(self.n):
            if r in self.anchor:
                continue
            uncertainty = (1-self.match['confidence'][r])*.5 + (1-self.match['agreement'][r])*.18
            gain = 8*min(.95, max(.045, role_risk+uncertainty))
            if not self.anchor and self.revise:
                # The first anchor opens a family of context tests. Include option value.
                gain += self.n*.24
            if self.skeptical and len(self.anchor) == 1 and any(self.shifts.values()):
                gain += 1.4
            out.append((gain, 'analogy', r, 0))
        if not self.anchor:
            return out
        ref = next(iter(self.anchor))
        if self.revise:
            context_risk = (.55+sum(bool(x) for x in self.shifts.values()))/(1.6+len(self.shifts))
            surviving = [[m for m in self.memory if all(
                ((m >> j) & 1) == ((d >> bit) & 1) for j, d in self.shifts.items())]
                for bit in range(2)]
            for c in range(1, 8):
                if c not in self.shifts:
                    # Prefer a context which distinguishes competing older concepts.
                    novelty = 0.
                    for pool in surviving:
                        if pool:
                            p = sum((m >> c) & 1 for m in pool)/len(pool)
                            novelty += p*(1-p)
                    out.append((self.n*context_risk*(1+novelty), 'split', ref, c))
        # Actively attack generalized predictions at a different role.
        # Retest a surprising effect on another role before relying on it broadly.
        for c in range(1, 8):
            if self.revise and c not in self.shifts:
                continue
            checked = sum((r, c) in self.facts for r in self.anchor)
            candidates = [r for r in self.anchor if (r, c) not in self.facts]
            if candidates:
                risk = (.036+sum(e[1] == c for e in self.exceptions))/(1+checked)
                r = min(candidates, key=lambda i: self.match['agreement'][i])
                gain = risk*len(candidates)
                if self.skeptical:
                    votes = Counter((y-self.anchor[j]) % 4 for (j, mark), y in self.facts.items() if mark == c)
                    top = sorted(votes.values(), reverse=True)
                    if checked == 1 and self.shifts[c]:
                        gain = max(gain, .102*(self.n-1))
                    elif len(top) > 1:
                        gap = top[0]-top[1]
                        gain = (.23 if gap < 2 else .02)*(self.n-checked)/(1+gap)
                out.append((gain, 'audit', r, c))
        return out

    def observe(self, q, value):
        gain, topic, r, c = q
        if (r, c) in self.facts or value not in range(4):
            raise ValueError('Need a fresh state and an outcome in 0..3')
        before = self.predict(r, c)
        self.facts[r, c] = value
        if topic == 'analogy':
            self.anchor[r] = value
            if before != value:
                self.rejected.add(r)
        elif self.revise:
            if topic == 'audit' and before != value:
                self.exceptions.append((r, c, before, value))
            votes = Counter((y-self.anchor[j]) % 4 for (j, mark), y in self.facts.items() if mark == c)
            prior = self.shifts.get(c)
            best = max(votes, key=lambda d: (votes[d], d == 0, d == prior))
            self.shifts[c] = best
            if prior is not None and prior != best:
                self.revisions.append((c, prior, best))
            if len(self.shifts) == 8 and prior != best:
                self.programs = []
            if len(self.shifts) == 8 and any(self.shifts.values()) and not self.programs:
                for bit in range(2):
                    truth = pack((self.shifts[i] >> bit) & 1 for i in range(8))
                    self.programs.append(self.library.learn(3, truth))
        elif before != value:
            self.exceptions.append((r, c, before, value))
        return dict(topic=topic, role=r, mark=c, predicted=before, observed=value,
                    gain=round(gain, 3), state=self.states[r, c], surprise=before != value)


def prepare(net, references, scenes):
    prepared = []
    for scene in scenes:
        alphabet = Alphabet(scene)
        prepared.append((alphabet, align(net, alphabet, references)))
    return prepared


class Researcher:
    def __init__(self, prepared, seed=70, mode='active', library=None):
        self.rng = random.Random(seed)
        self.mode = mode
        self.library = library if library is not None else Library()
        self.theories, self.log = [], []
        self.pending = None
        for alphabet, initial in prepared:
            match = initial.copy()
            if mode == 'cold':
                # No transfer of either the source outcomes or correspondence scores.
                match.update(prior=[0]*len(alphabet.members), fit=0.,
                             confidence=[0.]*len(alphabet.members), agreement=[0.]*len(alphabet.members))
            self.theories.append(Theory(alphabet.scene, match, alphabet, self.library,
                                        mode != 'rigid', mode != 'weak_audit'))

    def propose(self):
        if self.pending is None:
            agenda = [(i, q) for i, t in enumerate(self.theories) for q in t.questions()]
            if not agenda:
                return None
            if self.mode == 'cycle':
                k = len(self.log) % len(self.theories)
                agenda = [(i, q) for i, q in agenda if i == k] or agenda
            if self.mode == 'random':
                self.pending = self.rng.choice(agenda)
            else:
                self.pending = max(agenda, key=lambda pair: (pair[1][0], self.rng.random()))
        i, (_, _, r, c) = self.pending
        return i, self.theories[i].states[r, c]

    def observe(self, value):
        if self.pending is None:
            raise ValueError('Call propose before observe')
        i, q = self.pending
        theory = self.theories[i]
        last = len(theory.revisions)
        event = theory.observe(q, value)
        event['revision'] = theory.revisions[-1] if len(theory.revisions) > last else None
        event.update(device=i, step=len(self.log)+1)
        self.pending = None
        self.log.append(event)
        return event
