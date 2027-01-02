"""Construct a predictive alphabet from distinctions made by action sequences."""
from collections import Counter
from itertools import permutations
from matcher import torch


def partition(tests):
    signatures = list(zip(*tests))
    ids = {s: i for i, s in enumerate(sorted(set(signatures)))}
    return [ids[s] for s in signatures]


class Alphabet:
    def __init__(self, scene):
        self.scene = scene
        self.words, signatures = [()], [scene.lights]
        groups = partition(signatures)
        while True:
            # Find the largest new distinction. Prefixing a button composes a test.
            best = None
            for word, readings in zip(self.words, signatures):
                for a in range(3):
                    probe = (a,) + word
                    if probe in self.words:
                        continue
                    bits = tuple(readings[row[a]] for row in scene.edges)
                    counts = Counter(zip(groups, bits))
                    if len(counts) == len(set(groups)):
                        continue
                    cost = sum(n*n for n in counts.values())
                    candidate = cost, len(probe), probe, bits
                    if best is None or candidate < best:
                        best = candidate
            if best is None:
                break
            self.words.append(best[2])
            signatures.append(best[3])
            groups = partition(signatures)
        # Drop probes made redundant by later discoveries, keep direct light.
        total = len(set(groups))
        for i in reversed(range(1, len(signatures))):
            smaller = signatures[:i]+signatures[i+1:]
            if len(set(partition(smaller))) == total:
                signatures = smaller
                self.words.pop(i)
        self.roles = partition(signatures)
        self.members = [[j for j, g in enumerate(self.roles) if g == i] for i in range(total)]
        self.codes, self.graph, self.light = [], [], []
        for states in self.members:
            rep = states[0]
            self.codes.append(''.join(str(bits[rep]) for bits in signatures))
            self.light.append(scene.lights[rep])
            actions = {tuple(self.roles[t] for t in scene.edges[s]) for s in states}
            if len(actions) != 1:
                raise ValueError('Unstable action partition')
            self.graph.append(list(actions.pop()))

    def read_code(self, state):
        bits = []
        for word in self.words:
            x = state
            for a in word:
                x = self.scene.edges[x][a]
            bits.append(str(self.scene.lights[x]))
        return ''.join(bits)


class Reference:
    def __init__(self, scene, observations):
        self.alphabet = Alphabet(scene)
        self.values = [observations[m[0]] for m in self.alphabet.members]
        if any(self.values[g] != observations[s] for s, g in enumerate(self.alphabet.roles)):
            raise ValueError('Source readouts disagree within one role')


@torch.no_grad()
def align(net, target, references):
    """Evaluate every source and button order without a single target outcome."""
    orders = list(permutations(range(3)))
    entries = [(j, p) for j in range(len(references)) for p in orders]
    left = torch.tensor([target.graph]*len(entries))
    right = torch.tensor([[[row[a] for a in p] for row in references[j].alphabet.graph]
                          for j, p in entries])
    x = torch.tensor([target.light]*len(entries))
    y = torch.tensor([references[j].alphabet.light for j, _ in entries])
    if net is None:
        # Baseline: local lamp fingerprints up to depth one.
        def fingerprint(g, lamp):
            return torch.cat([lamp.unsqueeze(2), lamp.gather(1, g.flatten(1)).view_as(g)], 2)
        u, v = fingerprint(left, x), fingerprint(right, y)
        z = -(u[:, :, None, :] != v[:, None, :, :]).float().sum(3)*3
    else:
        z = net(left, right, x, y)
    prob = z.softmax(2)
    confidence, mapping = prob.max(2)
    # How many outgoing transitions survive the proposed correspondence?
    predicted = right.gather(1, mapping.unsqueeze(2).expand_as(left))
    actual = mapping.gather(1, left.flatten(1)).view_as(left)
    agreement = (predicted == actual).float().mean(2)
    quality = (.8*agreement+.2*confidence).mean(1)
    chosen = int(quality.argmax())
    origin, order = entries[chosen]
    role = mapping[chosen].tolist()
    return dict(source=origin, buttons=list(order), mapping=role,
                prior=[references[origin].values[g] for g in role],
                confidence=confidence[chosen].tolist(), agreement=agreement[chosen].tolist(),
                fit=float(quality[chosen]))
