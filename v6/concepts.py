"""Induce reusable Boolean concepts from the agent's own experimental records."""
from functools import lru_cache
from itertools import combinations, permutations


def project(x, positions):
    return sum(((x >> j) & 1) << i for i, j in enumerate(positions))


def pack(values):
    return sum(int(v) << i for i, v in enumerate(values))


def expand(x, positions):
    return sum(((x >> i) & 1) << j for i, j in enumerate(positions))


@lru_cache(maxsize=10)
def relabelings(k):
    return [(p, tuple(project(x, p) for x in range(1 << k)))
            for p in permutations(range(k))]


@lru_cache(maxsize=128)
def variants(k, bits):
    """All distinct behaviors of one concept with rewired inputs."""
    seen = {}
    for p, order in relabelings(k):
        value = pack((bits >> i) & 1 for i in order)
        seen.setdefault(value, p)
    return seen


def factor(k, bits):
    # A block can be replaced by one bit iff its assignments induce two distinct
    # rows across ALL assignments to its complement. No gate types are supplied.
    sizes = sorted(range(2, k), key=lambda s: (abs(2*s-k), s))
    for size in sizes:
        for block in combinations(range(k), size):
            rest = tuple(i for i in range(k) if i not in block)
            offsets = [expand(j, rest) for j in range(1 << len(rest))]
            codes, inner = {}, []
            for i in range(1 << size):
                base = expand(i, block)
                signature = pack((bits >> (base | z)) & 1 for z in offsets)
                codes.setdefault(signature, len(codes))
                if len(codes) > 2:
                    break
                inner.append(codes[signature])
            if len(codes) == 2:
                rows = list(codes)
                outer = pack((rows[t & 1] >> (t >> 1)) & 1 for t in range(2*len(offsets)))
                return block, rest, pack(inner), outer
    return None


class Library:
    def __init__(self, records=None):
        self.records = records if records is not None else {}

    def candidates(self, k):
        out = {}
        if 0 <= k <= 6:
            for name, item in self.records.items():
                if item['k'] == k:
                    for value, order in variants(k, item['bits']).items():
                        out.setdefault(value, (name, order))
        return out

    def learn(self, k, bits):
        """Return an executable concept ID and its argument order."""
        identity = tuple(range(k))
        if k <= 6:
            match = self.candidates(k).get(bits)
            if match:
                return match
        parts = factor(k, bits) if 2 < k <= 7 else None
        recipe = None
        if parts:
            block, rest, inner, outer = parts
            a, pa = self.learn(len(block), inner)
            b, pb = self.learn(len(rest)+1, outer)
            recipe = [a, [block[i] for i in pa], b, [([-1]+list(rest))[i] for i in pb]]
        name = 'K%03d' % (len(self.records)+1)
        self.records[name] = dict(k=k, bits=bits, recipe=recipe)
        return name, identity

    def call(self, name, args):
        item = self.records[name]
        if not item['recipe']:
            return (item['bits'] >> pack(args)) & 1
        a, ia, b, ib = item['recipe']
        z = self.call(a, [args[i] for i in ia])
        return self.call(b, [z if i == -1 else args[i] for i in ib])

    def expression(self, name, args):
        item = self.records[name]
        if not item['recipe']:
            return name + '(' + ','.join(args) + ')'
        a, ia, b, ib = item['recipe']
        z = self.expression(a, [args[i] for i in ia])
        return self.expression(b, [z if i == -1 else args[i] for i in ib])
