"""Controlled hidden devices. Only the harness and the desktop import this file."""
import random

WIDTH = 12


def essential(bits, n):
    return all(any(((bits >> x) ^ (bits >> (x ^ (1 << j)))) & 1
                   for x in range(1 << n)) for j in range(n))


def random_table(rng, n):
    while True:
        table = rng.getrandbits(1 << n)
        if essential(table, n):
            return table


def circuit(seed, flat=False):
    """Six effective causes, never used in training. Return one hidden truth vector."""
    rng = random.Random(seed)
    if flat:
        return random_table(rng, 6)
    a, b = random_table(rng, 3), random_table(rng, 3)
    gate = random_table(rng, 2)
    bits = 0
    for x in range(64):
        left, right = (a >> (x & 7)) & 1, (b >> (x >> 3)) & 1
        bits |= ((gate >> (left + 2*right)) & 1) << x
    return bits


class Box:
    def __init__(self, bits, wiring):
        self.bits, self.wiring = bits, list(wiring)

    def read(self, x):
        code = 0
        for j, bit in enumerate(self.wiring):
            code |= ((x >> bit) & 1) << j
        return (self.bits >> code) & 1


def device(seed, wiring_seed, flat=False):
    return Box(circuit(seed, flat), random.Random(wiring_seed).sample(range(WIDTH), 6))


def stream_box(index, seed=800):
    # No boundary or rule ID is sent to the scientist. Three mechanisms recur.
    return device(seed + (index % 3), seed*31+index)
