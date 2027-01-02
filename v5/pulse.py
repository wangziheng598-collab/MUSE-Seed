"""Simulated actuator. A fault latches on an ordered pair until the next reset."""
from itertools import product
import torch
from torch import nn
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEYS = "ABCDE"
PAIRS = tuple(a+b for a in KEYS for b in KEYS if a != b)
torch.set_num_threads(2)


def simulate(seq):
    """All 20 single-fault lab outcomes. The planner never calls this function."""
    hits = torch.zeros(len(seq), 5, 5, dtype=torch.bool, device=seq.device)
    rows = torch.arange(len(seq), device=seq.device)
    for i in range(1, seq.shape[1]):
        hits[rows, seq[:, i-1], seq[:, i]] = True
    return hits.flatten(1)[:, [i for i in range(25) if i % 6]]


def measure(program, hidden):
    """One binary reading after a reset. No intermediate sensor feedback."""
    return int(any(PAIRS[i] in program for i in hidden))


def programs(length=6):
    return [''.join(p) for p in product(KEYS, repeat=length)
            if all(a != b for a,b in zip(p,p[1:]))]


def encode(strings):
    return torch.tensor([[KEYS.index(c) for c in p] for p in strings], dtype=torch.long)


class Response(nn.Module):
    """Shared local features and permutation-invariant pooling over time windows."""
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(5,32)
        self.local = nn.Sequential(nn.Linear(64,256),nn.SiLU(),
                                   nn.Linear(256,256),nn.SiLU(),
                                   nn.Linear(256,128),nn.SiLU())
        self.readout = nn.Linear(128,20)

    def forward(self,x):
        z = self.emb(x)
        z = self.local(torch.cat([z[:,:-1],z[:,1:]],dim=-1))
        return self.readout(z).amax(1)


def load(folder=ROOT):
    m=Response()
    m.load_state_dict(torch.load(folder/'response.pt',map_location='cpu',weights_only=True))
    return m.requires_grad_(False).eval()
