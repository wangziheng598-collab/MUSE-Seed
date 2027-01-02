"""Learn to rank switches using only pairs of observations."""
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
WIDTH = 12
SIZE = 1 << WIDTH


def features(x, y):
    """Per switch, count other differences on pairs with equal / unequal readouts."""
    b, n, w = x.shape
    i, j = torch.triu_indices(n, n, 1, device=x.device)
    delta = (x[:, i] != x[:, j]).float()
    bucket = delta.sum(-1).long() + (w + 1) * (y[:, i] != y[:, j]).long()
    count = x.new_zeros((b, 2 * (w + 1), w + 1), dtype=torch.float32)
    src = torch.cat((delta, torch.ones_like(delta[:, :, :1])), -1)
    count.scatter_add_(1, bucket.unsqueeze(-1).expand_as(src), src)
    hit = count[:, :, :w]
    miss = count[:, :, w:] - hit
    # Stabilize variance without losing the number of observations.
    return torch.cat((hit, miss), 1).transpose(1, 2).sqrt().contiguous()


class Surveyor(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(4 * (WIDTH + 1), 256), nn.SiLU(),
                                   nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1))

    def forward(self, a):
        h = self.local(a)
        shared = h.mean(dim=1, keepdim=True).expand_as(h)
        return self.head(torch.cat((h, shared), -1)).squeeze(-1)


def load(path=ROOT/'surveyor.pt'):
    net = Surveyor()
    net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return net.requires_grad_(False).eval()


@torch.no_grad()
def rank(net, rows):
    x = torch.tensor([s for s, _ in rows])
    x = ((x[:, None] >> torch.arange(WIDTH)) & 1)[None]
    y = torch.tensor([[r for _, r in rows]])
    return net(features(x, y)).sigmoid()[0].tolist()
