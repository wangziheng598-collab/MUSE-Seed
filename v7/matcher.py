"""Permutation-equivariant matching of pairs of deterministic action graphs."""
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
ACTIONS = 3


class Matcher(nn.Module):
    """Two graphs in, one logit per pair of roles. No state or device ID embeddings."""
    def __init__(self, width=128):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(32, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU(),
                                     nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, a, b, light_a, light_b, rounds=4):
        # a and b have shape [batch, role, action]. Rows of scores refer to a.
        batch, n, _ = a.shape
        m = b.size(1)
        def adjacency(graph, size):
            src = graph.transpose(1, 2).unsqueeze(-1)
            return torch.zeros(batch, ACTIONS, size, size, device=a.device).scatter_(3, src, 1.)
        left, right = adjacency(a, n), adjacency(b, m)
        li = left.sum(2).transpose(1, 2)[:, :, None, :].expand(-1, -1, m, -1)
        ri = right.sum(2).transpose(1, 2)[:, None, :, :].expand(-1, n, -1, -1)
        same = (light_a.unsqueeze(2) == light_b.unsqueeze(1)).float()
        base = torch.cat([same[..., None], li, ri, (li-ri).abs()], -1)
        neighbors = a[:, :, None, :] * m + b[:, None, :, :]
        z = same * 3.
        for _ in range(rounds):
            row, col = z.softmax(2), z.softmax(1)
            p = (row + col)*.5
            def forward_values(values):
                gathered = values.flatten(1).gather(1, neighbors.flatten(1))
                return gathered.view_as(neighbors)
            backward = (left.transpose(2, 3) @ p[:, None] @ right).permute(0, 2, 3, 1)
            stats = torch.stack((p, row, col, z.tanh(), row.amax(2, True).expand_as(p),
                                 col.amax(1, True).expand_as(p), (z/10).clamp(-2, 2)), -1)
            feat = torch.cat([base, stats, forward_values(row), forward_values(col),
                              forward_values(z.tanh()), backward, (backward > 0).float()], -1)
            z = self.message(feat).squeeze(-1).float().clamp(-30., 30.)
        return z


def load(path=ROOT/'matcher.pt'):
    weights = torch.load(path, weights_only=True, map_location='cpu')
    net = Matcher(weights['message.0.weight'].shape[0])
    net.load_state_dict(weights)
    return net.requires_grad_(False).eval()
