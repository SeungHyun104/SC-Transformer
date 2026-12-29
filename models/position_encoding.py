"""Original normalized 1-D sinusoidal positional encoding for B,D,S tokens."""

import math

import torch
from torch import nn


class PositionEmbeddingSine(nn.Module):
    def __init__(self, num_pos_feats=256, temperature=10000):
        super().__init__()
        if num_pos_feats % 2:
            raise ValueError("hidden dimension must be even")
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature

    def forward(self, x):
        b, d, s = x.shape
        if d != self.num_pos_feats:
            raise ValueError("unexpected embedding width")
        idx = torch.arange(1, s + 1, dtype=torch.float32, device=x.device)
        idx = idx / (idx[-1] + 1e-6) * (2 * math.pi)
        dim_t = torch.arange(d, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / d)
        pos = idx[:, None] / dim_t
        pos = torch.stack((pos[:, 0::2].sin(), pos[:, 1::2].cos()), dim=-1).flatten(1)
        return pos.T.unsqueeze(0).expand(b, -1, -1).to(dtype=x.dtype)


def build_position_encoding(args):
    return PositionEmbeddingSine(args.hidden_dim)
