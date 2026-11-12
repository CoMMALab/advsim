"""PolicyGNN: message passing over a typed graph of the battle, in place of attention.

Nodes are PolicyTF's compact tokens: the 12 Pokemon, the own active's 4
moves and the summary. Edges carry what relates two of them: same side,
opposing sides, both active, a move and the Pokemon that knows it, a move and
the foe active it would hit (with its type effectiveness and STAB), the
summary's link to everything, and the self loop. A message from j to i is
W_m h_j gated by sigmoid(W_e e_ij); a node averages its incoming messages and
updates through a pre-norm MLP. The heads are PolicyTF's.

`config` is PolicyTF's six (compact on, react off).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from advsim.engine import obs_layout as L
from advsim.net import M, col
from advsim.net_tf import PolicyTF, RMSNorm

T = 17
SIDE = torch.tensor([0] * 6 + [1] * 6 + [0] * 4 + [2])
IS_MOVE = torch.tensor([0] * 12 + [1] * 4 + [0], dtype=torch.bool)
EDGES = 9


def edges(obs: torch.Tensor) -> torch.Tensor:
    """[n, T, T, EDGES] float edge features of the compact layout."""
    n, dev = obs.shape[0], obs.device
    x = obs.long()
    mon = x[:, L.MON_BASE:L.MON_BASE + 12 * M].view(n, 12, M)
    active = torch.cat([mon[..., col('active')] * mon[..., col('present')], torch.zeros(n, 5, dtype=torch.long,
                                                                                       device=dev)], 1).float()
    side, is_move = SIDE.to(dev), IS_MOVE.to(dev)
    mu = x[:, L.MATCHUP_BASE:L.MATCHUP_BASE + len(L.MATCHUP)].view(n, 2, 4, 2).float()
    eff = torch.zeros(n, T, device=dev)
    stab = torch.zeros(n, T, device=dev)
    eff[:, 12:16], stab[:, 12:16] = mu[:, 0, :, 0] / 4, mu[:, 0, :, 1]
    own_act = active * (side == 0)
    foe_act = active * (side == 1)
    move_i, move_j = is_move[None, :, None].float(), is_move[None, None, :].float()
    owner = move_i * own_act[:, None, :] + move_j * own_act[:, :, None]
    hits = move_i * foe_act[:, None, :] + move_j * foe_act[:, :, None]
    eff_ij = eff[:, :, None] * foe_act[:, None, :] + eff[:, None, :] * foe_act[:, :, None]
    stab_ij = stab[:, :, None] * foe_act[:, None, :] + stab[:, None, :] * foe_act[:, :, None]
    si, sj = side[:, None], side[None, :]
    same = ((si == sj) & (si < 2)).float().expand(n, -1, -1)
    opposed = ((si != sj) & (si < 2) & (sj < 2)).float().expand(n, -1, -1)
    summary = ((si == 2) | (sj == 2)).float().expand(n, -1, -1)
    both_active = active[:, :, None] * active[:, None, :]
    loop = torch.eye(T, device=dev).expand(n, -1, -1)
    return torch.stack([same, opposed, summary, both_active, owner, hits, eff_ij, stab_ij, loop], -1)


class MessagePassing(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.norm, self.norm2 = RMSNorm(d), RMSNorm(2 * d)
        self.msg, self.gate = nn.Linear(d, d), nn.Linear(EDGES, d)
        self.update = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x: torch.Tensor, keep: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        connected = (e[..., :6].sum(-1) > 0) & keep[:, None, :]  # [n, i, j]: j sends to i
        g = torch.sigmoid(self.gate(e.to(h.dtype))) * connected[..., None].to(h.dtype)
        agg = (g * self.msg(h)[:, None]).sum(2) / connected.sum(-1, keepdim=True).clamp(min=1).to(h.dtype)
        return x + self.update(self.norm2(torch.cat([h, agg], -1)))


class PolicyGNN(PolicyTF):
    ARCH = 5

    def __init__(self, d: int = 96, layers: int = 3, heads: int = 4, react: bool = False,
                 compact: bool = True, damage: bool = False) -> None:
        assert compact and not react, 'PolicyGNN runs on the compact layout and does not react'
        super().__init__(d, layers, heads, False, True, damage)
        self.lower = nn.ModuleList(MessagePassing(d) for _ in range(layers))
        self.upper = nn.ModuleList()

    def encode(self, obs: torch.Tensor):
        x, keep = self.tokens(obs)
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        e = edges(obs)
        for layer in self.lower:
            x = layer(x, keep, e)
        return self.norm(x), None
