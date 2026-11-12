"""PolicySeq: PolicyTF that also attends over the battle's last K-1 turns.

Each past frame of the window (advsim/history.py) becomes one token: both
actives' species, both sides' last move, the 12 Pokemon's HP and both
actives' boosts, through a small MLP, plus an embedding of its age. The
tokens join the current turn's 17 in every layer, so the policy can read what
has happened (what the foe revealed and did, how the HP moved), not only
where the battle stands. Frames of no game are masked out of attention.

`config` is PolicyTF's six (compact must be on) and K.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from advsim import history
from advsim.engine import obs_layout as L
from advsim.net import ACTIVE_BOOSTS, M, col, mlp
from advsim.net_tf import COMPACT_FF_KIND, PolicyTF

FRAME_IN = 4 * 32 + 12 + 2 * len(ACTIVE_BOOSTS) + 1


def frame_parts(net: PolicyTF, frames: torch.Tensor) -> dict:
    """What a past frame [.., OBS_DIM] says, through `net`'s embeddings: each
    side's active species and last move [.., 2, 32], HP [.., 12], boosts [.., 2, B]."""
    x = frames.long()
    mon = x[..., L.MON_BASE:L.MON_BASE + 12 * M].unflatten(-1, (12, M))
    active = (mon[..., col('active')] * mon[..., col('present')]).unflatten(-1, (2, 6))
    species = (mon[..., col('species')].unflatten(-1, (2, 6)) * active).sum(-1)
    act = x[..., L.ACTIVE_BASE:L.ACTIVE_BASE + 2 * len(L.ACTIVE)].unflatten(-1, (2, len(L.ACTIVE)))
    return {'species': F.embedding(species, net.species.weight),
            'last': F.embedding(x[..., L.HISTORY_BASE:L.HISTORY_BASE + 2], net.move.weight),
            'hp': mon[..., col('hp_pct')].float() / 100,
            'boosts': act[..., ACTIVE_BOOSTS].float() / 6,
            'turn': x[..., L.FIELD_BASE + L.FIELD.index('turn'), None].float() / 100}


class PolicySeq(PolicyTF):
    ARCH = 4

    def __init__(self, d: int = 96, layers: int = 3, heads: int = 4, react: bool = False,
                 compact: bool = True, damage: bool = False, k: int = 8) -> None:
        assert compact, 'PolicySeq appends its history tokens to the compact layout'
        super().__init__(d, layers, heads, react, compact, damage)
        self.config = self.config + (k,)
        self.HISTORY = k
        # summary, K-1 history tokens and the prediction all take the global feed-forward
        self.register_buffer('ff_kind', torch.tensor(COMPACT_FF_KIND[:16] + [3] * (k + 1)), persistent=False)
        self.frame = mlp(FRAME_IN, d)
        self.frame_out = nn.Linear(d, d)
        self.age = nn.Embedding(k, d)

    def tokens(self, obs: torch.Tensor):
        w = history.window(obs)
        toks, keep = super().tokens(w[:, -1])
        past = w[:, :-1]
        if not past.shape[1]:
            return toks, keep
        p = frame_parts(self, past)
        h = torch.cat([p['species'].flatten(-2), p['last'].flatten(-2), p['hp'], p['boosts'].flatten(-2), p['turn']], -1)
        h = self.frame_out(self.frame(h)) + self.age.weight[-1 - past.shape[1]:-1]
        return torch.cat([toks, h.to(toks.dtype)], 1), torch.cat([keep, history.valid(past)], 1)
