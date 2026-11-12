"""PolicyOpp: PolicyTF conditioned on a summary of how this opponent plays.

A GRU runs over the window's frames (advsim/history.py), oldest first,
reading only the foe's side: its active's species, the move it last used, its
active's HP and boosts, and whether it switched since the frame before. Its
final state z, the opponent's style so far, modulates every input token
(FiLM: x * (1 + g(z)) + b(z)), so all of the policy can adapt to whether this
foe switches readily, sets up or attacks. g and b start at zero: untrained,
it is PolicyTF.

`config` is PolicyTF's six and K.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from advsim import history
from advsim.net_seq import frame_parts
from advsim.net_tf import PolicyTF

FOE_IN = 32 + 32 + 6 + 7 + 1 + 1  # species, last move, HP, boosts, switched, turn


class PolicyOpp(PolicyTF):
    ARCH = 6

    def __init__(self, d: int = 96, layers: int = 3, heads: int = 4, react: bool = False,
                 compact: bool = True, damage: bool = False, k: int = 8, z: int = 64) -> None:
        super().__init__(d, layers, heads, react, compact, damage)
        self.config = self.config + (k,)
        self.HISTORY = k
        self.foe_in = nn.Linear(FOE_IN, z)
        self.gru = nn.GRUCell(z, z)
        self.film = nn.Linear(z, 2 * d)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def style(self, frames: torch.Tensor) -> torch.Tensor:
        """[n, K, OBS_DIM] -> [n, z]: the GRU over the foe's side of each valid frame."""
        p = frame_parts(self, frames)
        species = p['species'][:, :, 1]
        switched = torch.zeros_like(p['turn'])
        switched[:, 1:] = (species[:, 1:] != species[:, :-1]).any(-1, keepdim=True).float()
        feats = torch.cat([species, p['last'][:, :, 1], p['hp'][..., 6:], p['boosts'][:, :, 1], switched, p['turn']], -1)
        x = torch.relu(self.foe_in(feats.float()))
        ok = history.valid(frames)
        h = x.new_zeros(x.shape[0], self.gru.hidden_size)
        for t in range(frames.shape[1]):  # K is small and fixed: unrolled under compile
            h = torch.where(ok[:, t, None], self.gru(x[:, t], h), h)
        return h

    def tokens(self, obs: torch.Tensor):
        w = history.window(obs)
        toks, keep = super().tokens(w[:, -1])
        g, b = self.film(self.style(w)).chunk(2, -1)
        return toks * (1 + g[:, None].to(toks.dtype)) + b[:, None].to(toks.dtype), keep
