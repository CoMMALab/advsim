"""The last K observations of every (game, side), for networks that read the
battle's history (`HISTORY` > 0 on the network: net_seq, net_opp).

`update(obs)` takes the full [G, 2, OBS_DIM] grid once per decision and
returns the window [G, 2, K, OBS_DIM], oldest first, the current frame last.
A frame equal to the slot's last one is not pushed again, so calling it twice
between steps (the trainer's bootstrap observation) is harmless. A slot whose
turn counter went down started a new game: its older frames are zeroed, and a
zero frame (no Pokemon present) is masked out by the networks.

A network given a plain [n, OBS_DIM] observation (the search's value calls)
reads it as a window of one: no history, the same function otherwise.
"""
from __future__ import annotations

import torch

from advsim.engine import obs_layout as L

TURN = L.FIELD_BASE + L.FIELD.index('turn')


class History:
    def __init__(self, games: int, k: int, device) -> None:
        self.k = k
        self.win = torch.zeros(games, 2, k, L.OBS_DIM, dtype=torch.int16, device=device)

    def update(self, obs: torch.Tensor) -> torch.Tensor:
        obs = obs.to(torch.int16)
        last = self.win[:, :, -1]
        # ponytail: a new game is detected by its turn counter going down; one that ends on the turn the
        # previous game ended on keeps the old frames. Pass explicit resets if that ever matters.
        new_game = obs[..., TURN] < last[..., TURN]
        self.win[new_game] = 0
        moved = (obs != self.win[:, :, -1]).any(-1)
        self.win[moved] = torch.cat([self.win[moved, 1:], obs[moved, None]], 1)
        return self.win


def window(obs: torch.Tensor) -> torch.Tensor:
    """[n, OBS_DIM] as a window of one; [n, K, OBS_DIM] unchanged."""
    return obs[:, None] if obs.dim() == 2 else obs


def valid(frames: torch.Tensor) -> torch.Tensor:
    """[n, K] which frames hold a game (own first Pokemon present)."""
    return frames[..., L.MON_BASE + L.MON.index('present')] != 0
