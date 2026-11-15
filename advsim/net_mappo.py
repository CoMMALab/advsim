"""PolicyMAPPO: PolicyTF with a centralized critic (MAPPO-style).

The policy acts on its own observation, as PolicyTF does. In training the
value is the centralized critic's: the summary tokens of both sides'
observations (the same encoder, so together they hold both teams' full sets)
through an MLP. The trainer computes the rollout's values with it for GAE
(`central_value`) and regresses it in the update (extras['v']). The ordinary
value head on the own observation also regresses on the return (extras['aux']),
so the search and anything else that calls `value` still has a value.

`config` is PolicyTF's six.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from advsim.net_tf import PolicyTF


class PolicyMAPPO(PolicyTF):
    ARCH = 10
    AUX_KEYS = ('foe_obs', 'ret')

    def __init__(self, d: int = 96, layers: int = 3, heads: int = 4, react: bool = False,
                 compact: bool = True, damage: bool = False) -> None:
        super().__init__(d, layers, heads, react, compact, damage)
        self.cv = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))

    def central(self, s_own: torch.Tensor, s_foe: torch.Tensor) -> torch.Tensor:
        return self.cv(torch.cat([s_own, s_foe.to(s_own.dtype)], -1)).float().squeeze(-1)

    @torch.no_grad()
    def central_value(self, obs: torch.Tensor) -> torch.Tensor:
        """[B, 2] from both sides' observations [B, 2, ...]: each encoded once."""
        B = obs.shape[0]
        s = self.encode(obs.reshape(B * 2, *obs.shape[2:]))[0][:, self.summary_at].view(B, 2, -1)
        return self.central(s, s.flip(1))

    def forward(self, obs, legal, opp_action: bool = False, aux=None):
        x, pred = self.encode(obs)
        s = x[:, self.summary_at]
        dist = torch.distributions.Categorical(logits=self.logits(x).masked_fill(~legal, -1e9))
        v = self.v(s).float().squeeze(-1)
        if not opp_action:
            return dist, v
        extras = {'opp_action': pred}
        if aux:
            with torch.no_grad():  # the foe's side only informs the critic; the own side trains the encoder
                s_foe = self.encode(aux['foe_obs'])[0][:, self.summary_at]
            extras['v'] = self.central(s, s_foe)
            extras['aux'] = 0.5 * ((v - aux['ret']) ** 2).mean()  # the same weight as the step's value loss
        return dist, v, extras
