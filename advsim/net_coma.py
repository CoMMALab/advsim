"""PolicyCOMA: PolicyTF with a joint-action critic and COMA's counterfactual advantage.

The critic reads the summary token and the foe's actual action this turn and
gives a Q value for each of the 12 own actions: Q(s, a, a_foe). It regresses
Q(s, a_taken, a_foe) on the return. The policy's advantage is counterfactual
(Foerster et al. 2018, here across the two sides of a zero-sum game): with the
foe's action held at what it was, Q(s, a_taken, a_foe) - sum_a' pi(a'|s)
Q(s, a', a_foe), so the foe's choice, a large part of the return's noise,
drops out of what the policy is credited with. The trainer's GAE advantage is
not used (extras['adv'] replaces it, tools/train/algos.py); the value head
still trains, for the search and for GAE's returns.

`config` is PolicyTF's six.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from advsim.net import ACTIONS
from advsim.net_tf import PolicyTF


class PolicyCOMA(PolicyTF):
    ARCH = 9
    AUX_KEYS = ('act', 'foe_raw', 'ret')

    def __init__(self, d: int = 96, layers: int = 3, heads: int = 4, react: bool = False,
                 compact: bool = True, damage: bool = False) -> None:
        super().__init__(d, layers, heads, react, compact, damage)
        self.foe_a = nn.Embedding(ACTIONS, d)
        self.q = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, ACTIONS))

    def forward(self, obs, legal, opp_action: bool = False, aux=None):
        x, pred = self.encode(obs)
        s = x[:, self.summary_at]
        dist = torch.distributions.Categorical(logits=self.logits(x).masked_fill(~legal, -1e9))
        v = self.v(s).float().squeeze(-1)
        if not opp_action:
            return dist, v
        extras = {'opp_action': pred}
        if aux:
            q = self.q(torch.cat([s, self.foe_a(aux['foe_raw'].long()).to(s.dtype)], -1)).float()
            q_taken = q.gather(-1, aux['act'].long()[:, None]).squeeze(-1)
            extras['aux'] = 0.5 * ((q_taken - aux['ret']) ** 2).mean()
            q = q.detach()
            extras['adv'] = q_taken.detach() - (dist.probs.detach() * q).sum(-1)
        return dist, v, extras
