"""PolicyMZ: PolicyTF with a learned latent model of the battle, MuZero-style.

The summary token s is the latent state. A dynamics MLP g(s, own action,
foe action) predicts the latent of the next decision; the value head reads
it. Acting looks one step ahead in latent space: for each of the 12 own
actions it plays the foe's expected action (its predicted policy, as a
weighted action embedding) and adds beta * V(g(...)) to the policy logit.
beta starts at 0, so untrained it is PolicyTF.

Training (extras['aux'], from the rollout's next observation and both
actions; EfficientZero's consistency loss): the predicted next latent, through
a projector, against the actual next latent (stop-gradient, cosine); the value
of the predicted latent against the value of the actual one; and the foe's
policy against the foe's action. Rows whose game ended do not take part.

No tree search: the device MCTS (search/mcts.py) is the planner with the real
engine; this is the learned model as an architecture. `config` is PolicyTF's six.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from advsim.net import ACTIONS
from advsim.net_tf import PolicyTF, RMSNorm

FOE_CHOICES = 10  # codes 0-9: a move slot or a party slot; 10 and up are no choice


class PolicyMZ(PolicyTF):
    ARCH = 7
    AUX_KEYS = ('act', 'foe_raw', 'next_obs', 'next_live')

    def __init__(self, d: int = 96, layers: int = 3, heads: int = 4, react: bool = False,
                 compact: bool = True, damage: bool = False) -> None:
        assert not react, 'PolicyMZ predicts the foe itself'
        super().__init__(d, layers, heads, False, compact, damage)
        self.own_a, self.foe_a = nn.Embedding(ACTIONS, d), nn.Embedding(ACTIONS, d)
        self.foe_pi = nn.Linear(d, ACTIONS)
        self.dyn = nn.Sequential(RMSNorm(3 * d), nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.beta = nn.Parameter(torch.zeros(()))

    def step(self, s: torch.Tensor, own: torch.Tensor, foe: torch.Tensor) -> torch.Tensor:
        """The next latent from s [.., d] and the two action embeddings [.., d]."""
        return s + self.dyn(torch.cat([s, own.to(s.dtype), foe.to(s.dtype)], -1))

    def value_of(self, s: torch.Tensor) -> torch.Tensor:
        return self.v(s).float().squeeze(-1)

    def forward(self, obs, legal, opp_action: bool = False, aux=None):
        x, _ = self.encode(obs)
        s = x[:, self.summary_at]
        n = s.shape[0]
        foe_logits = self.foe_pi(s).float()
        expect = foe_logits.softmax(-1) @ self.foe_a.weight.float()
        ahead = self.step(s[:, None].expand(-1, ACTIONS, -1), self.own_a.weight[None].expand(n, -1, -1),
                          expect[:, None].expand(-1, ACTIONS, -1))
        logits = self.logits(x) + self.beta * self.value_of(ahead)
        dist = torch.distributions.Categorical(logits=logits.masked_fill(~legal, -1e9))
        v = self.value_of(s)
        if not opp_action:
            return dist, v
        return dist, v, {'opp_action': None, 'aux': self.model_loss(s, foe_logits, aux) if aux else 0.0}

    def model_loss(self, s: torch.Tensor, foe_logits: torch.Tensor, aux: dict) -> torch.Tensor:
        foe = aux['foe_raw'].long()
        label = torch.where(foe < FOE_CHOICES, foe, torch.full_like(foe, -1))
        loss = F.cross_entropy(foe_logits, label, ignore_index=-1, reduction='sum') / (label >= 0).sum().clamp(min=1)
        live = aux['next_live']
        if live.any():
            pred = self.step(s[live], self.own_a(aux['act'][live].long()), self.foe_a(foe[live].clamp(max=ACTIONS - 1)))
            with torch.no_grad():
                target = self.encode(aux['next_obs'][live])[0][:, self.summary_at]
                v_next = self.value_of(target)
            cos = F.cosine_similarity(self.proj(pred).float(), target.float(), dim=-1)
            loss = loss + (1 - cos).mean() + ((self.value_of(pred) - v_next) ** 2).mean()
        return loss
