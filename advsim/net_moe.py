"""PolicyMoE: PolicyTF whose feed-forwards are a mixture of experts.

Each layer's per-token-type feed-forward becomes E experts and a router: every
token goes to its top-2 experts, weighted by the router's renormalized
probabilities, so the network can specialise by situation (early game or
endgame, sweeper or wall) instead of by token type alone. A Switch-style
balance loss (E * sum_e fraction routed to e * mean probability of e, weight
BALANCE) keeps the experts in use; it comes back in `extras['aux']`.

`config` is PolicyTF's six and E.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from advsim.net_tf import Block, PolicyTF

BALANCE = 0.01
TOP = 2


class MoEBlock(Block):
    def __init__(self, d: int, heads: int, experts: int) -> None:
        super().__init__(d, heads)
        del self.ff
        self.router = nn.Linear(d, experts)
        self.w1 = nn.Parameter(torch.randn(experts, d, 2 * d) * d ** -0.5)
        self.b1 = nn.Parameter(torch.zeros(experts, 2 * d))
        self.w2 = nn.Parameter(torch.randn(experts, 2 * d, d) * (2 * d) ** -0.5)
        self.b2 = nn.Parameter(torch.zeros(experts, d))

    def forward(self, x: torch.Tensor, keep: torch.Tensor, kind=None):
        """(x, balance loss)."""
        n, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(n, T, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
        x = x + self.out(a.transpose(1, 2).reshape(n, T, d))
        h = self.n2(x)
        prob = self.router(h).float().softmax(-1)  # [n, T, E]
        top = prob.topk(TOP, -1)
        gate = torch.zeros_like(prob).scatter(-1, top.indices, top.values)
        gate = gate / gate.sum(-1, keepdim=True)
        # ponytail: every expert runs on every token (dense, E x the feed-forward's work); dispatch only the
        # routed tokens if E grows past a handful.
        z = F.gelu(torch.einsum('ntd,edf->ntef', h, self.w1.to(h.dtype)) + self.b1.to(h.dtype))
        y = torch.einsum('ntef,efd->nted', z, self.w2.to(z.dtype)) + self.b2.to(z.dtype)
        x = x + (y * gate[..., None].to(y.dtype)).sum(2)
        used = keep[..., None].float()
        frac = (gate > 0).float().mul(used).sum((0, 1)) / (used.sum() * TOP).clamp(min=1)
        mean_p = prob.mul(used).sum((0, 1)) / used.sum().clamp(min=1)
        return x, prob.shape[-1] * (frac * mean_p).sum()


class PolicyMoE(PolicyTF):
    ARCH = 8

    def __init__(self, d: int = 96, layers: int = 3, heads: int = 4, react: bool = False,
                 compact: bool = True, damage: bool = False, experts: int = 4) -> None:
        super().__init__(d, layers, heads, react, compact, damage)
        self.config = self.config + (experts,)
        self.AUX_KEYS = ()
        self.lower = nn.ModuleList(MoEBlock(d, heads, experts) for _ in self.lower)
        self.upper = nn.ModuleList(MoEBlock(d, heads, experts) for _ in self.upper)

    def encode(self, obs: torch.Tensor):
        x, keep = self.tokens(obs)
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        balance = 0.0
        for block in self.lower:
            x, b = block(x, keep)
            balance = balance + b
        pred = None
        if self.react:
            pred = self.opp_action(x[:, self.summary_at]).float()
            q = pred.softmax(-1).detach()
            expect = torch.cat([q[:, :self.move.num_embeddings] @ self.move.weight,
                                q[:, self.move.num_embeddings:] @ self.species.weight,
                                q[:, self.move.num_embeddings:].sum(-1, keepdim=True)], -1)
            x = torch.cat([x, (self.pred_in(expect) + self.kind.weight[8]).to(x.dtype)[:, None]], 1)
            keep = torch.cat([keep, torch.ones_like(keep[:, :1])], 1)
        for block in self.upper:
            x, b = block(x, keep)
            balance = balance + b
        return self.norm(x), pred, balance / (len(self.lower) + len(self.upper))

    def forward(self, obs, legal, opp_action: bool = False, aux=None):
        x, pred, balance = self.encode(obs)
        dist = torch.distributions.Categorical(logits=self.logits(x).masked_fill(~legal, -1e9))
        v = self.v(x[:, self.summary_at]).float().squeeze(-1)
        if not opp_action:
            return dist, v
        return dist, v, {'opp_action': pred, 'aux': BALANCE * balance}
