"""Neural Fictitious Self-Play (Heinrich & Silver 2016) around the league trainer's PPO.

Two networks of the same architecture: the best response (the PPO learner)
and the average policy, trained by supervised learning to imitate what the
best response did. Every (slot, side) the learner plays is in one mode for a
whole game: best response with probability `eta` (the anticipatory
parameter), else the average policy; so the best response mostly faces, and
learns to beat, opponents playing the average. PPO learns only from the
best-response decisions (they are the ones its log-probabilities describe);
those decisions also enter a reservoir buffer (uniform over everything the
best response has done), from which the average policy takes `steps`
cross-entropy steps each iteration. The average policy is the NFSP agent:
it is what converges toward an equilibrium, what the trainer evaluates and
saves; the best response is saved beside it as <stem>_br.npz.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn


class NFSP:
    def __init__(self, model: nn.Module, B: int, eta: float, capacity: int, lr: float, compile_: bool, gen) -> None:
        self.avg = copy.deepcopy(model)
        for m in self.avg.modules():  # its own initialization, not the learner's
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()
        self.run = torch.compile(self.avg, dynamic=True) if compile_ else self.avg
        self.opt = torch.optim.Adam(self.avg.parameters(), lr=lr)
        self.eta, self.cap, self.gen = eta, capacity, gen
        dev = next(model.parameters()).device
        self.br = torch.rand(B, 2, device=dev, generator=gen) < eta
        self.seen = 0
        self.r_obs = self.r_legal = self.r_act = None

    def redraw(self, which: torch.Tensor) -> None:
        """New modes for the slots whose game ended."""
        fresh = torch.rand(self.br.shape, device=self.br.device, generator=self.gen) < self.eta
        self.br = torch.where(which[:, None], fresh, self.br)

    def act(self, obs: torch.Tensor, legal: torch.Tensor, br_act: torch.Tensor) -> torch.Tensor:
        """[B, 2] the action each side plays: the best response's in its mode, else the average policy's."""
        B = br_act.shape[0]
        avg = self.run(obs.reshape(B * 2, *obs.shape[2:]), legal.view(B * 2, -1))[0].sample().view(B, 2)
        return torch.where(self.br, br_act, avg)

    def add(self, obs: torch.Tensor, legal: torch.Tensor, act: torch.Tensor) -> None:
        """Reservoir sampling of best-response decisions [n, ...]."""
        n = len(act)
        if not n:
            return
        if self.r_obs is None:
            self.r_obs = torch.zeros(self.cap, *obs.shape[1:], dtype=obs.dtype, device=obs.device)
            self.r_legal = torch.zeros(self.cap, legal.shape[1], dtype=torch.bool, device=obs.device)
            self.r_act = torch.zeros(self.cap, dtype=torch.long, device=obs.device)
        t = self.seen + torch.arange(n, device=obs.device)
        slot = torch.where(t < self.cap, t, torch.randint(0, self.cap, (n,), device=obs.device, generator=self.gen))
        keep = (t < self.cap) | (torch.rand(n, device=obs.device, generator=self.gen) * (t + 1) < self.cap)
        slot, src = slot[keep], torch.arange(n, device=obs.device)[keep]
        # Two rows drawn for one slot: index_put picks a winner per element, so whole rows can mix into
        # impossible observations. Pick one source row per slot first, then copy rows.
        owner = torch.full((self.cap,), -1, dtype=torch.long, device=obs.device)
        owner[slot] = src
        slot = slot[owner[slot] == src]
        src = owner[slot]
        self.r_obs[slot], self.r_legal[slot], self.r_act[slot] = obs[src], legal[src], act[src].long()
        self.seen += n

    def train(self, steps: int, batch: int, amp) -> float:
        """`steps` cross-entropy steps on the average policy; the last loss."""
        filled = min(self.seen, self.cap)
        loss = torch.zeros(())
        for _ in range(steps if filled else 0):
            i = torch.randint(0, filled, (min(batch, filled),), device=self.r_act.device, generator=self.gen)
            with amp():
                dist = self.run(self.r_obs[i], self.r_legal[i])[0]
            loss = -dist.log_prob(self.r_act[i]).mean()
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.avg.parameters(), 0.5)
            self.opt.step()
        return float(loss)
