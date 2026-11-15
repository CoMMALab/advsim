"""The update rule of the league trainer: what to do with a rollout once it is collected.

`train_league.py` plays the league and builds the rollout (observations, legal
masks, actions, the old log-probabilities, normalized advantages and returns,
all for the learner's own real decisions); an `Algo` turns it into optimizer
steps. The rollout, the opponents, the network and the evaluation do not depend
on the algorithm, so a comparison between two of them changes nothing else.

    advantages(buf, last_val) -> (adv, ret, keep)   [T, B, 2] each: what to learn from, and which steps may be
    update(net, opt, batch, adv, ret, amp) -> (loss, entropy), of the last step

`batch` holds `obs`, `legal`, `act`, `logp` and (with `--opp-action`) `foe_act`,
one row per decision; `adv` and `ret` are the rows' advantages and returns.
`amp` is the trainer's autocast context factory. A new algorithm subclasses
`Algo`, defines `policy_loss` and `update` (and `advantages`, if GAE is not
what it learns from), and is added to `ALGOS`.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from league_targets import foe_action_loss


def gae(rew, val, done, trunc, last_val, gamma: float, lam: float):
    """Advantages and returns over [T, B, 2] streams, one per side of a slot:
    a game end cuts both, and a truncation bootstraps from the value there."""
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    running = torch.zeros_like(last_val)
    next_val = last_val
    for t in reversed(range(T)):
        end = (done[t] | trunc[t]).unsqueeze(-1)
        nv = torch.where(end, torch.zeros_like(next_val), next_val)
        nv = torch.where(trunc[t].unsqueeze(-1), val[t], nv)
        delta = rew[t] + gamma * nv - val[t]
        running = delta + gamma * lam * torch.where(end, torch.zeros_like(running), running)
        adv[t] = running
        next_val = val[t]
    return adv, adv + val


class Algo:
    """An update rule: the entropy bonus, the optional value loss and the optional
    opponent-action loss are shared, the policy loss is the subclass's."""

    name = ''
    value_loss = True  # train the value head by regression on `ret`

    def __init__(self, args) -> None:
        self.args = args

    def advantages(self, buf: dict, last_val: torch.Tensor):
        """(advantages, returns, keep) over the rollout's [T, B, 2] streams: GAE, and every step kept."""
        adv, ret = gae(buf['rew'], buf['val'], buf['done'], buf['trunc'], last_val, self.args.gamma, self.args.lam)
        return adv, ret, torch.ones_like(adv, dtype=torch.bool)

    def policy_loss(self, dist, batch: dict, adv: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        """The loss on the rows `i` for their new policy `dist`."""
        raise NotImplementedError

    def update(self, net, opt, batch: dict, adv: torch.Tensor, ret: torch.Tensor, amp):
        raise NotImplementedError

    def step(self, net, opt, batch: dict, adv: torch.Tensor, ret: torch.Tensor, idx: torch.Tensor, amp):
        """One optimizer step on the rows `idx`, the backward in `--micro` chunks
        (gradient accumulation: the same step)."""
        args = self.args
        micro = args.micro or len(idx)
        opt.zero_grad()
        for c0 in range(0, len(idx), micro):
            i = idx[c0:c0 + micro]
            with amp():
                aux_keys = getattr(net, 'AUX_KEYS', None)  # a network with its own auxiliary loss
                if aux_keys is not None:
                    dist, v, extras = net(batch['obs'][i], batch['legal'][i], opp_action=True,
                                          aux={k: ret[i] if k == 'ret' else batch[k][i] for k in aux_keys})
                elif args.opp_action:
                    dist, v, extras = net(batch['obs'][i], batch['legal'][i], opp_action=True)
                else:
                    dist, v = net(batch['obs'][i], batch['legal'][i])
            if aux_keys is not None and 'v' in extras:  # a centralized critic's value (MAPPO-style)
                v = extras['v']
            a_src = adv
            if aux_keys is not None and 'adv' in extras:  # the network's own advantage (COMA-style)
                cf = extras['adv'].float()
                a_src = torch.empty_like(adv)
                a_src[i] = (cf - cf.mean()) / (cf.std() + 1e-8)
            pg = self.policy_loss(dist, batch, a_src, i)
            vf = ((v - ret[i]) ** 2).mean() if self.value_loss else 0.0
            if aux_keys is not None:
                vf = vf + 2 * extras['aux']  # 0.5 * vf below: the auxiliary loss at weight 1
            if args.opp_action:
                vf = vf + args.opp_action * foe_action_loss(extras['opp_action'], batch['foe_act'][i])
            ent = dist.entropy().mean()
            loss = pg + 0.5 * vf - args.ent * ent
            (loss * (len(i) / len(idx))).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()
        return loss, ent


class PPO(Algo):
    """Clipped-ratio PPO: `--epochs` passes over the rollout in minibatches of `--minibatch` rows."""

    name = 'ppo'

    def policy_loss(self, dist, batch, adv, i):
        ratio = (dist.log_prob(batch['act'][i]) - batch['logp'][i]).exp()
        return -torch.min(ratio * adv[i], ratio.clamp(0.8, 1.2) * adv[i]).mean()

    def update(self, net, opt, batch, adv, ret, amp):
        n = adv.shape[0]
        for _ in range(self.args.epochs):
            perm = torch.randperm(n, device=adv.device)
            for s0 in range(0, n, self.args.minibatch):
                loss, ent = self.step(net, opt, batch, adv, ret, perm[s0:s0 + self.args.minibatch], amp)
        return loss, ent


class A2C(Algo):
    """Advantage actor-critic: one step on the whole rollout, on the policy that
    collected it. No ratio, no clip and no epochs, so nothing holds a step back
    from moving the policy far: the learning rate matters more than for PPO.
    `--epochs` and `--minibatch` do not apply; `--micro` still sets the chunks."""

    name = 'a2c'

    def policy_loss(self, dist, batch, adv, i):
        return -(dist.log_prob(batch['act'][i]) * adv[i]).mean()

    def update(self, net, opt, batch, adv, ret, amp):
        return self.step(net, opt, batch, adv, ret, torch.arange(adv.shape[0], device=adv.device), amp)


class Reinforce(Algo):
    """REINFORCE, no critic: the policy gradient on the discounted Monte-Carlo return,
    `-logp * G`, one step on the whole rollout. The value head is not trained and
    nothing bootstraps from it, so the return needs the finished game: a step is
    kept only if its game ended inside the rollout, and one cut off by the end of
    the rollout, or truncated at `--max-steps`, is dropped. Use a rollout as long
    as a game (`--steps` at `--max-steps`), or most of the data is lost. The trainer
    still normalizes the returns over the batch, a constant baseline.
    `--lam`, `--epochs` and `--minibatch` do not apply. The opponent-action loss
    (`--opp-action`) is not a critic and stays, since the policy reads that prediction."""

    name = 'reinforce'
    value_loss = False

    def __init__(self, args) -> None:
        super().__init__(args)
        if args.steps < args.max_steps:
            print(f'warning: --steps {args.steps} is shorter than --max-steps {args.max_steps}: reinforce drops the '
                  f'steps of every game that does not end inside one rollout', flush=True)

    def advantages(self, buf, last_val):
        rew, done, trunc = buf['rew'], buf['done'], buf['trunc']
        ret = torch.zeros_like(rew)
        keep = torch.zeros_like(rew, dtype=torch.bool)
        running = torch.zeros_like(last_val)  # past the rollout nothing is known: no return, no step
        resolved = torch.zeros_like(last_val, dtype=torch.bool)
        for t in reversed(range(rew.shape[0])):
            end = (done[t] | trunc[t]).unsqueeze(-1)
            running = rew[t] + self.args.gamma * torch.where(end, torch.zeros_like(running), running)
            resolved = done[t].unsqueeze(-1) | (~end & resolved)  # a truncated game never resolves
            ret[t], keep[t] = running, resolved
        return ret, ret, keep

    def policy_loss(self, dist, batch, adv, i):
        return -(dist.log_prob(batch['act'][i]) * adv[i]).mean()

    def update(self, net, opt, batch, adv, ret, amp):
        return self.step(net, opt, batch, adv, ret, torch.arange(adv.shape[0], device=adv.device), amp)


class MMD(PPO):
    """Magnetic Mirror Descent (Sokota et al. 2023) on PPO's update: the clipped
    objective plus `--mmd-kl` * KL(policy || magnet), where the magnet is a frozen
    copy of the policy, moved to the current one every `--magnet-every`
    iterations. With the entropy bonus this is MMD's regularized step, which
    converges toward a (regularized) equilibrium in two-player zero-sum games
    where plain self-play may cycle."""

    name = 'mmd'

    def __init__(self, args) -> None:
        super().__init__(args)
        self.magnet, self.iters = None, 0

    def update(self, net, opt, batch, adv, ret, amp):
        if self.iters % self.args.magnet_every == 0:
            self.magnet = copy.deepcopy(getattr(net, '_orig_mod', net)).eval()
            for p in self.magnet.parameters():
                p.requires_grad_(False)
        self.iters += 1
        with torch.no_grad(), amp():  # once per update, not once per epoch
            chunk = self.args.micro or len(adv)
            self.magnet_logits = torch.cat([self.magnet(batch['obs'][c:c + chunk], batch['legal'][c:c + chunk])[0].logits
                                            for c in range(0, len(adv), chunk)])
        return super().update(net, opt, batch, adv, ret, amp)

    def policy_loss(self, dist, batch, adv, i):
        magnet = torch.distributions.Categorical(logits=self.magnet_logits[i])
        kl = torch.distributions.kl_divergence(dist, magnet).mean()
        return super().policy_loss(dist, batch, adv, i) + self.args.mmd_kl * kl


ALGOS = {cls.name: cls for cls in (PPO, A2C, Reinforce, MMD)}
