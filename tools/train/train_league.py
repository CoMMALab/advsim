"""Actor-critic RL (PPO by default; --algo a2c or reinforce) in a league: self-play, past snapshots and the five baselines.

    uv run --group rl python tools/train/train_league.py --anneal --minutes 120 --save artifacts/ppo_x.npz
    uv run --group rl python tools/train/train_league.py --init dmg46 --lr 1e-4 --anneal --minutes 1380 --save ...

The defaults are the recipe that works: PolicyTF, compact, width 96, 3 layers,
reacting to its prediction of the foe's action (--opp-action 0.1), with damage
ranges as inputs, compiled, the backward in 8,192-row chunks. --arch v2 or mlp,
--no-damage, --no-tf-compact and --no-compile turn parts off. A warm start
(--init) keeps the checkpoint's own architecture; restart it at --lr 1e-4,
since the default 3e-4 first knocks a trained network well below where it began.

Each battle slot draws its opponent when it is dealt, again after every game:
the current policy (self-play: the learner plays both sides, and both sides
train), a frozen snapshot of the learner, or a baseline. Snapshots are taken
every `--snapshot-every` iterations, the last `--pool` kept. Within snapshots
and within baselines the draw is prioritized by how often the learner loses
to each (AlphaStar's PFSP, weight (1 - win rate)^2), so it keeps playing what
it has not yet beaten. Against anything but itself the learner takes p1 or
p2 at random; every reward and value is from the side that acted.

Prints the learner's win rate against each baseline and
the snapshots as it goes, and every `--eval-every` iterations plays a fixed
set of mirrored couples against maxdamage and a reference network, which is
the learning curve to trust: the in-training rates are running averages
against opponents chosen for being hard. Matrix math runs in TF32 and the
networks in bf16 autocast; logits and values come back fp32.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import json

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]  # advsim, and league.py beside the tools

from advsim import fileio, net as net_, players  # noqa: E402
from advsim.history import History  # noqa: E402
from advsim.env import Gen3Env  # noqa: E402
from advsim.net import Policy, legal_bits  # noqa: E402
from advsim.net_tf import PolicyTF, with_damage  # noqa: E402
from advsim.players import Baselines  # noqa: E402
from league import BASE, NAMES, SELF, Evaluator, League, Runner, learner_mask  # noqa: E402,F401
from league_targets import foe_action  # noqa: E402
from algos import ALGOS, gae  # noqa: E402,F401
from nfsp import NFSP  # noqa: E402
import tb  # noqa: E402


EXTRA = {'seq': 4, 'gnn': 5, 'opp': 6, 'mz': 7, 'moe': 8, 'coma': 9, 'mappo': 10}  # --arch: net.EXTRA_ARCHS


class Stopwatch:
    """--profile: seconds per stage, synchronising the GPU at each boundary
    (which itself slows the loop a little). Off, every call is a no-op."""

    def __init__(self, on: bool, cuda: bool) -> None:
        self.on, self.cuda, self.totals, self.last = on, cuda, {}, None

    def lap(self, stage: str | None = None) -> None:
        if not self.on:
            return
        if self.cuda:
            torch.cuda.synchronize()
        now = time.time()
        if stage is not None and self.last is not None:
            self.totals[stage] = self.totals.get(stage, 0.0) + now - self.last
        self.last = now

    def report(self) -> str:
        total = sum(self.totals.values())
        parts = sorted(self.totals.items(), key=lambda kv: -kv[1])
        self.totals = {}
        return '  '.join(f'{k} {v:.2f}s ({100 * v / total:.0f}%)' for k, v in parts)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--batch', type=int, default=4096, help='battles played at once')
    ap.add_argument('--steps', type=int, default=64, help='decisions per rollout')
    ap.add_argument('--iters', type=int, default=None, help='iterations (default 1000, unbounded with --minutes)')
    ap.add_argument('--algo', default='ppo', choices=sorted(ALGOS), help='the update rule (tools/train/algos.py)')
    ap.add_argument('--epochs', type=int, default=4, help='ppo: epochs per rollout')
    ap.add_argument('--minibatch', type=int, default=32768, help='ppo: rows per step')
    ap.add_argument('--micro', type=int, default=8192, help='backward in chunks of this many rows (0: whole minibatch)')
    ap.add_argument('--lr', type=float, default=3e-4, help='Adam; use 1e-4 with --init')
    ap.add_argument('--gamma', type=float, default=0.995, help='discount')
    ap.add_argument('--lam', type=float, default=0.95, help='GAE lambda')
    ap.add_argument('--ent', type=float, default=0.01, help='entropy bonus')
    ap.add_argument('--max-steps', type=int, default=400, help='decisions before a battle is truncated')
    ap.add_argument('--mix', default='0.5,0.25,0.25', help='self, snapshots, baselines')
    ap.add_argument('--snapshot-every', type=int, default=25, help='iterations between league snapshots')
    ap.add_argument('--pool', type=int, default=10, help='snapshots kept in the league')
    ap.add_argument('--seed', type=int, default=0, help='the network, the deals and the league')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--save', default=None, help='the final network; with --checkpoint-every, also <stem>-<k>.npz')
    ap.add_argument('--checkpoint-every', type=int, default=0, help='save a numbered checkpoint every N iterations')
    ap.add_argument('--arch', default='tf', choices=['mlp', 'v2', 'tf', *EXTRA],
                    help='seq, gnn, opp, mz, moe, coma, mappo: the PolicyTF variants (advsim/net_<arch>.py)')
    ap.add_argument('--history', type=int, default=8, help='seq, opp: frames in the window (the current one too)')
    ap.add_argument('--experts', type=int, default=4, help='moe: experts per layer')
    ap.add_argument('--tf-layers', type=int, default=3, help='tf: transformer layers (--token-dim is the width)')
    ap.add_argument('--tf-heads', type=int, default=4, help='tf: attention heads')
    ap.add_argument('--tf-compact', action=argparse.BooleanOptionalAction, default=True,
                    help='tf: 17 tokens, actives and foe moves folded into Pokemon')
    ap.add_argument('--damage', action=argparse.BooleanOptionalAction, default=True,
                    help='tf: damage ranges as inputs (advsim/damage.py, obs v3)')
    ap.add_argument('--minutes', type=float, default=0, help='stop after this much training time (0: --iters)')
    ap.add_argument('--eval-every', type=int, default=100, help='iterations between evaluations, written to <save stem>_curve.jsonl (0: none)')
    ap.add_argument('--eval-games', type=int, default=2048, help='games per evaluation opponent')
    ap.add_argument('--eval-ref', default='long', help='a reference network (tag or .npz path) evaluated against, besides maxdamage; skipped if missing')
    ap.add_argument('--eval-seed', type=int, default=7, help='the evaluation teams: fixed, so runs of any --seed compare')
    ap.add_argument('--no-amp', action='store_true', help='fp32 throughout: no TF32, no bf16')
    ap.add_argument('--profile', action='store_true', help='print where each logged iteration\'s time went')
    ap.add_argument('--compile', action=argparse.BooleanOptionalAction, default=True, help='torch.compile the learner and the snapshots')
    ap.add_argument('--hidden', type=int, default=512, help='mlp: layer width; v2: trunk width')
    ap.add_argument('--token-dim', type=int, default=96, help='tf: the width; v2: the Pokemon encoding size')
    ap.add_argument('--opp-action', type=float, default=0.1,
                    help="tf: weight of the prediction of the foe's action this turn, which the network reacts to (0: off)")
    ap.add_argument('--anneal', action='store_true', help='decay the learning rate linearly to 0 over the run')
    ap.add_argument('--init', default=None, help='start from this checkpoint (tag or .npz path) instead of from scratch')
    ap.add_argument('--layers', type=int, default=2, help='mlp: hidden layers')
    ap.add_argument('--mmd-kl', type=float, default=0.05, help='mmd: weight of KL(policy || magnet)')
    ap.add_argument('--magnet-every', type=int, default=50, help='mmd: iterations between magnet updates')
    ap.add_argument('--nfsp-eta', type=float, default=0.0, help='NFSP (tools/train/nfsp.py): the share of games the '
                    'best response plays (0: off); the average policy is what is saved and evaluated')
    ap.add_argument('--nfsp-capacity', type=int, default=2_000_000, help='nfsp: reservoir rows')
    ap.add_argument('--nfsp-steps', type=int, default=8, help='nfsp: average-policy steps per iteration')
    ap.add_argument('--nfsp-lr', type=float, default=3e-4, help='nfsp: average-policy Adam rate')
    ap.add_argument('--opponent', default=None,
                    help='train only against this frozen opponent (a checkpoint tag of the same architecture as the '
                         'learner, normally with --init the same tag; or a baseline name): a best response, '
                         'for tools/exploit.py')
    ap.add_argument('--log-every', type=int, default=10, help='iterations between log lines')
    ap.add_argument('--tb', default=str(tb.RUNS), help="TensorBoard logdir; the run is the --save stem ('': off)")
    args = ap.parse_args(argv)
    if args.arch in ('gnn', 'mz'):  # they do not react
        args.opp_action = 0.0
    if args.arch not in ('tf', *EXTRA):  # the transformer's options
        args.opp_action, args.damage = 0.0, False
    if args.iters is None:
        args.iters = 1 << 62 if args.minutes else 1000

    torch.manual_seed(args.seed)
    torch.distributions.Distribution.set_default_validate_args(False)  # validation waits on the GPU
    dev = args.device
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    B, T = args.batch, args.steps
    env = Gen3Env(B, device=dev, max_steps=args.max_steps)
    env.reset(seed=args.seed)
    baselines = Baselines(env)
    cuda = torch.device(dev).type == 'cuda'
    if not args.no_amp:
        torch.set_float32_matmul_precision('high')
    amp = lambda: torch.autocast('cuda', dtype=torch.bfloat16, enabled=cuda and not args.no_amp)
    if args.init:
        net = net_.load(players.checkpoint(args.init), dev).train()
        if args.damage and isinstance(net, PolicyTF) and not net.damage:  # widen: the same function
            net = with_damage(net)
        if not getattr(net, 'react', False):  # the checkpoint's architecture, not --arch, decides
            args.opp_action = 0.0
    else:
        if args.arch == 'tf':  # --opp-action makes it react to its own prediction
            net = PolicyTF(d=args.token_dim, layers=args.tf_layers, heads=args.tf_heads, react=bool(args.opp_action),
                           compact=args.tf_compact, damage=args.damage)
        elif args.arch in EXTRA:
            extra = {'seq': (args.history,), 'opp': (args.history,), 'moe': (args.experts,)}.get(args.arch, ())
            net = net_.extra_arch(EXTRA[args.arch])(args.token_dim, args.tf_layers, args.tf_heads,
                                                    bool(args.opp_action), args.tf_compact, args.damage, *extra)
        elif args.arch == 'v2':
            net = net_.PolicyV2(width=args.hidden, d=args.token_dim)
        else:
            net = Policy(args.hidden, args.layers)
        net = net.to(dev)
    model = net  # the module to save, snapshot and evaluate; `net` may be its compiled form
    if args.compile:
        net = torch.compile(model, dynamic=True)
    runner = Runner(model, args.compile)
    hist = History(B, model.HISTORY, dev) if getattr(model, 'HISTORY', 0) else None
    aux_keys = getattr(model, 'AUX_KEYS', None)
    nfsp = NFSP(model, B, args.nfsp_eta, args.nfsp_capacity, args.nfsp_lr, args.compile,
                torch.Generator(device=dev).manual_seed(args.seed + 1)) if args.nfsp_eta else None
    if nfsp and args.init:  # the checkpoint is the average policy; the best response is beside it
        init = players.checkpoint(args.init)
        nfsp.avg.load_state_dict(net_.load(init, dev).state_dict())
        model.load_state_dict(net_.load(init.with_name(init.stem + '_br.npz'), dev).state_dict())
    agent = nfsp.avg if nfsp else model  # what is evaluated and saved
    evaluator = Evaluator(args.eval_games, dev, args.eval_seed, amp) if args.eval_every else None
    ref_path = players.checkpoint(args.eval_ref)
    ref = net_.load(ref_path, dev) if evaluator and ref_path.exists() else None
    if evaluator and not ref:
        print(f'{ref_path} missing: evaluating against maxdamage only', flush=True)
    curve = []
    started = time.time()
    watch = Stopwatch(args.profile, cuda)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    algo = ALGOS[args.algo](args)
    if args.opponent in NAMES:
        args.mix = '0,0,1'
    elif args.opponent:
        args.mix, args.snapshot_every = '0,1,0', 1 << 62
    league = League(B, [float(x) for x in args.mix.split(',')], args.pool, dev, gen)
    if args.opponent in NAMES:
        league.only_baseline(args.opponent)
    elif args.opponent:
        league.snapshot(net_.load(players.checkpoint(args.opponent), dev))
        league.draw(torch.ones(B, dtype=torch.bool, device=dev))
    slots = torch.arange(B, device=dev)
    tick = 0
    w = tb.writer(args.tb, tb.run_name(args.save, args.algo)) if args.tb else None

    for it in range(args.iters):
        t0 = time.time()
        out_of_time = args.minutes and time.time() - started > args.minutes * 60
        if args.anneal:
            done_frac = (time.time() - started) / (args.minutes * 60) if args.minutes else it / args.iters
            for group in opt.param_groups:
                group['lr'] = args.lr * max(1 - done_frac, 0.05)
        if it and it % args.snapshot_every == 0:
            league.snapshot(model)
        buf = {k: [] for k in ('obs', 'legal', 'act', 'logp', 'val', 'rew', 'done', 'trunc', 'mine', 'foe_act',
                               'foe_raw')}
        watch.lap()
        with torch.no_grad():
            for _ in range(T):
                obs, mask = env.observe()
                obs = (hist.update(obs) if hist else obs).clone()
                legal = legal_bits(mask)
                watch.lap('observe')
                with amp():
                    dist, val = net(obs.reshape(B * 2, *obs.shape[2:]), legal.view(B * 2, -1))
                act = dist.sample().view(B, 2)
                logp = dist.log_prob(act.view(-1)).view(B, 2)
                val = val.view(B, 2)
                acts = nfsp.act(obs, legal, act) if nfsp else act.clone()
                foe = 1 - league.side
                watch.lap('learner forward')
                for k, s in league.groups():
                    f = foe[s]
                    if k < args.pool:
                        with amp():
                            acts[s, f] = runner(league.pool[k], obs[s, f], legal[s, f])[0].sample()
                    else:
                        acts[s, f] = baselines.act(s, f, league.opp[s] - BASE, args.seed, tick)
                watch.lap('opponents')
                tick += 1
                mine = learner_mask(league.opp, league.side) & (legal.sum(-1) > 1)
                if nfsp:  # PPO learns from the best response's own decisions, which also feed the reservoir
                    mine = mine & nfsp.br
                    nfsp.add(obs[mine], legal[mine], act[mine])
                if args.opp_action:
                    buf['foe_act'].append(foe_action(env, acts, legal))
                if aux_keys:
                    buf['foe_raw'].append(acts.flip(-1).clone())
                env.step(acts)
                watch.lap('env step')
                r = env.reward.clone()
                done, trunc = env.done.bool().clone(), env.truncated.bool().clone()
                rew = torch.stack([r, -r], dim=-1)
                league.record(done & (league.opp != SELF), rew[slots, league.side])
                for k, x in (('obs', obs), ('legal', legal), ('act', act), ('logp', logp), ('val', val),
                             ('rew', rew), ('done', done), ('trunc', trunc), ('mine', mine)):
                    buf[k].append(x)
                league.draw(done | trunc)
                if nfsp:
                    nfsp.redraw(done | trunc)
                watch.lap('bookkeeping')
            obs, mask = env.observe()
            if hist:
                obs = hist.update(obs)
            with amp():
                _, last_val = net(obs.reshape(B * 2, *obs.shape[2:]), legal_bits(mask).view(B * 2, -1))
        buf = {k: torch.stack(v) for k, v in buf.items() if v}
        if aux_keys and 'next_obs' in aux_keys:  # the same slot's next decision, unless its game ended here
            buf['next_obs'] = torch.cat([buf['obs'][1:], obs[None].clone()])
            buf['next_live'] = ~(buf['done'] | buf['trunc'])[..., None].expand(-1, -1, 2)
        if hasattr(model, 'central_value'):  # MAPPO-style: GAE on the centralized critic's values
            with amp():
                buf['val'] = torch.stack([model.central_value(o) for o in buf['obs']])
                last_val = model.central_value(obs).reshape(B * 2)
            buf['foe_obs'] = buf['obs'].flip(2)
        adv, ret, keep = algo.advantages(buf, last_val.view(B, 2))

        sel = (buf['mine'] & keep).reshape(-1)
        flat = {k: v.reshape(T * B * 2, *v.shape[3:])[sel] for k, v in buf.items()
                if k in ('obs', 'legal', 'act', 'logp', 'foe_act', 'foe_raw', 'next_obs', 'next_live', 'foe_obs')}
        a, r_ = adv.reshape(-1)[sel], ret.reshape(-1)[sel]
        a = (a - a.mean()) / (a.std() + 1e-8)
        n = a.shape[0]
        watch.lap('gae')
        loss, ent = algo.update(net, opt, flat, a, r_, amp)
        if nfsp:
            sl = nfsp.train(args.nfsp_steps, args.minibatch, amp)
            if it % args.log_every == 0:
                print(f'nfsp: average-policy loss {sl:.3f}, reservoir {min(nfsp.seen, nfsp.cap):,}', flush=True)
        watch.lap('update')
        assert torch.isfinite(loss), 'a non-finite loss'
        assert not env.err.any(), 'an illegal action reached the engine'
        if it % args.log_every == 0 or it == args.iters - 1:
            wr = ' '.join(f'{name[:6]} {float(w):.2f}' for name, w in zip(NAMES, league.base_wr))
            snaps = f'snaps {float(league.snap_wr[:len(league.pool)].mean()):.2f}' if league.pool else 'snaps -'
            sps = T * B / (time.time() - t0)
            if w:
                for k, v in {'train/loss': loss.item(), 'train/entropy': ent.item(), 'train/transitions': n,
                             'train/decisions_per_s': sps,
                             **{f'win/{name}': float(x) for name, x in zip(NAMES, league.base_wr)}}.items():
                    w.add_scalar(k, v, (it + 1) * T)
            print(f'iter {it:4d}  transitions {n:7d}  loss {loss.item():+.3f}  entropy {ent.item():.3f}  '
                  f'win vs {wr}  {snaps}  {sps:,.0f} decisions/s', flush=True)
            if args.profile:
                print('  time: ' + watch.report(), flush=True)
        last = it == args.iters - 1 or out_of_time
        if evaluator and (it % args.eval_every == args.eval_every - 1 or last):
            agent.eval()
            row = {'iter': it + 1, 'minutes': round((time.time() - started) / 60, 2),
                   'maxdamage': evaluator.score(agent, 'maxdamage')}
            if ref is not None:
                row[args.eval_ref] = evaluator.score(agent, ref)
            agent.train()
            curve.append(row)
            print('eval ' + '  '.join(f'{k} {v}' for k, v in row.items()), flush=True)
            if w:
                for k, v in row.items():
                    if k != 'iter':
                        w.add_scalar(f'eval/{k}', v, (it + 1) * T)
            if args.save:
                stem = pathlib.Path(args.save)
                fileio.write_text(stem.with_name(stem.stem + '_curve.jsonl'), ''.join(json.dumps(r) + '\n' for r in curve))
                net_.save(agent, stem.with_name(f'{stem.stem}-e{it + 1}.npz'))
        if args.save and (it % 100 == 99 or last):
            net_.save(agent, args.save)
            if nfsp:
                net_.save(model, pathlib.Path(args.save).with_name(pathlib.Path(args.save).stem + '_br.npz'))
        if args.save and args.checkpoint_every and (it + 1) % args.checkpoint_every == 0:
            k = (it + 1) // 1000 if (it + 1) % 1000 == 0 else it + 1
            stem = pathlib.Path(args.save)
            net_.save(agent, stem.with_name(f'{stem.stem}-{k}{"k" if (it + 1) % 1000 == 0 else ""}.npz'))
        if out_of_time:
            break
    if w:
        w.close()
    if args.save:
        print(f'saved {args.save}')


if __name__ == '__main__':
    main()
