"""The PolicyTF variants (seq, gnn, opp, mz, moe, coma, mappo): each reads real observations,
alone and as a history window, masks illegal actions, trains its auxiliary
loss, and loads back as the same function; the history window resets on a new game."""
import pytest

torch = pytest.importorskip('torch')
from advsim import net as net_  # noqa: E402
from advsim.history import TURN, History  # noqa: E402
from test_net import observations  # noqa: E402

ARGS = {4: (32, 2, 2, False, True, False, 4), 5: (32, 2, 2, False, True, False), 6: (32, 2, 2, False, True, False, 4),
        7: (32, 2, 2, False, True, False), 8: (32, 2, 2, True, True, False, 3), 9: (32, 2, 2, True, True, False),
        10: (32, 2, 2, False, True, False)}


@pytest.mark.parametrize('arch', sorted(ARGS))
def test_variant(arch, tmp_path):
    torch.manual_seed(arch)
    obs, mask = observations()
    legal = net_.legal_bits(mask)
    net = net_.extra_arch(arch)(*ARGS[arch])
    k = getattr(net, 'HISTORY', 0)
    inputs = [obs] + ([torch.stack([torch.zeros_like(obs)] * (k - 2) + [obs, obs], 1)] if k else [])
    for x in inputs:
        dist, v = net.eval()(x, legal)
        assert dist.probs.shape == (len(obs), 12) and torch.isfinite(v).all()
        assert (dist.probs[~legal] < 1e-6).all()
    keys = getattr(net, 'AUX_KEYS', None)
    if keys is not None:
        n = len(obs)
        aux = {'act': dist.sample(), 'foe_raw': torch.randint(0, 12, (n,)), 'next_obs': obs.flip(0),
               'next_live': torch.rand(n) < 0.7, 'ret': torch.rand(n) * 2 - 1, 'foe_obs': obs.flip(0)}
        _, _, extras = net.train()(obs, legal, opp_action=True, aux={k_: aux[k_] for k_ in keys})
        assert torch.isfinite(extras['aux'])
        extras['aux'].backward()
    path = tmp_path / 'net.npz'
    net_.save(net.eval(), path)
    back = net_.load(path, 'cpu')
    assert type(back) is type(net)
    with torch.no_grad():
        assert torch.allclose(back(inputs[-1], legal)[0].logits, net(inputs[-1], legal)[0].logits, atol=1e-5)


def test_history_window():
    obs, _ = observations(4, 3)
    obs = obs.view(4, 2, -1)
    h = History(4, 3, 'cpu')
    h.update(obs)
    w = h.update(obs).clone()
    assert (w[:, :, :2] == 0).all(), 'the same frame twice is pushed once'
    later = obs.clone()
    later[..., TURN] += 1
    w = h.update(later)
    assert (w[:, :, 1] == obs).all() and (w[:, :, 2] == later).all()
    fresh = obs.clone()
    fresh[0, :, TURN] = 0
    w = h.update(fresh)
    assert (w[0, :, :2] == 0).all() and (w[0, :, 2] == fresh[0]).all(), 'a new game drops the old frames'
