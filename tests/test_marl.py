"""The MARL training modes run through the league trainer: MMD, NFSP (with a
warm start that restores both networks), and the COMA- and MAPPO-style critics."""
import pathlib
import sys

import pytest

torch = pytest.importorskip('torch')
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / d) for d in ('tools', 'tools/train')]
import train_league as tl  # noqa: E402

TINY = ['--device', 'cpu', '--no-compile', '--token-dim', '32', '--tf-layers', '2', '--tf-heads', '2', '--batch', '16',
        '--steps', '8', '--iters', '2', '--minibatch', '64', '--micro', '32', '--eval-every', '0', '--no-amp',
        '--tb', '', '--no-damage']


@pytest.mark.parametrize('extra', [['--algo', 'mmd', '--magnet-every', '1'], ['--arch', 'coma'], ['--arch', 'mappo']])
def test_mode_trains(extra, tmp_path):
    tl.main(TINY + extra + ['--save', str(tmp_path / 'x.npz')])
    assert (tmp_path / 'x.npz').exists()


def test_nfsp_saves_both_and_resumes(tmp_path):
    first = tmp_path / 'n.npz'
    tl.main(TINY + ['--nfsp-eta', '0.5', '--nfsp-capacity', '64', '--nfsp-steps', '2', '--save', str(first)])
    assert first.exists() and (tmp_path / 'n_br.npz').exists()
    tl.main(TINY + ['--nfsp-eta', '0.5', '--nfsp-capacity', '64', '--init', str(first), '--lr', '1e-4',
                    '--save', str(tmp_path / 'm.npz')])
    assert (tmp_path / 'm_br.npz').exists()


def test_reservoir_keeps_whole_rows():
    import torch.nn as nn
    from nfsp import NFSP
    gen = torch.Generator().manual_seed(0)
    r = NFSP(nn.Linear(1, 1), 4, 0.5, 64, 1e-3, False, gen)
    for k in range(50):
        n = 40
        v = torch.arange(n) + 1000 * k
        r.add(v[:, None].repeat(1, 8).to(torch.int32), torch.ones(n, 12, dtype=torch.bool), v)
    assert (r.r_obs == r.r_act[:, None]).all(), 'every stored row is one decision, never a mix'
