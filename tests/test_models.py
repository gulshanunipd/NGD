import numpy as np
import pytest
import torch
from gengnd.config import ROOT
from gengnd.data import FREQ
from gengnd.em.pmm import sheet_to_s, slab
from gengnd.geometry.cells import Material
from gengnd.models import generative as G
from gengnd.models.surrogate import FosterNet, DirectNet, features, predict, slab_t, tau_t
from gengnd.physics.ngd import group_delay, passivity

FT = torch.as_tensor(FREQ, dtype=torch.float32)


def rand_x(n, seed=0):
    r = np.random.default_rng(seed)
    return features(r.integers(0, 6, n), r.random((n, 7)), np.c_[r.uniform(3, 4.8, n), r.uniform(.002, .03, n), r.uniform(.5, 2, n)])


@pytest.mark.parametrize("seed", range(4))
def test_foster_net_is_passive_for_any_weights(seed):
    torch.manual_seed(seed)
    m = FosterNet()
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(2.0)                      # far from any trained state
    a, b = predict(m, torch.as_tensor(rand_x(64, seed)), FT)
    assert passivity(a.numpy(), b.numpy()).min() > -1e-5


def test_foster_net_impulse_response_is_causal():
    """All poles of the element values lie in the left half plane."""
    e = FosterNet().elements(torch.as_tensor(rand_x(32)))
    for v in e.values():
        assert (v > 0).all()


def test_torch_slab_matches_solver():
    x = features([0], np.zeros((1, 7)), [[4.2, 0.02, 1.6]])
    y, t = slab_t(FT[None], torch.as_tensor(x[:, -3:]))
    y0, t0 = slab(FREQ, Material(4.2, 0.02, 1.6))
    assert np.allclose(y[0].numpy(), y0 * 376.730313668, rtol=1e-4) and np.allclose(t[0].numpy(), t0, rtol=1e-4)


def test_direct_net_shapes_and_torch_delay():
    a, b = predict(DirectNet(), torch.as_tensor(rand_x(3)), FT)
    assert a.shape == b.shape == (3, 801)
    s = np.exp(-2j * np.pi * FREQ * 1e-9)
    assert np.allclose(tau_t(torch.as_tensor(FREQ), torch.as_tensor(s)).numpy(), 1.0, atol=1e-3)


@pytest.mark.parametrize("cls", [G.VectorCVAE, G.VectorDiffusion])
def test_generator_sampling_reproducible_and_bounded(cls):
    torch.manual_seed(0)
    g = cls(); c = np.zeros(G.NCOND, np.float32)
    f1, u1, _ = g.sample(c, 20, 3); f2, u2, _ = g.sample(c, 20, 3); f3, u3, _ = g.sample(c, 20, 4)
    assert np.array_equal(u1, u2) and np.array_equal(f1, f2) and not np.array_equal(u1, u3)
    assert u1.min() >= 0 and u1.max() <= 1 and set(f1) <= set(range(6))


def test_mask_samples_symmetric():
    m = G.MaskCVAE().sample(np.zeros(G.NCOND, np.float32), 4)
    assert m.shape == (4, 48, 48) and np.array_equal(m, m[:, ::-1])


def test_descriptor_condition_hides_the_response():
    s = np.exp(1j * np.linspace(0, 1, 801))
    c = G.condition(FREQ, s, 3e9, -2e-9, [[0.5, 0.5, 0.5]], "descriptor")
    assert (c[0, :2 * G.NC] == 0).all() and c[0, 2 * G.NC + 2] == 0 and c[0, 2 * G.NC + 1] != 0


@pytest.mark.skipif(not (ROOT / "models/surrogate.pt").exists(), reason="not trained")
def test_trained_ensemble_against_fresh_fullwave():
    """Designs that are in no dataset: simulated here, compared with the ensemble."""
    from gengnd.em.pmm import solve
    from gengnd.geometry.cells import FAMILIES
    from gengnd.models.surrogate import Ensemble
    from gengnd.optimization.search import cell_of
    r = np.random.default_rng(987)
    fam, U = np.array([0, 1, 1, 2, 3]), r.random((5, 7))
    E = Ensemble.load(ROOT / "models/surrogate.pt")
    _, p, sd, _ = E(features(fam, U, np.tile([4.0, 0.015, 1.2], (5, 1))), FREQ)
    s = np.array([solve(cell_of(f, u), Material(4.0, 0.015, 1.2), FREQ).s21 for f, u in zip(fam, U)])
    assert np.abs(p - s).mean() < 0.04 and (sd >= 0).all()


def test_unused_shape_inputs_cannot_change_a_prediction():
    """A family's unused inputs move no copper; the models must not see them (they once did)."""
    from gengnd.geometry.cells import USED
    r = np.random.default_rng(1)
    fam, u, v = np.repeat(np.arange(6), 5), r.random((30, 7)), r.random((30, 7))
    m = np.tile([4.0, 0.015, 1.2], (30, 1))
    assert np.array_equal(features(fam, u, m), features(fam, np.where(USED[fam], u, v), m))
    f, s, _ = G.VectorCVAE().sample(np.zeros(G.NCOND, np.float32), 200, 0)
    assert (s[~USED[f]] == 0.5).all()


def test_full_two_port_is_a_contraction():
    """All four S-parameters, 0.05 to 20 GHz, random weights: the largest singular value stays at or below one."""
    import sys
    sys.path.insert(0, str(ROOT / "experiments/extended"))
    from passivity import elements, twoport, ys
    f = np.linspace(5e7, 2e10, 150)
    x = rand_x(40, 5)
    for seed in range(3):
        torch.manual_seed(seed)
        m = FosterNet()
        s = twoport(ys(elements(m, x), f), x, f)
        assert np.linalg.svd(s, compute_uv=False).max() <= 1 + 1e-9
        a, b = (v.detach().numpy() for v in m(torch.as_tensor(x), torch.as_tensor(f, dtype=torch.float32)))
        assert np.abs(a - s[..., 0, 0]).max() < 2e-3 and np.abs(b - s[..., 1, 0]).max() < 2e-3
