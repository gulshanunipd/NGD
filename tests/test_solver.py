import numpy as np
import pytest
from scipy.constants import c as C0
from gengnd.em import pmm
from gengnd.em.pmm import ETA0, SolverConfig, s_to_sheet, sheet_to_s, slab, solve
from gengnd.geometry.cells import FAMILIES, Cell, Material, build, decode
from gengnd.physics.ngd import group_delay, passivity

F = np.linspace(2e9, 4e9, 81)
AIR = Material(1.0, 0.0, 1.6, 5.8e13)


def marcuvitz(w, P, lam):
    """Exact-to-first-order strip grating reactance / eta (Waveguide Handbook, sec. 5.18)."""
    b = np.sin(np.pi * w / 2 / P)
    A = 1 / np.sqrt(1 - (P / lam) ** 2) - 1
    G = .5 * (1 - b * b) ** 2 * (2 * A * (1 - b * b / 4) + 4 * b * b * A * A) / ((1 - b * b / 4) + b * b * A * (1 + b * b / 2 - b**4 / 8) + 2 * A * A * b**6)
    return P / lam * (np.log(1 / b) + G)


def test_bare_slab_airy_formula():
    m = Material(4.2, 0.02, 1.6)
    s11, s21 = sheet_to_s(0, F, m)
    n = np.sqrt(4.2 * (1 - 0.02j)); r = (1 - n) / (1 + n); p = np.exp(-2j * np.pi * F / C0 * n * 1.6e-3)
    assert np.allclose(s21, (1 - r * r) * p / (1 - r * r * p * p), atol=1e-12)
    assert np.allclose(s11, r * (1 - p * p) / (1 - r * r * p * p), atol=1e-12)


@pytest.mark.parametrize("w", [1.0, 2.0, 4.0])
def test_strip_grating_converges_to_marcuvitz(w):
    c = Cell("strip", {}, 12.0, ((-w / 2, -6, w / 2, 6),))
    ex = marcuvitz(w, 12.0, C0 * 1e3 / F)
    e = []
    for cfg in (SolverConfig(), SolverConfig(base_div=80, edge_cells=16, modes_per_cell=1.5, max_modes=600)):
        z = 1 / (s_to_sheet(solve(c, AIR, F, cfg).s11, F, AIR) * ETA0)
        e.append(np.abs(z.imag / ex - 1).max())
    assert e[0] < 0.045 and e[1] < 0.015 and e[1] < e[0]


def test_babinet_duality_in_air():
    """Self-complementary limit: Zs(strips) Zs(slots) = (eta/2)^2.  Slots along x seen by E||y dual strips along y."""
    w = 4.0
    a = solve(Cell("s", {}, 12.0, ((-w / 2, -6, w / 2, 6),)), AIR, F, SolverConfig(edge_cells=8, max_modes=300)).s11
    # dual: metal everywhere except a gap of width w, gap running along x
    b = solve(Cell("s", {}, 12.0, ((-6, -6, 6, -w / 2), (-6, w / 2, 6, 6))), AIR, F, SolverConfig(edge_cells=8, max_modes=300)).s11
    za, zb = 1 / s_to_sheet(a, F, AIR) / ETA0, 1 / s_to_sheet(b, F, AIR) / ETA0
    assert np.allclose(za * zb, 0.25, rtol=0.06)


@pytest.mark.parametrize("fam", FAMILIES)
def test_passive_and_reduced_basis_matches_direct(fam):
    c = build(fam, decode(fam, [0.6] * 7))
    m = Material()
    r = solve(c, m, F)
    assert r.converged and passivity(r.s11, r.s21).min() >= 0
    one = solve(c, m, np.array([F[0], F[37], F[-1]]))       # snapshots at exactly these points
    assert np.allclose(one.s21, r.s21[[0, 37, 80]], atol=1e-6)


def test_lossless_energy_conservation():
    r = solve(build("nested_srr", decode("nested_srr", [0.6] * 7)), Material(4.2, 0.0, 1.6, 5.8e15), F)
    assert np.abs(passivity(r.s11, r.s21)).max() < 2e-4


def test_mesh_convergence_of_resonance():
    f = np.linspace(2e9, 4e9, 801)
    c = build("srr", dict(lx=9, ly=9, w=0.5, g=0.4))
    v = [f[group_delay(f, solve(c, Material(), f, SolverConfig(edge_cells=e, max_modes=300)).s21).argmin()] for e in (2, 4)]
    assert abs(v[0] / v[1] - 1) < 0.01


def test_resonance_scales_with_size():
    """Maxwell scaling: doubling every length halves the frequency (lossless metal)."""
    m1, m2 = Material(4.2, 0.02, 0.8, 5.8e15), Material(4.2, 0.02, 1.6, 5.8e15)
    p = dict(lx=4.5, ly=4.5, w=0.3, g=0.3)
    a = solve(build("srr", p, 6.0), m1, 2 * F).s21
    b = solve(build("srr", {k: 2 * v for k, v in p.items()}, 12.0), m2, F).s21
    assert np.allclose(a, b, atol=1e-4)


def test_empty_cell_is_slab():
    r = solve(Cell("e", {}, 12.0, ((-0.1, -0.1, 0.1, 0.1),)), AIR, F)
    assert np.abs(r.s21 - slab(F, AIR)[1] * (1 + r.s11)).max() < 1e-12 and np.abs(r.s11).max() < 0.01


def test_group_delay_of_sheet_does_not_depend_on_loss_model_at_reference():
    a = pmm.eps_c(2.5e9, Material(), SolverConfig()); b = pmm.eps_c(2.5e9, Material(), SolverConfig(loss_model="conductivity"))
    assert a == b
