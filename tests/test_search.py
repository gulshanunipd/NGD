import numpy as np
import pytest
from pydantic import ValidationError
from gengnd.config import ROOT, TargetSpec, load_target
from gengnd.data import FINE as FREQ
from gengnd.geometry.cells import Material, build, decode
from gengnd.optimization import search as S
from gengnd.em.pmm import solve
from gengnd.target import errors, from_response, from_spec, success
from gengnd.validation.robustness import PROFILES, monte_carlo, perturb, pulse
needs_fit = pytest.mark.skipif(not (ROOT / "data/processed/q_model.json").exists(), reason="needs the fitted loss model")

U = [0.5, 0.6, 0.4, 0.5, 0.4, 0.4, 0.5]
CELL = build("nested_srr", decode("nested_srr", U))
T = from_response(FREQ, solve(CELL, Material(), FREQ).s21, Material())


def spec(**k):
    return TargetSpec(name="t", ngd=dict(dict(f_center_ghz=3.0, delay_ns=-3.0), **k))


def test_perfect_design_has_zero_error_and_succeeds():
    j, d, c = errors(T, T.s21)
    assert j == d == c == 0 and success(T, T.s21)
    assert T.band.sum() > 5 and T.tau0 < 0


def test_wrong_design_fails():
    s = solve(build("srr", decode("srr", [0.2] * 7)), Material(), FREQ).s21
    assert not success(T, s)


def test_pack_unpack_roundtrip():
    f, u = S.unpack(S.pack(range(6), np.full((6, 7), 0.3)))
    from gengnd.geometry.cells import UNUSED, USED
    assert list(f) == list(range(6)) and np.allclose(u, np.where(USED, 0.3, UNUSED))     # unused inputs are pinned
    assert S.unpack(np.ones((1, 8)))[0][0] == 5


def test_pareto_rank():
    assert list(S.pareto([[0, 1], [1, 0], [1, 1], [2, 2]])) == [0, 0, 1, 2]


def test_diverse_skips_duplicates():
    u = np.array([[.5] * 7, [.501] * 7, [.9] * 7])
    assert S.diverse([0, 1, 2], [0, 0, 0], u, 3) == [0, 2]
    assert S.diverse([0, 1, 2], [0, 1, 0], u, 3) == [0, 1, 2]


@pytest.mark.parametrize("m", ["sobol", "grid", "ga", "nsga2"])
def test_direct_methods_respect_budget(m):
    assert 0 < len(S.direct(m, T, 24, 0)) <= 24


def test_spec_target_physics():
    if not (ROOT / "data/processed/q_model.json").exists():
        pytest.skip("Q model not fitted")
    t = from_spec(spec())
    assert t.tau0 == pytest.approx(-3e-9, rel=0.02) and FREQ[t.tau.argmin()] == pytest.approx(3e9, abs=5e6)
    with pytest.raises(ValueError, match="out of reach"):
        from_spec(spec(delay_ns=-7.9))
    assert from_spec(spec(max_insertion_loss_db=1)).notes


@pytest.mark.parametrize("bad", [dict(delay_ns=1), dict(f_center_ghz=9), dict(band_mhz=0), dict(f_center_ghz=float("nan")), dict(junk=1)])
def test_bad_targets_rejected(bad):
    with pytest.raises(ValidationError):
        spec(**bad)


def test_loader_rejects_hostile_files(tmp_path):
    p = tmp_path / "a.yaml"
    p.write_text("!!python/object/apply:os.system ['echo hi']")
    with pytest.raises(Exception):
        load_target(p)
    p.write_text("[1,2]")
    with pytest.raises(ValueError):
        load_target(p)
    p.write_text("a: " + "x" * 200000)
    with pytest.raises(ValueError, match="100 kB"):
        load_target(p)


def test_perturbations_bounded():
    q = PROFILES["standard_fr4"]
    for c, m in perturb(CELL, Material(), q, 50):
        assert abs(c.rects[0][0] - CELL.rects[0][0]) <= q["etch_mm"] + 1e-12
        assert abs(m.eps_r - 4.2) <= 0.2 and abs(m.h_mm / 1.6 - 1) <= 0.1 + 1e-12


def test_monte_carlo_summary():
    r, s = monte_carlo(T, CELL, n=6, workers=1)
    assert r["n_ok"] == len(s) == 6 and 0 <= r["pass_rate"] <= 1
    z = monte_carlo(T, CELL, n=6, workers=1)[0]
    assert z == r


def test_pulse_advance_equals_group_delay_for_narrow_band():
    p = pulse(FREQ, T.s21, T.f0, 5e6)
    assert p["advance_ns"] == pytest.approx(-T.tau0 * 1e9, rel=0.05) and p["peak_ratio"] < 1
    d = pulse(FREQ, np.exp(-2j * np.pi * FREQ * 2e-9), 3e9, 5e7)
    assert d["advance_ns"] == pytest.approx(-2, rel=1e-3) and d["envelope_correlation"] < 1.0001
    with pytest.raises(ValueError):
        pulse(FREQ, T.s21, 2.05e9, 3e8)


def test_ideal_curve_matches_closed_form_delay():
    """On a vanishing slab the ideal curve must give tau0 = -2Q(1-T0)/w0 and the closed-form bandwidth."""
    from gengnd.physics import theory
    from gengnd.target import ideal_curve
    from gengnd.physics.ngd import group_delay
    m = Material(3.0, 0.002, 1e-6)
    for t0, q in ((0.1, 60), (0.5, 150)):
        tau = group_delay(FREQ, ideal_curve(3e9, t0, q, m))
        i = int(tau.argmin())
        assert tau[i] == pytest.approx(theory.delay_from_t0(3e9, t0, q), rel=2e-3)
        z = np.flatnonzero(tau < 0)
        w = FREQ[z[-1]] - FREQ[z[0]]
        assert abs(tau[i]) * w == pytest.approx(theory.band_product(t0), rel=0.05)


@needs_fit
def test_random_specifications_are_reproducible_and_in_range(monkeypatch):
    import importlib, sys
    sys.path.insert(0, str(ROOT / "experiments"))
    b = importlib.import_module("05_benchmark")
    monkeypatch.setattr(b, "SET", "spec")
    x, y = b.spec_targets(), b.spec_targets()
    assert len(x) == 24 and all(p[1].f0 == q[1].f0 for p, q in zip(x, y))
    assert all(2.3e9 <= p[1].f0 <= 3.7e9 and p[1].tau0 >= -8.2e-9 and p[1].band.sum() > 4 for p in x)
    monkeypatch.setattr(b, "SET", "specval")
    assert b.spec_targets()[0][1].f0 != x[0][1].f0


def test_external_q_and_weakest_delay_agree():
    from gengnd.physics import theory
    f0, qu, t0 = 3e9, 370., 0.22
    qe = theory.external_q(t0, qu)
    assert theory.weakest_delay(f0, qu, qe) == pytest.approx(-theory.delay_from_t0(f0, t0, qu))


@needs_fit
def test_weak_coupling_warning():
    from gengnd.config import load_target
    from gengnd.target import from_spec
    for n, warn in (("fr4_3ghz", False), ("ro4003c_2p6ghz", True), ("ro4003c_3p0ghz", True), ("ro4003c_3p5ghz", True)):
        notes = from_spec(load_target(ROOT / f"configs/target_{n}.yaml")).notes
        assert any("couples weakly" in q for q in notes) == warn, n
