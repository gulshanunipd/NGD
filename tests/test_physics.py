import numpy as np
import pytest
from gengnd.physics import theory
from gengnd.physics.ngd import bands, group_delay, metrics, passivity, single_resonance_product

F = np.linspace(2e9, 4e9, 4001)


@pytest.mark.parametrize("method", ["log", "fd", "savgol"])
def test_delay_line_sign_and_value(method):
    s = 0.8 * np.exp(-2j * np.pi * F * 1.7e-9)      # a 1.7 ns line has positive delay under exp(+jwt)
    assert np.allclose(group_delay(F, s, method), 1.7e-9, rtol=2e-4)


@pytest.mark.parametrize("method", ["log", "fd", "savgol"])
def test_rlc_notch_is_negative_and_matches_closed_form(method):
    s = theory.notch(F, 3e9, 50, 0.3)
    t = group_delay(F, s, method)
    i = np.argmin(abs(F - 3e9))
    assert t[i] < 0
    assert t[i] == pytest.approx(theory.delay_from_t0(3e9, 0.3, 50), rel=2e-3)
    assert abs(s[i]) == pytest.approx(0.3, rel=1e-6)


def test_wrapped_phase_would_fail_but_unwrap_does_not():
    s = np.exp(-2j * np.pi * F * 5e-9)
    raw = -np.gradient(np.angle(s), 2 * np.pi * F)
    assert raw.min() < -1e-9                          # spurious NGD from wrapped phase
    assert group_delay(F, s, "fd").min() > 4.9e-9


@pytest.mark.parametrize("t0", [0.1, 0.3, 0.6, 0.85])
def test_delay_bandwidth_product(t0):
    f = np.linspace(2.0e9, 4e9, 40001)
    s = theory.notch(f, 3e9, 80, t0)
    t = group_delay(f, s)
    k = np.flatnonzero(t < 0)
    assert abs(t.min()) * (f[k[-1]] - f[k[0]]) == pytest.approx(single_resonance_product(t0), rel=0.01)


def test_t0_delay_roundtrip():
    assert theory.t0_from_delay(3e9, theory.delay_from_t0(3e9, 0.4, 60), 60) == pytest.approx(0.4)


def test_bands_reject_isolated_samples_and_low_transmission():
    tau = np.full(F.size, 1e-10); tau[100] = -1e-9; tau[1000:1100] = -1e-9
    s = np.ones(F.size, complex); s[1050:1100] = 0.01
    b = bands(F, tau, s)
    assert len(b) == 1
    assert b[0][0] == pytest.approx(F[1000], abs=1e6) and b[0][1] == pytest.approx(F[1049], abs=1e6)


def test_metrics_without_band():
    m = metrics(F, np.zeros(F.size, complex), np.exp(-2j * np.pi * F * 1e-10))
    assert m["ngd_bw_hz"] == 0 and np.isnan(m["f_center_hz"])


def test_savgol_rejects_nonuniform_grid():
    with pytest.raises(ValueError):
        group_delay(np.array([1., 2, 4, 8, 9, 10, 11, 12, 13, 15]), np.ones(10, complex), "savgol")


def test_measured_public_network():
    """scikit-rf ships a simulated ring-slot FSS (two-port): delays from both tools must agree."""
    skrf = pytest.importorskip("skrf")
    import skrf.data as d
    n = d.ring_slot
    s, f = n.s[:, 1, 0], n.f
    assert passivity(n.s[:, 0, 0], s).min() > -0.02
    ref = skrf.Network(f=f, f_unit="hz", s=s[:, None, None]).group_delay[:, 0, 0].real
    assert np.allclose(group_delay(f, s)[2:-2], ref[2:-2], atol=0.03 * np.ptp(ref))


def test_reactive_background_weakens_the_delay():
    """Eq. (8) of the paper against a numerical derivative."""
    f = np.linspace(2.99e9, 3.01e9, 4001)
    q, g, b = 80., 2., .7
    s = 1 / (1 + 1j * b + g / (1 + 1j * q * (f / 3e9 - 3e9 / f)))
    t = group_delay(f, s)[2000]
    assert np.isclose(t, -2 * q / (2 * np.pi * 3e9) * g * (1 + g) / ((1 + g) ** 2 + b ** 2), rtol=1e-3)
