"""Tolerance Monte Carlo and time-domain pulse check, both from full-wave responses."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from ..data import FINE, _pin
from ..em.pmm import SolverConfig, solve
from ..geometry.cells import Cell, Material, bias
from ..physics.ngd import bands, group_delay
from ..target import Target, errors, success

# Half-ranges: etch bias (mm per edge), permittivity, relative thickness, loss tangent
PROFILES = {
    "low_loss_laminate": dict(etch_mm=0.02, eps_r=0.05, h_rel=0.075, tan_d=0.0003),
    "standard_fr4": dict(etch_mm=0.03, eps_r=0.20, h_rel=0.10, tan_d=0.003),
}


def _one(a):
    cell, m, f = a
    try:
        r = solve(cell, m, f, SolverConfig())
        return r.s21 if r.converged else None
    except (ValueError, np.linalg.LinAlgError):
        return None


def perturb(cell: Cell, mat: Material, prof: dict, n: int, seed=0):
    """Etch: Gaussian, sigma = half-range/2, clipped at the half-range.  Substrate: uniform."""
    g = np.random.default_rng(seed)
    d = np.clip(g.normal(0, prof["etch_mm"] / 2, n), -prof["etch_mm"], prof["etch_mm"])
    e, h, t = (g.uniform(-1, 1, n) for _ in range(3))
    return [(bias(cell, float(di)), Material(mat.eps_r + ei * prof["eps_r"], max(mat.tan_d + ti * prof["tan_d"], 1e-5),
                                             mat.h_mm * (1 + hi * prof["h_rel"]), mat.sigma, mat.t_um))
            for di, ei, hi, ti in zip(d, e, h, t)]


def monte_carlo(t: Target, cell: Cell, profile="low_loss_laminate", n=30, seed=0, workers=4,
                tau_min=0.1e-9, t_min_db=-20.0):
    jobs = [(c, m, FINE) for c, m in perturb(cell, t.mat, PROFILES[profile], n, seed)]
    _pin()
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            S = list(ex.map(_one, jobs))
    else:
        S = [_one(j) for j in jobs]
    ok = np.array([s for s in S if s is not None])
    tau = group_delay(FINE, ok)
    i0 = int(np.argmin(np.abs(FINE - t.f0)))
    j1, dm, _ = errors(t, ok, tau)
    fmin = FINE[tau.argmin(1)]
    bw = np.array([max([b - a for a, b in bands(FINE, ta, s, None, tau_min, t_min_db)], default=0.0)
                   for ta, s in zip(tau, ok)])
    q = lambda v: dict(p05=float(np.percentile(v, 5)), median=float(np.median(v)), p95=float(np.percentile(v, 95)),
                       worst=float(v.max()))
    return dict(profile=profile, half_ranges=PROFILES[profile], n=n, n_ok=len(ok),
                pass_rate=float(success(t, ok).mean()), delay_error=q(j1), detuning_mhz=q(np.abs(fmin - t.f0) / 1e6),
                peak_delay_ns=dict(p05=float(np.percentile(tau.min(1), 5) * 1e9), median=float(np.median(tau.min(1)) * 1e9),
                                   p95=float(np.percentile(tau.min(1), 95) * 1e9)),
                negative_at_f0_rate=float((tau[:, i0] < 0).mean()),
                bandwidth_mhz=dict(p05=float(np.percentile(bw, 5) / 1e6), median=float(np.median(bw) / 1e6))), ok


def pulse(f, s21, f0, bw_hz, h_mm=0.0):
    """Envelope of a Gaussian pulse after the cell.  bw_hz: -3 dB power bandwidth of the input.

    Returns time (ns), input and output envelopes, peak advance (ns, positive = earlier) and peak ratio.
    The spectrum outside the simulated range must be negligible; this is asserted.
    """
    sig = bw_hz / (2 * np.sqrt(np.log(2)))            # amplitude exp(-(f-f0)^2/(2 sig^2))
    if min(f0 - f[0], f[-1] - f0) < 4 * sig:
        raise ValueError("pulse spectrum leaves the simulated band")
    A = np.exp(-((f - f0) ** 2) / (2 * sig**2))
    df = f[1] - f[0]
    n = 1 << 15
    G = np.zeros(n, complex)
    H = np.zeros(n, complex)
    k = np.round((f - f0) / df).astype(int)
    G[k], H[k] = A, A * s21
    t = np.fft.fftfreq(n, df)                         # ifft grid: dt = 1/(n df)
    a, b = np.abs(np.fft.ifft(G)), np.abs(np.fft.ifft(H))
    o = np.argsort(t)
    t, a, b = t[o], a[o], b[o]

    def peak(y):
        i = int(y.argmax())
        c = np.polyfit(t[i - 2:i + 3] * 1e9, y[i - 2:i + 3] / y[i], 2)
        return -c[1] / (2 * c[0])
    adv = peak(a) - peak(b)
    corr = float(np.corrcoef(a, np.interp(t - adv * 1e-9, t, b))[0, 1])      # shape only: peaks aligned first
    return dict(t_ns=t * 1e9, inp=a / a.max(), out=b / a.max(), advance_ns=float(adv),
                peak_ratio=float(b.max() / a.max()), envelope_correlation=corr)
