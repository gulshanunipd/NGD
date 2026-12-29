"""Group delay and NGD-band metrics.  Hz, seconds, radians; exp(+jwt)."""
from __future__ import annotations
import numpy as np
from scipy.signal import savgol_filter


def unwrap_phase(s21):
    return np.unwrap(np.angle(s21))


def group_delay(f, s21, method="log", window=9, order=3):
    """tau = -dphi/domega.

    ``log``: -Im(S'/S)/(2 pi), central differences; never touches wrapped phase.
    ``fd`` : central difference of the unwrapped phase (diagnostic).
    ``savgol``: Savitzky-Golay derivative of the unwrapped phase (uniform grid only).
    """
    f, s21 = np.asarray(f, float), np.asarray(s21, complex)
    if method == "log":
        return -np.imag(np.gradient(s21, f, axis=-1, edge_order=2) / s21) / (2 * np.pi)
    phi = np.unwrap(np.angle(s21), axis=-1)
    if method == "fd":
        return -np.gradient(phi, 2 * np.pi * f, axis=-1)
    if method == "savgol":
        d = np.diff(f)
        if np.ptp(d) > 1e-6 * d.mean():
            raise ValueError("savgol needs a uniform frequency grid")
        return -savgol_filter(phi, window, order, deriv=1, delta=2 * np.pi * d.mean(), axis=-1)
    raise ValueError(method)


def db(x, floor=1e-12):
    return 20 * np.log10(np.maximum(np.abs(x), floor))


def bands(f, tau, s21, s11=None, tau_min=0.1e-9, t_min_db=-10.0, rl_min_db=None):
    """Contiguous intervals with tau <= -tau_min and |S21| >= T_min (edges interpolated)."""
    g = np.minimum(-tau_min - tau, 1e-9 * 1.0 * (db(s21) - t_min_db))
    if rl_min_db is not None and s11 is not None:
        g = np.minimum(g, 1e-9 * (-db(s11) - rl_min_db))
    ok = g >= 0
    e = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    out = []
    for a, b in zip(e[::2], e[1::2] - 1):
        if b <= a:
            continue  # a single sample is never a band
        lo = f[a] if a == 0 else f[a - 1] + (f[a] - f[a - 1]) * g[a - 1] / (g[a - 1] - g[a])
        hi = f[b] if b == len(f) - 1 else f[b] + (f[b + 1] - f[b]) * g[b] / (g[b] - g[b + 1])
        out.append((float(lo), float(hi)))
    return out


def metrics(f, s11, s21, tau_min=0.1e-9, t_min_db=-10.0):
    """Figures of merit for the widest usable NGD band; zeros/NaN when none exists."""
    tau = group_delay(f, s21)
    bs = bands(f, tau, s21, s11, tau_min, t_min_db)
    i = int(np.argmin(tau))
    m = dict(tau_min_raw_s=float(tau[i]), f_tau_min_hz=float(f[i]), n_bands=len(bs),
             ngd_bw_hz=0.0, fbw=0.0, f_center_hz=float("nan"), tau_peak_s=float("nan"),
             il_mean_db=float("nan"), il_max_db=float("nan"), rl_min_db=float("nan"), ripple_s=float("nan"))
    if bs:
        lo, hi = max(bs, key=lambda b: b[1] - b[0])
        k = (f >= lo) & (f <= hi)
        il, rl = -db(s21[k]), -db(s11[k])
        m.update(ngd_bw_hz=hi - lo, fbw=2 * (hi - lo) / (hi + lo), f_center_hz=(lo + hi) / 2,
                 tau_peak_s=float(tau[k].min()), il_mean_db=float(il.mean()), il_max_db=float(il.max()),
                 rl_min_db=float(rl.min()), ripple_s=float(np.std(tau[k])))
    return m


def single_resonance_product(t0):
    """|tau0| * df between zero crossings for a lone series-RLC shunt sheet: (1-T0)/(pi sqrt(T0))."""
    t0 = np.asarray(t0, float)
    return (1 - t0) / (np.pi * np.sqrt(t0))


def passivity(s11, s21):
    """Absorbed power fraction; negative values violate passivity."""
    return 1 - np.abs(s11) ** 2 - np.abs(s21) ** 2
