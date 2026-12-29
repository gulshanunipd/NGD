"""Turns a user specification, or a reference response, into the curve that designs are scored on."""
from __future__ import annotations
import json
from dataclasses import dataclass
import numpy as np
from .config import ROOT, TargetSpec
from .data import FINE
from .em.pmm import ETA0, slab
from .geometry.cells import Material
from .physics.ngd import db, group_delay
from .physics import theory

QFIT = ROOT / "data/processed/q_model.json"


@dataclass
class Target:
    f: np.ndarray          # full grid
    s21: np.ndarray        # wanted complex S21
    tau: np.ndarray        # s
    f0: float
    band: np.ndarray       # boolean, B*
    mat: Material
    spec: dict | None = None
    notes: tuple = ()

    @property
    def tau0(self):
        return float(self.tau[np.argmin(np.abs(self.f - self.f0))])

    @property
    def t0_db(self):
        return float(db(self.s21[np.argmin(np.abs(self.f - self.f0))]))


def half_depth_band(f, tau, i0):
    k = tau <= 0.5 * tau[i0]
    a = b = i0
    while a > 0 and k[a - 1]:
        a -= 1
    while b < len(f) - 1 and k[b + 1]:
        b += 1
    m = np.zeros(len(f), bool)
    m[a:b + 1] = True
    return m


def from_response(f, s21, mat: Material) -> Target:
    tau = group_delay(f, s21)
    i = int(np.argmin(tau))
    if f[1] - f[0] > 1.0e6:
        raise ValueError("targets need a grid of 1 MHz or finer; use data.densify")
    return Target(f, s21, tau, float(f[i]), half_depth_band(f, tau, i), mat)


def unloaded_q(mat: Material) -> float:
    """Loss-limited Q from the regression fitted to the simulated training cells."""
    c = json.loads(QFIT.read_text())["coef"]
    return 1 / (c[0] + mat.tan_d * (c[1] + c[2] * mat.eps_r + c[3] * mat.h_mm))


def ideal_curve(f0, t0, q, m: Material):
    """Response of one loss-limited resonance on the bare slab, on the FINE grid."""
    yin, tr = slab(FINE, m)
    return theory.notch(FINE, f0, q, t0) * tr * 2 / (1 + yin * ETA0)


def from_spec(spec: TargetSpec) -> Target:
    n = spec.ngd
    m = Material(spec.material.eps_r, spec.material.tan_d, spec.material.h_mm,
                 spec.material.sigma_s_per_m, spec.material.metal_um)
    f0, tau0, q = n.f_center_ghz * 1e9, n.delay_ns * 1e-9, unloaded_q(m)
    t0 = theory.t0_from_delay(f0, tau0, q)
    notes = []
    if t0 < 0.03:
        lim = theory.delay_from_t0(f0, 0.03, q)
        raise ValueError(f"A delay of {n.delay_ns:g} ns is out of reach on this substrate: its loss limits a single "
                         f"resonance to about {lim * 1e9:.1f} ns at {n.f_center_ghz:g} GHz. Ask for a smaller delay "
                         f"or choose a lower loss tangent.")
    qm = json.loads(QFIT.read_text())["qe_max"]
    if theory.external_q(t0, q) > 1.25 * qm:         # the acceptance tolerances leave some room above the limit
        notes.append(f"No cell in the training library couples weakly enough for so small a delay on this low-loss substrate. "
                     f"Expect about {theory.weakest_delay(f0, q, qm) * 1e9:.1f} ns or more in magnitude at "
                     f"{n.f_center_ghz:g} GHz. A higher loss tangent brings smaller delays within reach, so this "
                     f"search will probably miss. A different cell shape may still do it.")
    s21 = ideal_curve(f0, t0, q, m)
    tau = group_delay(FINE, s21)
    il = -float(db(s21[np.argmin(abs(FINE - f0))]))
    if il > n.max_insertion_loss_db:
        notes.append(f"Physics forces about {il:.1f} dB insertion loss for this delay on this substrate, above your "
                     f"{n.max_insertion_loss_db:g} dB limit. Reduce the delay or accept more loss.")
    zc = theory.band_product(t0) / abs(tau0)
    if n.band_mhz * 1e6 > zc:
        notes.append(f"One resonance gives negative delay over about {zc / 1e6:.0f} MHz, less than the "
                     f"{n.band_mhz:g} MHz requested.")
    band = np.abs(FINE - f0) <= n.band_mhz * 5e5 + 1
    return Target(FINE, s21, tau, f0, band, m, spec.model_dump(), tuple(notes))


# --- scoring -----------------------------------------------------------------
DELAY_TOL, MAG_TOL_DB = 0.20, 1.5      # fixed before any inverse-design run


def errors(t: Target, s21, tau=None):
    """Normalised delay error J1, mean |dB| error, complex error.  s21: (..., N) on the full grid."""
    tau = group_delay(t.f, s21) if tau is None else tau
    b = t.band
    j1 = np.abs(tau[..., b] - t.tau[b]).mean(-1) / np.abs(t.tau[b]).mean()
    dm = np.abs(db(s21[..., b]) - db(t.s21[b])).mean(-1)
    ce = np.abs(s21[..., b] - t.s21[b]).mean(-1) / np.abs(t.s21[b]).mean()
    return j1, dm, ce


def success(t: Target, s21):
    j1, dm, _ = errors(t, s21)
    return (j1 <= DELAY_TOL) & (dm <= MAG_TOL_DB)


def objectives(t: Target, s11, s21, rl_min_db=0.0):
    """J1..J4 of the SRS for arrays of responses."""
    b = t.band
    tau = group_delay(t.f, s21)
    j1, dm, ce = errors(t, s21, tau)
    return dict(J1_delay=j1, dmag_db=dm, cplx=ce, J2_il_db=(-db(s21[..., b])).mean(-1),
                J3_rl_short_db=np.maximum(0, rl_min_db + db(s11[..., b])).mean(-1),
                J4_ripple_ns=np.std(tau[..., b], axis=-1) * 1e9)
