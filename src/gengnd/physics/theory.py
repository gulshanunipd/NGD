"""Closed-form single-resonance NGD model for a loss-limited resonant sheet.

A series R-L-C sheet across a line of impedance eta gives S21 = 2Z/(2Z + eta).  At resonance
    T0 = 2R/(2R + eta),   tau0 = -2 Qu (1 - T0)/w0,   Qu = w0 L/R,
and the zero crossings of the delay are |tau0| df = (1 - T0)/(pi sqrt(T0)) apart.
"""
import numpy as np


def t0_from_delay(f0, tau0, qu):
    """On-resonance transmission forced by a wanted delay (s, negative) and the unloaded Q."""
    return 1 - np.abs(tau0) * 2 * np.pi * f0 / (2 * qu)


def delay_from_t0(f0, t0, qu):
    return -2 * qu * (1 - t0) / (2 * np.pi * f0)


def external_q(t0, qu):
    """Qe = 2 w0 L/eta = Qu T0/(1 - T0): the coupling of the shape to the wave, free of loss."""
    return qu * t0 / (1 - t0)


def weakest_delay(f0, qu, qe_max):
    """Smallest |delay| (s, positive) left on a substrate when no shape couples more weakly than qe_max."""
    return 2 * qu ** 2 / (2 * np.pi * f0 * (qu + qe_max))


def notch(f, f0, qu, t0):
    """S21 of the sheet alone, exact for the series RLC."""
    x = 1j * qu * (f / f0 - f0 / f)
    z = (1 + x) * t0 / (1 - t0)          # 2Z/eta with 2R/eta = T0/(1-T0)
    return z / (1 + z)


def band_product(t0):
    return (1 - t0) / (np.pi * np.sqrt(t0))
