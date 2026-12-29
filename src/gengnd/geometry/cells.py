"""Parameterised planar unit cells.

Every cell is a union of axis-aligned rectangles (mm) in a square period, mirror
symmetric about y = 0.  With the incident field along y this symmetry forbids
cross-polarised scattering at normal incidence, so the cell is a strict two-port.
CSRR cells store the *slot* rectangles and set ``complement=True``.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

FAMILIES = ("srr", "nested_srr", "coupled_srr", "meander", "slot_ring", "csrr")
# Shared 7-D normalised shape vector; its meaning per family is given in PARAMS.
SHAPE_DIM = 7
UNUSED = 0.5                                # value of shape inputs a family does not use
# name -> (low, high) in mm unless marked as ratio
PARAMS: dict[str, list[tuple[str, float, float]]] = {
    "srr": [("lx", 5.0, 10.0), ("ly", 5.0, 10.0), ("w", 0.25, 1.0), ("g", 0.2, 1.2)],
    "nested_srr": [("lx", 6.0, 10.0), ("ly", 6.0, 10.0), ("w", 0.25, 0.8), ("g", 0.2, 1.2),
                   ("s", 0.25, 1.0), ("w2", 0.25, 0.8), ("g2", 0.2, 1.2)],
    "coupled_srr": [("lx", 3.0, 5.4), ("ly", 6.5, 11.0), ("w", 0.25, 0.8), ("g", 0.2, 1.2),
                    ("s", 0.25, 1.2), ("dly", 0.0, 2.5), ("g2", 0.2, 1.2)],
    "meander": [("lx", 2.0, 9.0), ("ly", 6.0, 11.0), ("w", 0.25, 0.6), ("turn", 0.3, 1.0),
                ("depth", 0.2, 1.0)],
    "slot_ring": [("lx", 5.0, 10.0), ("ly", 5.0, 10.0), ("w", 0.5, 1.2), ("g", 0.2, 1.2),
                  ("sl", 0.2, 0.85), ("sw", 0.2, 0.4)],
    "csrr": [("lx", 5.0, 10.0), ("ly", 5.0, 10.0), ("w", 0.3, 1.0), ("g", 0.25, 1.2)],
}
Rect = tuple[float, float, float, float]  # x0, y0, x1, y1


@dataclass(frozen=True)
class Material:
    """Substrate and metal; copper sheet resistance follows from conductivity."""
    eps_r: float = 4.2
    tan_d: float = 0.02
    h_mm: float = 1.6
    sigma: float = 5.8e7
    t_um: float = 35.0


@dataclass(frozen=True)
class Cell:
    family: str
    params: dict
    period_mm: float = 12.0
    rects: tuple[Rect, ...] = field(default=())
    complement: bool = False


USED = np.array([[i < len(PARAMS[f]) for i in range(SHAPE_DIM)] for f in FAMILIES])


def pin(fam, u):
    """Set the inputs a family does not use to UNUSED; they change no copper, so no model may see them vary."""
    return np.where(USED[np.asarray(fam, int)], np.asarray(u, float), UNUSED)


def decode(family: str, u) -> dict:
    """Map a normalised vector in [0,1]^7 to physical parameters."""
    return {n: lo + float(np.clip(v, 0, 1)) * (hi - lo) for (n, lo, hi), v in zip(PARAMS[family], u)}


def encode(family: str, params: dict) -> np.ndarray:
    u = np.full(SHAPE_DIM, UNUSED)
    for i, (n, lo, hi) in enumerate(PARAMS[family]):
        u[i] = (params[n] - lo) / (hi - lo)
    return u


def _ring(cx, lx, ly, w, g, side) -> list[Rect]:
    """Rectangular ring centred at (cx,0), gap g in the left (-1) or right (+1) arm."""
    x0, x1, y0, y1 = cx - lx / 2, cx + lx / 2, -ly / 2, ly / 2
    full = (x0, y0, x0 + w, y1) if side > 0 else (x1 - w, y0, x1, y1)
    gx0, gx1 = (x1 - w, x1) if side > 0 else (x0, x0 + w)
    return [(x0, y1 - w, x1, y1), (x0, y0, x1, y0 + w), full,
            (gx0, y0, gx1, -g / 2), (gx0, g / 2, gx1, y1)]


def build(family: str, params: dict, period_mm: float = 12.0) -> Cell:
    p, comp = params, False
    if family in ("srr", "csrr"):
        r, comp = _ring(0, p["lx"], p["ly"], p["w"], p["g"], 1), family == "csrr"
    elif family == "nested_srr":
        r = _ring(0, p["lx"], p["ly"], p["w"], p["g"], 1)
        d = 2 * (p["w"] + p["s"])
        r += _ring(0, p["lx"] - d, p["ly"] - d, p["w2"], p["g2"], -1)
    elif family == "coupled_srr":
        c = (p["lx"] + p["s"]) / 2
        r = _ring(-c, p["lx"], p["ly"], p["w"], p["g"], -1)
        r += _ring(c, p["lx"], p["ly"] - p["dly"], p["w"], p["g2"], 1)
    elif family == "meander":
        # Vertical strip whose upper and lower halves each contain a square-wave detour.
        w, ly, xL = p["w"], p["ly"], -p["lx"] / 2
        xR = xL + max(p["depth"] * p["lx"], 2 * w + 0.2)
        ya, yb = ly / 2, ly / 2 - p["turn"] * (ly / 2 - 2 * w - 0.4) - w
        half = [(xL, ya - w, xR, ya), (xR - w, yb, xR, ya), (xL, yb, xR, yb + w)]
        r = half + [(a, -d, c, -b) for a, b, c, d in half] + [(xL, -yb - w, xL + w, yb + w)]
    elif family == "slot_ring":
        # Split ring with an inner slot-loaded stub entering from the unbroken arm.
        r = _ring(0, p["lx"], p["ly"], p["w"], p["g"], 1)
        x0 = -p["lx"] / 2 + p["w"]
        L = p["sl"] * (p["lx"] - 2 * p["w"] - 0.4)
        b, s = p["w"], p["sw"]
        r += [(x0, s / 2, x0 + L, s / 2 + b), (x0, -s / 2 - b, x0 + L, -s / 2)]
    else:
        raise ValueError(f"unknown family {family!r}")
    return Cell(family, dict(p), float(period_mm), tuple(tuple(map(float, q)) for q in r), comp)


def bias(cell: Cell, d_mm: float) -> Cell:
    """Uniform etch bias: every drawn edge moves outward by d_mm (metal, or slot for CSRR).

    Edges are moved on the union, not on each rectangle, so overlaps stay overlaps.
    Because rectangles are inflated symmetrically the union inflates correctly.
    """
    r = tuple((a - d_mm, b - d_mm, c + d_mm, d + d_mm) for a, b, c, d in cell.rects)
    return Cell(cell.family, dict(cell.params), cell.period_mm, r, cell.complement)


def raster(cell: Cell, n: int = 48, ss: int = 4) -> np.ndarray:
    """Metal area fraction on an n x n grid, indexed [iy, ix]; supersampled ss times."""
    N = n * ss
    c = (np.arange(N) + 0.5) / N * cell.period_mm - cell.period_mm / 2
    m = np.zeros((N, N))
    for x0, y0, x1, y1 in cell.rects:
        m[np.ix_((c > y0) & (c < y1), (c > x0) & (c < x1))] = 1
    if cell.complement:
        m = 1 - m
    return m.reshape(n, ss, n, ss).mean((1, 3))


def mask_to_cell(mask: np.ndarray, period_mm: float = 12.0) -> Cell:
    """Binary mask -> cell (run-length rectangles).  The mask is symmetrised in y."""
    m = np.asarray(mask) > 0.5
    m = m | m[::-1]
    n = m.shape[0]
    d = period_mm / n
    rects = []
    for iy in range(n):
        e = np.flatnonzero(np.diff(np.r_[0, m[iy].astype(int), 0]))
        for a, b in zip(e[::2], e[1::2]):
            rects.append((a * d - period_mm / 2, iy * d - period_mm / 2,
                          b * d - period_mm / 2, (iy + 1) * d - period_mm / 2))
    return Cell("mask", {"n": n}, period_mm, tuple(rects), False)
