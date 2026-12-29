"""Full-wave periodic method of moments for one patterned metal sheet on a dielectric slab.

Time convention exp(+j w t).  Geometry: air | sheet (z=0) | slab h | air.  Normal
incidence from the sheet side, E along y.  Currents use rooftop functions on a
non-uniform tensor mesh aligned with every metal edge.  Reference planes: S11 at
the sheet, S21 from the sheet to the far slab face (no further de-embedding).

The Floquet sum is evaluated in two parts: low-order modes exactly at every
frequency, high-order modes through the fit Z(k,w) = A(k)/(jw) + jw B(k), whose
remainder is O((k0/kt)^4).  The dense sweep uses a residual-controlled reduced basis.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from scipy.constants import c as C0, epsilon_0 as E0, mu_0 as MU0
from ..geometry.cells import Cell, Material

ETA0 = MU0 * C0
VERSION = "pmm-1.0"


@dataclass(frozen=True)
class SolverConfig:
    base_div: int = 28          # largest cell = period / base_div
    edge_cells: int = 2         # cells across the narrowest strip / gap
    modes_per_cell: float = 1.0  # n_max = modes_per_cell * period / smallest cell
    max_modes: int = 160
    low_order: int = 6
    tol: float = 1e-5
    loss_model: str = "constant_tan_d"  # or "conductivity" (matched at f_ref)
    f_ref_hz: float = 2.5e9

    def dict(self):
        return asdict(self)


def eps_c(f, m: Material, cfg: SolverConfig):
    td = m.tan_d if cfg.loss_model == "constant_tan_d" else m.tan_d * cfg.f_ref_hz / f
    return m.eps_r * (1 - 1j * td)


def surface_impedance(f, m: Material):
    """Copper foil of thickness t, current fed from both faces."""
    w = 2 * np.pi * f
    g = (1 + 1j) * np.sqrt(w * MU0 * m.sigma / 2)
    return g / m.sigma / 2 / np.tanh(g * m.t_um * 1e-6 / 2)


def _mode_z(kt2, f, m, cfg):
    """TE and TM sheet impedances 1/(Y_up + Y_down) for transverse wavenumber^2 kt2."""
    w = 2 * np.pi * f
    er = eps_c(f, m, cfg)
    k0 = w / C0
    kz0 = np.sqrt(np.asarray(k0**2 - kt2, complex))
    kz0 = np.where(kz0.imag > 0, -kz0, kz0)
    kz1 = np.sqrt(er * k0**2 - kt2)
    kz1 = np.where(kz1.imag > 0, -kz1, kz1)
    t = np.tan(np.where(np.abs(kz1.imag * m.h_mm * 1e-3) > 30, -30j, kz1 * m.h_mm * 1e-3))
    out = []
    for y0, y1 in ((kz0 / (w * MU0), kz1 / (w * MU0)), (w * E0 / kz0, w * E0 * er / kz1)):
        out.append(1 / (y0 + y1 * (y0 + 1j * y1 * t) / (y1 + 1j * y0 * t)))
    return out


def slab(f, m: Material, cfg: SolverConfig = SolverConfig()):
    """Input admittance at the sheet plane and sheet-to-far-face voltage transfer."""
    f = np.asarray(f, float)
    er = eps_c(f, m, cfg)
    kh = 2 * np.pi * f / C0 * np.sqrt(er) * m.h_mm * 1e-3
    y0, y1 = 1 / ETA0, np.sqrt(er) / ETA0
    t = np.tan(kh)
    return y1 * (y0 + 1j * y1 * t) / (y1 + 1j * y0 * t), 1 / (np.cos(kh) + 1j * y0 / y1 * np.sin(kh))


def sheet_to_s(ys, f, m: Material, cfg: SolverConfig = SolverConfig()):
    """S11, S21 of an equivalent shunt sheet admittance ys on the slab."""
    yin, t = slab(f, m, cfg)
    v = 2 / ETA0 / (1 / ETA0 + yin + ys)
    return v - 1, t * v


def s_to_sheet(s11, f, m: Material, cfg: SolverConfig = SolverConfig()):
    yin, _ = slab(f, m, cfg)
    return 2 / ETA0 / (1 + s11) - 1 / ETA0 - yin


def _lines(edges, P, div, narrow):
    """Mesh lines through all edges, graded: cells next to an edge are the smallest."""
    e = np.unique(np.round(np.r_[-P / 2, edges, P / 2], 9))
    e = e[np.r_[True, np.diff(e) > 1e-6]]
    out = [e[0]]
    hmax = P / div
    for a, b in zip(e[:-1], e[1:]):
        n = max(1, int(np.ceil((b - a) / hmax - 1e-9)))
        if n < narrow:
            n = narrow if (b - a) / narrow > 0.045 else max(1, int((b - a) / 0.045))
        out += list(a + (b - a) * np.arange(1, n + 1) / n)
    return np.array(out)


def mesh(cell: Cell, cfg: SolverConfig):
    P = cell.period_mm
    r = np.array(cell.rects)
    x = _lines(r[:, [0, 2]].ravel(), P, cfg.base_div, cfg.edge_cells)
    ye = np.unique(np.round(np.abs(r[:, [1, 3]].ravel()), 9))
    yp = _lines(np.r_[ye, 0.0], P, cfg.base_div, cfg.edge_cells)
    yp = yp[yp >= -1e-9]
    y = np.r_[-yp[:0:-1], yp]
    xc, yc = (x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2
    metal = np.zeros((len(yc), len(xc)), bool)
    for x0, y0, x1, y1 in cell.rects:
        metal[np.ix_((yc > y0) & (yc < y1), (xc > x0) & (xc < x1))] = True
    return x, y, (~metal if cell.complement else metal)


def _pulse(c, d, k):
    return d * np.sinc(np.outer(k, d) / (2 * np.pi)) * np.exp(1j * np.outer(k, c))


def _roof(x0, dl, dr, k):
    """FT of a triangle with peak 1 at x0 and supports dl, dr (columns), conj kernel exp(+jkx)."""
    kk = k[:, None]
    small = np.abs(kk) < 1e-9
    q = np.where(small, 1.0, kk)

    def ramp(d):  # int_0^d (1-u/d) e^{j q u} du
        z = 1j * q * d
        v = (np.exp(z) - 1 - z) / (z * 1j * q)
        return np.where(small, d / 2, v)
    return np.exp(1j * kk * x0) * (ramp(dr) + np.conj(ramp(dl)))


@dataclass
class Result:
    f: np.ndarray
    s11: np.ndarray
    s21: np.ndarray
    n_unknowns: int
    n_snapshots: int
    residual: float
    converged: bool
    x: np.ndarray = None
    y: np.ndarray = None
    metal: np.ndarray = None
    currents: tuple = None


def solve(cell: Cell, mat: Material, f, cfg: SolverConfig = SolverConfig(), current_at=None) -> Result:
    f = np.asarray(f, float)
    P = cell.period_mm * 1e-3
    x, y, metal = mesh(cell, cfg)
    xm, ym = x * 1e-3, y * 1e-3
    dx, dy = np.diff(xm), np.diff(ym)
    xc, yc = (xm[1:] + xm[:-1]) / 2, (ym[1:] + ym[:-1]) / 2
    nx, ny = len(dx), len(dy)
    # rooftops; interior wrap-around allows metal crossing the period boundary (CSRR)
    jy_i, jy_k = np.nonzero(metal & np.roll(metal, -1, 0))   # (row i -> i+1, col k)
    jx_i, jx_k = np.nonzero(metal & np.roll(metal, -1, 1))   # (row i, col k -> k+1)
    # mirror y -> -y : Jy even, Jx odd.  Keep one representative of each orbit.
    yb = (jy_i + 1) % ny                      # boundary index of the Jy rooftop peak
    ybm = (ny - yb) % ny
    keep_y = yb <= ybm
    wy = np.where(yb == ybm, 1.0, 2.0)[keep_y]
    jy_i, jy_k, yb = jy_i[keep_y], jy_k[keep_y], yb[keep_y]
    keep_x = jx_i < ny - 1 - jx_i
    jx_i, jx_k = jx_i[keep_x], jx_k[keep_x]
    N = len(jy_i) + len(jx_i)
    if len(jy_i) == 0:
        s11, s21 = sheet_to_s(0 * f, f, mat, cfg)
        return Result(f, s11, s21, 0, 0, 0.0, True, x, y, metal)
    M = int(min(cfg.max_modes, np.ceil(cfg.modes_per_cell * P / min(dx.min(), dy.min()))))
    k = 2 * np.pi / P * np.arange(M + 1)
    Xp = _pulse(xc, dx, k)
    Xr = _roof(xm[1:], dx, np.r_[dx[1:], dx[0]], k)
    Yp = _pulse(yc, dy, k)
    Yr = _roof(ym[1:], dy, np.r_[dy[1:], dy[0]], k)
    # symmetrised y transforms: even -> 2 Re (orbit) ; odd -> 2 j Im
    Yr_s = Yr[:, jy_i].real * wy
    Yp_s = 2j * Yp[:, jx_i].imag
    # normalise each basis so its peak total current is 1 over its width
    ny_ = 1 / dx[jy_k]
    nx_ = 1 / dy[jx_i]
    XA, XB = Xp[:, jy_k] * ny_, Xr[:, jx_k] * nx_
    wt = np.ones((M + 1, M + 1))
    wt[1:] *= 2
    wt[:, 1:] *= 2
    kx, ky = np.meshgrid(k, k, indexing="ij")
    kt2 = kx**2 + ky**2
    lowmask = (np.maximum.outer(np.arange(M + 1), np.arange(M + 1)) <= cfg.low_order)
    f1, f2 = f[0], f[-1]
    w1, w2 = 2 * np.pi * f1, 2 * np.pi * f2

    def rows(mx, my):
        """TE and TM projections of all bases for mode lists."""
        fy = XA[mx] * Yr_s[my]
        fx = XB[mx] * Yp_s[my]
        kxm, kym = k[mx], k[my]
        kt = np.sqrt(kxm**2 + kym**2)
        cx = np.where(kt > 0, kxm / np.where(kt > 0, kt, 1), 0.0)[:, None]
        cy = np.where(kt > 0, kym / np.where(kt > 0, kt, 1), 1.0)[:, None]
        return np.hstack([-cx * fy, cy * fx]), np.hstack([cy * fy, cx * fx])

    # High-order modes.  With F = X(m) Y(n) the double sum factorises: contract over m for
    # every column pair, then over n for every row pair, then gather the N x N matrix.
    te1, tm1 = _mode_z(kt2, f1, mat, cfg)
    te2, tm2 = _mode_z(kt2, f2, mat, cfg)
    kd = np.where(kt2 > 0, kt2, 1.0)
    w0 = np.where(lowmask, 0.0, wt) / P**2
    cxx, cyy, cxy = kx**2 / kd * w0, ky**2 / kd * w0, kx * ky / kd * w0

    def fit(z1, z2):                      # z = p/(jw) + jw q through both band edges
        q = (w1 * z1 - w2 * z2) / (1j * (w1**2 - w2**2))
        return 1j * w1 * (z1 - 1j * w1 * q), q
    n1, n2 = len(jy_i), len(jx_i)
    uy, iy = np.unique(yb, return_inverse=True)          # distinct Jy rows
    ux, ix = np.unique(jx_i, return_inverse=True)        # distinct Jx rows
    wrow = np.where(uy == (ny - uy) % ny, 1.0, 2.0)
    RY = Yr[:, (uy - 1) % ny].real * wrow
    RX = 2 * Yp[:, ux].imag
    X1, X2 = Xp / dx, Xr                                 # columns of Jy and Jx

    def block(K, Xa, Xb, Ra, Rb, ra, rb, ca, cb, rot):
        cc = (np.conj(Xa)[:, :, None] * Xb[:, None, :] * rot).real.reshape(M + 1, -1)
        rr = (Ra[:, :, None] * Rb[:, None, :]).reshape(M + 1, -1)
        T = cc.T @ K                                     # (col pairs, n)
        T = (T @ rr).reshape(Xa.shape[1], Xb.shape[1], Ra.shape[1], Rb.shape[1])
        return T[ca[:, None], cb[None], ra[:, None], rb[None]]
    AB = []
    for te, tm in zip(fit(te1, te2), fit(tm1, tm2)):
        Z = np.empty((N, N), complex)
        Z[:n1, :n1] = block(te * cxx + tm * cyy, X1, X1, RY, RY, iy, iy, jy_k, jy_k, 1)
        if n2:
            Z[:n1, n1:] = block((tm - te) * cxy, X1, X2, RY, RX, iy, ix, jy_k, jx_k, 1j) * nx_
            Z[n1:, :n1] = Z[:n1, n1:].T
            Z[n1:, n1:] = block(te * cyy + tm * cxx, X2, X2, RX, RX, ix, ix, jx_k, jx_k, 1) * nx_ * nx_[:, None]
        AB.append(Z)
    A, B = AB
    lx, ly_ = np.nonzero(lowmask)
    UE, UM = rows(lx, ly_)
    U = np.vstack([UE.real, UE.imag, UM.real, UM.imag])
    keep = np.abs(U).max(1) > 1e-14 * np.abs(U).max()
    U = U[keep]
    wl = wt[lx, ly_] / P**2

    def dlow(ff):
        te, tm = _mode_z(kt2[lx, ly_], ff, mat, cfg)
        return np.r_[te * wl, te * wl, tm * wl, tm * wl][keep]

    # conductor loss (mass matrix)
    G = np.zeros((N, N))
    n1 = len(jy_i)
    dyn = np.r_[dy[1:], dy[0]]
    pos = {(i, kk_): q for q, (i, kk_) in enumerate(zip(jy_i, jy_k))}
    for q, (i, kk_) in enumerate(zip(jy_i, jy_k)):
        area = ny_[q]
        G[q, q] += wy[q] * (dy[i] + dyn[i]) / 3 * area
        j = (i + 1) % ny
        r = pos.get((j, kk_))
        if r is not None and r != q:
            v = dyn[i] / 6 * area * 2
            G[q, r] += v
            G[r, q] += v
    # mirror-coupled neighbours: peaks at boundaries b and -b adjacent only if they share a cell
    for q, (i, kk_) in enumerate(zip(jy_i, jy_k)):
        b, bm = yb[q], (ny - yb[q]) % ny
        if b != bm and ((b + 1) % ny == bm or (bm + 1) % ny == b):
            d = dy[b] if (b + 1) % ny == bm else dy[bm]
            G[q, q] += 2 * d / 6 * ny_[q]
    dxn = np.r_[dx[1:], dx[0]]
    pos = {(i, kk_): q for q, (i, kk_) in enumerate(zip(jx_i, jx_k))}
    for q, (i, kk_) in enumerate(zip(jx_i, jx_k)):
        G[n1 + q, n1 + q] += 2 * (dx[kk_] + dxn[kk_]) / 3 * nx_[q]
        r = pos.get((i, (kk_ + 1) % nx))
        if r is not None and r != q:
            v = 2 * dxn[kk_] / 6 * nx_[q]
            G[n1 + q, n1 + r] += v
            G[n1 + r, n1 + q] += v

    # specular excitation: total field without metal is E_y = 1 + Gamma_slab
    v0 = np.r_[XA[0].real * Yr_s[0], np.zeros(len(jx_i))]
    w = 2 * np.pi * f
    zs = surface_impedance(f, mat)
    Dl = np.array([dlow(ff) for ff in f])
    yin, tr = slab(f, mat, cfg)
    e0 = 2 / ETA0 / (1 / ETA0 + yin)

    def full(i):
        return A / (1j * w[i]) + 1j * w[i] * B + zs[i] * G + (U.T * Dl[i]) @ U

    def snap(i):
        return np.linalg.solve(full(i), v0)
    order = [0, len(f) - 1, len(f) // 2]
    Q = np.zeros((N, 0))
    probe = np.unique(np.linspace(0, len(f) - 1, min(len(f), 101)).astype(int))
    nv, done = np.linalg.norm(v0), []
    res = np.inf
    while True:
        for i in order:
            done.append(i)
            s = snap(i)
            for col in (s.real, s.imag):
                for _ in range(2):
                    col = col - Q @ (Q.T @ col)
                n = np.linalg.norm(col)
                if n > 1e-12 * np.linalg.norm(s):
                    Q = np.c_[Q, col / n]
        AQ, BQ, GQ, UQ = A @ Q, B @ Q, G @ Q, U @ Q
        Ar, Br, Gr, vr = Q.T @ AQ, Q.T @ BQ, Q.T @ GQ, Q.T @ v0
        jw = 1j * w[:, None, None]
        nr = Q.shape[1]
        Lr = (Dl @ (UQ[:, :, None] * UQ[:, None, :]).reshape(len(UQ), -1)).reshape(-1, nr, nr)
        c = np.linalg.solve(Ar / jw + jw * Br + zs[:, None, None] * Gr + Lr,
                            np.broadcast_to(vr[:, None], (len(f), nr, 1)))[:, :, 0]
        cp, jp = c[probe], jw[probe, :, 0]
        R = (cp @ AQ.T / jp + jp * (cp @ BQ.T) + zs[probe, None] * (cp @ GQ.T)
             + (Dl[probe] * (cp @ UQ.T)) @ U - v0)
        rn = np.linalg.norm(R, axis=1) / nv
        res = float(rn.max())
        if res < cfg.tol or len(done) >= 24 or Q.shape[1] >= N:
            break
        order = [int(probe[np.argmax(rn)])]
        if order[0] in done:
            break
    jt = (c @ vr) * e0                         # integral of J_y over the cell
    es = -jt / P**2 / (1 / ETA0 + yin)
    etot = e0 + es
    cur = None
    if current_at is not None:
        i = int(np.argmin(np.abs(f - current_at)))
        jj = (Q @ c[i]) * e0[i]
        Jy, Jx = np.zeros((ny, nx), complex), np.zeros((ny, nx), complex)
        for q in range(n1):
            a = jj[q] * ny_[q] / 2
            for b in {yb[q], (ny - yb[q]) % ny}:
                Jy[b - 1, jy_k[q]] += a
                Jy[b % ny, jy_k[q]] += a
        for q in range(len(jx_i)):
            a = jj[n1 + q] * nx_[q] / 2
            for row, sg in ((jx_i[q], 1), (ny - 1 - jx_i[q], -1)):
                Jx[row, jx_k[q]] += sg * a
                Jx[row, (jx_k[q] + 1) % nx] += sg * a
        cur = (Jx, Jy)
    return Result(f, etot - 1, tr * etot, N, len(done), res, bool(res < max(cfg.tol, 1e-3)),
                  x, y, metal, cur)
