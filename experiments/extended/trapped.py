"""A ring with two unequal gaps: its circulating mode decouples as the gaps become equal.  -> results/extended/trapped.json

The topology is outside the six families.  It shows that Qe,max belongs to a set of shapes, and it meets the RO4003C requests.
"""
import os, sys, json
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import numpy as np
sys.path.insert(0, "experiments/extended")
from concurrent.futures import ProcessPoolExecutor
from gengnd.config import ROOT, load_target
from gengnd.em.adapters import FINE
from gengnd.em.pmm import ETA0, s_to_sheet, slab, solve
from gengnd.geometry.cells import Cell, Material
from gengnd.geometry.validate import check
from gengnd.physics.ngd import group_delay
from gengnd.physics.theory import t0_from_delay
from gengnd.target import from_spec, errors, unloaded_q
RO = Material(3.55, .0021, 1.524)
def cell(a, k=1., g=.4, w=.6, l=11.):
    """a: relative gap difference; k: common scale of ring and period."""
    x, y, p = l * k / 2, l * k / 2, {}; R = [(-x, y - w, x, y), (-x, -y, x, -y + w)]
    for sx, gg in ((-1, g * (1 + a)), (1, g * (1 - a))):
        x0, x1 = (-x, -x + w) if sx < 0 else (x - w, x); R += [(x0, -y, x1, -gg / 2), (x0, gg / 2, x1, y)]; p["g1" if sx < 0 else "g2"] = gg
    return Cell("double_split", dict(l=l * k, w=w, **p), 12. * k, tuple(R))
def minima(c, m, f, cfg=None):
    r = solve(c, m, f, cfg) if cfg else solve(c, m, f); yin, tr = slab(f, m); s = r.s21 / (tr * 2 / (1 + yin * ETA0)); t = group_delay(f, s)
    i = int(t.argmin()); t0 = abs(s[i]); q = -t[i] * np.pi * f[i] / (1 - t0)
    return dict(f0=float(f[i] / 1e9), t0=float(t0), tau_ns=float(t[i] * 1e9), qu=float(q), qe=float(q * t0 / (1 - t0)))
def locate(c, m, lo=1.8e9, hi=5e9):
    d = minima(c, m, np.arange(lo, hi, 1e6)); return minima(c, m, np.arange(d["f0"] * 1e9 - 3e7, d["f0"] * 1e9 + 3e7, 1e5))
def one(a): d = locate(cell(a), RO); return dict(asym=a, f0=d["f0"], tau_ns=d["tau_ns"], t=d["t0"], **quality(cell(a), RO, d["f0"] * 1e9))
def solve_g(c, m, f, d0=.03): import graded; return graded.solve(c, m, f, d0 * c.period_mm / 12, .45 * c.period_mm / 12)
def quality(c, m, f0):
    """Qu and Qe read from the sheet conductance, which a reactive background does not disturb."""
    f = np.arange(f0 - 3e7, f0 + 3e7, 1e5); r = solve_g(c, m, f); y = (1 / (1 / ETA0) * s_to_sheet(r.s11, f, m)).real; i = int(y.argmax()); h = f[y > y[i] / 2]; q = f[i] / (h[-1] - h[0] + 1e5); return dict(qu=float(q), qe=float(2 * q / y[i]))
def design(arg):
    """Scale and gap difference are iterated on the edge-graded mesh until frequency and peak delay agree with the request."""
    n, wd = arg; t = from_spec(load_target(ROOT / f"configs/target_{n}.yaml")); qu = unloaded_q(t.mat); T = t0_from_delay(t.f0, t.tau0, qu)
    k0 = np.abs(t.f - t.f0) <= .12e9; w = t.__class__(t.f[k0], t.s21[k0], t.tau[k0], t.f0, t.band[k0], t.mat); st = json.loads((ROOT / "results/extended/trapped_v1.json").read_text())["designs"][n]["hist"][-1]; a, k, H = st["a"], st["k"], []
    for it in range(14):
        c = cell(a, k, w=wd); r = solve_g(c, t.mat, w.f); q = group_delay(w.f, r.s21); i = int(q.argmin()); j, m, _ = errors(w, r.s21); H.append(dict(a=a, k=k, J1=float(j), dmag=float(m), f0=float(w.f[i] / 1e9), tau_ns=float(q[i] * 1e9), rules=[e for e in check(c) if e != "CONNECTIVITY"]))
        if j <= .06: break
        if it == 13: break
        k *= float(w.f[i] / t.f0); a = float(np.clip(a * np.clip(abs(q[i] / t.tau0) ** -.5, .6, 1.6), .005, .75))
    H[-1].update(quality(c, t.mat, t.f0)); fine = solve_g(c, t.mat, w.f, .018); j, m, _ = errors(w, fine.s21)
    return f"{n}|{wd}", dict(w=wd, period=12 * k, params=c.params, f0=t.f0 / 1e9, tau0=t.tau0 * 1e9, qe_needed=float(qu * T / (1 - T)), hist=H, finer=dict(J1=float(j), dmag=float(m)))
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        S = list(ex.map(one, [.45, .3, .2, .15, .1, .07, .05])); [print(s) for s in S]
        D = dict(ex.map(design, [(n, w) for n in ("ro4003c_2p6ghz", "ro4003c_3p0ghz", "ro4003c_3p5ghz") for w in (.6, 1.2, 2.)]))
    json.dump(dict(sweep=S, designs=D), open(ROOT / "results/extended/trapped.json", "w"), indent=1)
    for n, d in D.items(): print(n, round(d["period"], 3), d["params"], round(d["qe_needed"]), len(d["hist"]), {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d["hist"][-1].items()}, d["finer"])
