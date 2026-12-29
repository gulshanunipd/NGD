"""Largest external Q reachable inside the design space, found by direct search with the solver.  -> results/extended/qe_<family>.json"""
import os, sys, json
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import numpy as np
from scipy.optimize import differential_evolution
from gengnd.config import ROOT
from gengnd.em.pmm import ETA0, SolverConfig, slab, solve
from gengnd.geometry.cells import FAMILIES, PARAMS, Material
from gengnd.geometry.validate import check
from gengnd.optimization.search import cell_of
from gengnd.physics.ngd import group_delay
fam = sys.argv[1]; F = FAMILIES.index(fam); n = len(PARAMS[fam])
m = Material(3.55, 0.0021, 1.524)
f = np.linspace(2.05e9, 3.95e9, 3801)
def qe(u):
    v = np.full(7, .5); v[:n] = u; c = cell_of(F, v)
    if check(c): return 0., None
    r = solve(c, m, f)
    if not r.converged: return 0., None
    yin, tr = slab(f, m); s = r.s21 / (tr * 2 / (1 + yin * ETA0)); t = group_delay(f, s); best = (0., None)
    for i in np.flatnonzero((t[1:-1] < t[:-2]) & (t[1:-1] < t[2:]) & (t[1:-1] < -.05e-9)) + 1:
        t0 = abs(s[i])
        if t0 >= .999: continue
        q = -t[i] * np.pi * f[i] / (1 - t0); e = q * t0 / (1 - t0)
        if q < 600 and e > best[0]: best = (float(e), dict(f=float(f[i]), t0=float(t0), qu=float(q), tau_ns=float(t[i] * 1e9)))
    return best
log = []
def obj(u):
    e, d = qe(u); log.append((e, list(map(float, u)), d)); return -np.log(e + 1)
differential_evolution(obj, [(0, 1)] * n, popsize=max(3, 60 // n), maxiter=22, seed=0, polish=False, init="sobol")
log.sort(key=lambda q: -q[0])
json.dump(dict(n=len(log), best=log[:20]), open(ROOT / f"results/extended/qe_{fam}.json", "w"), indent=1)
print(fam, len(log), [(round(e), d) for e, _, d in log[:3]], log[0][1], flush=True)
