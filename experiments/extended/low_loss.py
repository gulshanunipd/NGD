"""Are the three failed RO4003C requests reachable at all?  Direct solver search with coupled and nested rings.  low_loss.py CASE FAMILY SEED"""
import os, sys, json
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import numpy as np
from scipy.optimize import differential_evolution
from gengnd.config import ROOT, load_target
from gengnd.geometry.cells import FAMILIES, PARAMS
from gengnd.geometry.validate import check
from gengnd.em.pmm import solve
from gengnd.optimization.search import cell_of, window, fullwave
from gengnd.physics.ngd import group_delay
from gengnd.target import from_spec, errors
case, fam, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
t = from_spec(load_target(ROOT / f"configs/target_{case}.yaml")); F = FAMILIES.index(fam); n = len(PARAMS[fam])
g = np.arange(max(2e9, t.f0 - .5e9), min(4e9, t.f0 + .5e9) + 1, 2e6)
log = []
def obj(u):
    v = np.full(7, .5); v[:n] = u; c = cell_of(F, v)
    if check(c): return 20.
    r = solve(c, t.mat, g)
    if not r.converged: return 20.
    tau = group_delay(g, r.s21); mag = np.abs(r.s21); i0 = np.argmin(abs(t.f - t.f0)); T = abs(t.s21[i0])
    k = np.flatnonzero((tau[1:-1] < tau[:-2]) & (tau[1:-1] < tau[2:]) & (tau[1:-1] < -.1e-9)) + 1
    if not len(k): return 10.
    # distance of the best notch from the request in frequency, delay and depth
    e = float(min(20 * abs(g[i] / t.f0 - 1) + abs(np.log(tau[i] / t.tau0)) + abs(20 * np.log10(mag[i] / T)) / 6 for i in k))
    if e < .6:
        q = fullwave(t, F, v); j, d, _ = errors(window(t, q.f), q.s21); log.append((float(j), float(d), v.tolist()))
        e = min(e, .3 * float(j) + .1 * float(d))
        if j <= .2 and d <= 1.5: ok.append((float(j), float(d), v.tolist()))
    return e
ok = []
r = differential_evolution(obj, [(0, 1)] * n, popsize=8, maxiter=30, seed=seed, polish=False, init="sobol", callback=lambda x, convergence: len(ok) >= 3)
log.sort()
out = dict(case=case, family=fam, seed=seed, nfev=int(r.nfev), fun=float(r.fun), on_target=len(ok), best=log[:5], hits=sorted(ok)[:5])
json.dump(out, open(ROOT / f"results/extended/low_{case}_{fam}_{seed}.json", "w"), indent=1); print(case, fam, r.nfev, round(float(r.fun), 3), len(ok), log[:1], flush=True)
