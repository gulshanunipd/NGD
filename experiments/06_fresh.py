"""Surrogate error on designs drawn after training was frozen, and the measured speed-up.  -> results/fresh.json"""
import json, os, sys, time
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from importlib import import_module
from gengnd import data
from gengnd.config import ROOT
from gengnd.em.pmm import solve
from gengnd.geometry.cells import FAMILIES, Material, pin
from gengnd.geometry.validate import check
from gengnd.models.surrogate import MAT_BOUNDS, Ensemble, features
from gengnd.optimization.search import cell_of


def job(a):
    f, u, m = a
    c = cell_of(f, u)
    if check(c):
        return None
    t = time.perf_counter(); r = solve(c, Material(*m), data.FREQ); w = time.perf_counter() - t
    return (r.s11, r.s21, w) if r.converged else None


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / "experiments"))
    scores = import_module("03_surrogate").scores
    rng = np.random.default_rng(20261226)
    fam = np.repeat([0, 1, 2, 3, 5], 80); n = len(fam)
    U = pin(fam, rng.random((n, 7)))
    lo, hi = np.array(list(MAT_BOUNDS.values())).T
    M = lo + rng.random((n, 3)) * (hi - lo)
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(job, zip(fam, U, M), chunksize=4))
    k = np.array([r is not None for r in R])
    a, b = (np.array([r[i] for r in R if r]) for i in (0, 1))
    fam, X = fam[k], features(fam[k], U[k], M[k])
    E = Ensemble.load(ROOT / "models/surrogate.pt")
    p1, p2, sd, _ = E(X, data.FREQ)
    out = dict(n_drawn=n, n_ok=int(k.sum()), all=scores(data.FREQ, p1, p2, a, b),
               by_family={FAMILIES[i]: dict(n=int((fam == i).sum()), s21_mae=float(np.abs(p2 - b)[fam == i].mean())) for i in sorted(set(fam))})
    # speed: one thread, same 801 frequencies, nothing else in the pool
    S = [job((f, u, m))[2] for f, u, m in list(zip(fam, U[k], M[k]))[::max(1, len(fam) // 25)]]
    B = np.repeat(X, 3, 0)[:1000]
    t = time.perf_counter(); E(B, data.FREQ); tb = (time.perf_counter() - t) / len(B)
    t = time.perf_counter(); [E(X[:1], data.FREQ) for _ in range(20)]; t1 = (time.perf_counter() - t) / 20
    out["speed"] = dict(fullwave_s=float(np.median(S)), n_timed=len(S), surrogate_batch_s=tb, surrogate_single_s=t1,
                        speedup_batch=float(np.median(S)) / tb, speedup_single=float(np.median(S)) / t1)
    json.dump(out, open(ROOT / "results/fresh.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
