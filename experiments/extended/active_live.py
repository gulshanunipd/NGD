"""Active learning on cells that are not in the dataset, scored on the 397 fresh cells.  active_live.py pool | part STRATEGY SEED | report

A pool of new random cells is drawn without labels.  A label is a new full-wave run, made only when a strategy asks for it.
"""
import os, sys, json
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import numpy as np, torch
from importlib import import_module
from gengnd import data
from gengnd.config import ROOT
from gengnd.em.pmm import solve
from gengnd.geometry.cells import FAMILIES, Material, pin
from gengnd.geometry.validate import check
from gengnd.models.surrogate import MAT_BOUNDS, Ensemble, FosterNet, features, fit
from gengnd.optimization.search import cell_of
sys.path.insert(0, str(ROOT / "experiments")); scores = import_module("03_surrogate").scores; R = ROOT / "results/extended"; LO, HI = np.array(list(MAT_BOUNDS.values())).T
def draw(n, seed):
    g = np.random.default_rng(seed); fam = g.choice([0, 1, 2, 3, 5], n); u = pin(fam, g.random((n, 7))); m = LO + g.random((n, 3)) * (HI - LO); ok = np.array([not check(cell_of(a, b)) for a, b in zip(fam, u)]); return fam[ok], u[ok], m[ok]
def label(fam, u, m):
    r = [solve(cell_of(a, b), Material(*map(float, c)), data.FREQ) for a, b, c in zip(fam, u, m)]; return np.array([q.s11 for q in r], np.complex64), np.array([q.s21 for q in r], np.complex64)
def fresh():
    g = np.random.default_rng(20261226); fam = np.repeat([0, 1, 2, 3, 5], 80); n = len(fam); u = pin(fam, g.random((n, 7))); m = LO + g.random((n, 3)) * (HI - LO); ok = np.array([not check(cell_of(a, b)) for a, b in zip(fam, u)]); return fam[ok], u[ok], m[ok]
def part(strategy, seed):
    torch.set_num_threads(1); fam, u, m = draw(4500, 9000 + seed); X = features(fam, u, m); T = np.load(R / "fresh_labels.npz"); V = np.load(R / "live_val.npz"); g = np.random.default_rng(seed); have = list(range(400)); A, B = label(fam[have], u[have], m[have]); out = []
    for r in range(4):
        ms = []
        for i in range(3):
            torch.manual_seed(100 * seed + i); q, _ = fit(FosterNet(4), X[have], A, B, data.FREQ, V["X"], V["a"], V["b"], epochs=90, lr=1e-3, bs=32, seed=100 * seed + i); ms.append(q)
        E = Ensemble(ms); p1, p2, _, _ = E(T["X"], data.FREQ); s = scores(data.FREQ, p1, p2, T["a"], T["b"], boot=1); out.append(dict(strategy=strategy, seed=seed, n=len(have), **{k: s[k] for k in ("s21_mae", "gd_mae_ns", "tau0_err")})); print(out[-1], flush=True)
        if r == 3: break
        rest = np.setdiff1d(np.arange(len(X)), have)
        if strategy == "random": new = g.choice(rest, 200, replace=False)
        else: v = E(X[rest], data.FREQ[::4])[2].mean(1); new = g.choice(rest[np.argsort(-v)[:400]], 200, replace=False)
        a, b = label(fam[new], u[new], m[new]); A, B, have = np.vstack([A, a]), np.vstack([B, b]), have + list(new)
    json.dump(out, open(R / f"live_{strategy}_{seed}.json", "w"))
if __name__ == "__main__":
    if sys.argv[1] == "pool":
        fam, u, m = fresh(); a, b = label(fam, u, m); np.savez(R / "fresh_labels.npz", X=features(fam, u, m), a=a, b=b); print(len(a)); fam, u, m = (q[:150] for q in draw(400, 8888)); a, b = label(fam, u, m); np.savez(R / "live_val.npz", X=features(fam, u, m), a=a, b=b)
    else: part(sys.argv[2], int(sys.argv[3]))
