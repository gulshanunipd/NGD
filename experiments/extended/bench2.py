"""Larger and stranger benchmarks.  bench2.py run SET WORKERS METHODS | tune WORKERS | report

spec100  100 written specifications (seed 3003), same ranges as in the paper
qscale   the single resonance has 0.6 to 1.6 times the Q the substrate gives, so delay and bandwidth disagree with Eq. (4)
asym     asymmetric notch: one resonance on a reactive background
double   two resonances of a two-branch sheet, 0.15 to 0.45 GHz apart, scored on both notches
outside  substrate outside the training range
"""
import json, os, sys, time
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import numpy as np
import torch
from gengnd import data, splits
from gengnd.config import ROOT
from gengnd.em.pmm import ETA0, slab
from gengnd.geometry.cells import FAMILIES, Material, pin
from gengnd.geometry.validate import check
from gengnd.models import generative as G
from gengnd.models.surrogate import Ensemble, features, tau_t
from gengnd.optimization import search as S
from gengnd.physics import theory
from gengnd.physics.ngd import group_delay
from gengnd.pipeline import norm_mat, shortlist
from gengnd.target import Target, half_depth_band, ideal_curve, unloaded_q
F, K = data.FINE, 20
N = dict(spec100=100, specval=24, qscale=24, asym=24, double=24, outside=24)
SEED = dict(spec100=3003, specval=3002, qscale=3101, asym=3102, double=3103, outside=3104)
def sheet(y, m):
    yin, tr = slab(F, m); return 1 / (1 + y / (1 + yin * ETA0)) * tr * 2 / (1 + yin * ETA0)
@lru_cache(8)
def targets(name):
    rng, out = np.random.default_rng(SEED[name]), []
    while len(out) < N[name]:
        m = Material(rng.uniform(3, 4.8), rng.uniform(.002, .03), rng.uniform(.5, 2)); info = {}
        if name == "outside":
            w = len(out) % 4
            m = [Material(rng.uniform(2.1, 2.9), m.tan_d, m.h_mm), Material(rng.uniform(5, 6.5), m.tan_d, m.h_mm), Material(m.eps_r, rng.uniform(.032, .05), m.h_mm), Material(m.eps_r, m.tan_d, rng.uniform(2.1, 3))][w]; info["out"] = ["eps_low", "eps_high", "loss_high", "h_high"][w]
        f0, t0 = round(rng.uniform(2.3e9, 3.7e9) / 5e5) * 5e5, rng.uniform(.1, .7); q = unloaded_q(m)
        if name == "qscale": info["scale"] = float(np.exp(rng.uniform(np.log(.6), np.log(1.6)))); q *= info["scale"]
        if name in ("asym", "double") and q > 200: continue                 # a second feature on the sharpest substrates is below the grid of a user plot
        if theory.delay_from_t0(f0, t0, q) < -8e-9: continue
        i0 = int(np.abs(F - f0).argmin())
        if name == "asym":
            info["b"] = b = float(rng.choice([-1, 1]) * rng.uniform(.3, 1.0)); g = 1 / t0 - 1
            s = 1 / (1 + 1j * b + g / (1 + 1j * q * (F / f0 - f0 / F))); yin, tr = slab(F, m); s = s * tr * 2 / (1 + yin * ETA0)
        elif name == "double":
            d = rng.uniform(.15e9, .45e9); f1, f2 = f0 - d / 2, f0 + d / 2; t2 = rng.uniform(.1, .7); info.update(f1=f1, f2=f2, t1=t0, t2=t2); s = 1
            y = sum((1 / t - 1) / (1 + 1j * q * (F / c - c / F)) for t, c in ((t0, f1), (t2, f2))); yin, tr = slab(F, m); s = 1 / (1 + y) * tr * 2 / (1 + yin * ETA0)
        else: s = ideal_curve(f0, t0, q, m)
        tau = group_delay(F, s); i0 = int(tau.argmin())
        if name == "double":
            band = np.zeros(len(F), bool)
            for c in (f1, f2):
                j = np.flatnonzero(np.abs(F - c) < 4e7); j = j[tau[j].argmin()]
                if tau[j] < 0: band |= half_depth_band(F, tau, int(j))
        else:
            i0 = i0 if name == "asym" else int(np.abs(F - f0).argmin()); band = half_depth_band(F, tau, i0)
        if tau[i0] > -.3e-9 or tau[i0] < -8.5e-9: continue
        out.append((Target(F, s, tau, float(F[i0]), band, m), info))
    return out
def start(kind, n, rng):
    if kind == "library":
        df, f, _, s = data.read("v1"); t = group_delay(f, s); j = t.argmin(1); k = np.flatnonzero((splits.make(df) == "train") & (t.min(1) < -.5e-9) & (j > 40) & (j < 760))
        return df.family.map({q: i for i, q in enumerate(FAMILIES)}).values[k], df.loc[k, [f"u{i}" for i in range(7)]].values
    fam = np.full(n, 1) if kind == "nested" else rng.integers(0, len(FAMILIES), n); return fam, pin(fam, rng.random((n, 7)))
def gradient(ens, t, fam, u, steps, top, lr=.02):
    """Adam on the differentiable surrogate from the best `top` starts (all networks of the ensemble)."""
    e = S.score(S.surrogate_eval(ens, t, fam, u)); o = np.argsort(e)[:top]; fam, u = fam[o], u[o]
    b = np.flatnonzero(t.band); a, z = max(b[0] - 1, 0), min(b[-1] + 2, len(t.f)); f = torch.as_tensor(t.f[a:z], dtype=torch.float32); st = max(1, (z - a) // 40); f = f[::st]
    s = torch.as_tensor(t.s21[a:z][::st], dtype=torch.complex64); tt = torch.as_tensor(t.tau[a:z][::st] * 1e9, dtype=torch.float32)[1:-1]; m = [t.mat.eps_r, t.mat.tan_d, t.mat.h_mm]
    X = torch.as_tensor(features(fam, u, np.tile(m, (len(u), 1)))); p = torch.logit(X[:, 6:13].clamp(.02, .98)).requires_grad_(True); opt = torch.optim.Adam([p], lr=lr * 5)
    from gengnd.geometry.cells import USED
    use = torch.as_tensor(USED[fam], dtype=torch.float32)
    for _ in range(steps):
        x = torch.cat([X[:, :6], torch.sigmoid(p) * use + .5 * (1 - use), X[:, 13:]], 1); y = torch.stack([q(x, f)[1] for q in ens.models]).mean(0)
        L = ((tau_t(f, y) - tt).abs().mean(1) / tt.abs().mean() + (y - s).abs().mean(1) / s.abs().mean()).sum(); opt.zero_grad(); L.backward(); opt.step()
    with torch.no_grad(): v = (torch.sigmoid(p) * use + .5 * (1 - use)).numpy()
    return np.r_[fam, fam], np.vstack([v, u])
# optimiser settings compared on the validation specifications; every one stays near the model time of diffusion sampling
OPT = dict(opt_a=("random", 1000, "ga", 100, 30), opt_b=("nested", 1000, "ga", 100, 30), opt_c=("library", 0, "ga", 100, 60), opt_d=("library", 0, "ga", 300, 30), opt_e=("nested", 6000, "rank", 0, 0),
           opt_f=("library", 0, "grad", 100, 40), opt_g=("nested", 2000, "grad", 100, 40), opt_h=("library", 0, "grad", 250, 25),
           opt_i=("library", 0, "ga+grad", 200, 20), opt_j=("nested", 2000, "ga+grad", 200, 20))
def work(a):
    name, ti, method = a; torch.set_num_threads(1); t, info = targets(name)[ti]; ens = Ensemble.load(ROOT / "models/surrogate.pt"); rng = np.random.default_rng(1000 + ti); t0 = time.time(); rec = dict(set=name, target=ti, method=method, info=info)
    rs = 0
    if "#" in method: method, rs = method.split("#"); rs = int(rs)        # sampling seed
    ga = None
    if method in OPT:
        kind, n, how, p, q = OPT[method]; fam, u = start(kind, n, rng)
        if how == "ga": o = np.argsort(S.score(S.surrogate_eval(ens, t, fam, u))); fam, u = S.refine(ens, t, fam[o], u[o], gens=q, pop=p, seed=ti)
        elif how == "grad": fam, u = gradient(ens, t, fam, u, q, p)
        elif how == "ga+grad":
            o = np.argsort(S.score(S.surrogate_eval(ens, t, fam, u))); fam, u = S.refine(ens, t, fam[o], u[o], gens=q, pop=p, seed=ti)
            a, b = gradient(ens, t, fam, u, 25, 100, lr=.01); fam, u = np.r_[a, fam], np.vstack([b, u])
    elif method in ("library_nsga2", "random_nsga2"): fam, u = start("library" if method[0] == "l" else "any", 1000, rng); ga = True
    else:
        part = method.rsplit("_", 1)[0]; g = G.load(ROOT / f"models/parts/{part}.pt"); ga = method.endswith("nsga2")
        fam, u, _ = g.sample(G.condition(t.f, t.s21, t.f0, t.tau0, norm_mat(t.mat))[0], 1000, ti + 1000 * rs)
    ok = np.array([not check(S.cell_of(p, q)) for p, q in zip(fam, u)]); fam, u = fam[ok], u[ok]
    fam, u, _, _ = shortlist(ens, t, fam, u, K, seed=ti, refine_=bool(ga)); rec["t_model"] = time.time() - t0; tr = S.Tracker(t, K)
    for p, q in zip(fam, u): tr(p, q)
    rec["log"] = tr.log; rec["t"] = time.time() - t0; return rec
def run(name, workers, methods):
    P = ROOT / f"results/extended/b2_{name}.jsonl"; done = {(r["target"], r["method"]) for r in map(json.loads, open(P))} if P.exists() else set()
    jobs = [(name, i, m) for m in methods for i in range(N[name]) if (i, m) not in done]; t0 = time.time()
    with ProcessPoolExecutor(workers) as ex, open(P, "a") as fh:
        for n, q in enumerate(as_completed([ex.submit(work, j) for j in jobs]), 1):
            fh.write(json.dumps(q.result()) + "\n"); fh.flush()
            if n % 100 == 0: print(name, n, len(jobs), round(time.time() - t0), flush=True)
    print(name, "done", round(time.time() - t0), flush=True)
ok = lambda e: e["J1"] <= .2 and e["dmag"] <= 1.5
def table(name):
    D = {}
    for r in map(json.loads, open(ROOT / f"results/extended/b2_{name}.jsonl")): D.setdefault(r["method"], {})[r["target"]] = r
    return D
if __name__ == "__main__":
    if sys.argv[1] == "run": run(sys.argv[2], int(sys.argv[3]), sys.argv[4].split(","))
    else:
        for n in sys.argv[2:]:
            for m, d in sorted(table(n).items()):
                h = np.array([[ok(e) for e in d[i]["log"]] + [False] * (K - len(d[i]["log"])) for i in sorted(d)]); print(f"{n:9s}{m:26s} n={len(h):3d} met={h.any(1).mean():.3f} top1={h[:, 0].mean():.2f} yield={h.mean():.3f} t_model={np.median([d[i]['t_model'] for i in d]):.1f}")
