"""Surrogate outside its training range, and adaptation to an unseen topology.  extrap.py sim | finetune SEED | report"""
import os, sys, json
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import copy, numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from gengnd import data, splits
from gengnd.config import ROOT
from gengnd.em.pmm import solve
from gengnd.geometry.cells import FAMILIES, PARAMS, Material, build
from gengnd.geometry.validate import check
from gengnd.models.surrogate import MAT_BOUNDS, NFAM, Ensemble, FosterNet, df_features, fit
sys.path.insert(0, str(ROOT / "experiments")); scores = import_module("03_surrogate").scores; R = ROOT / "results/extended"
LO, HI = np.array(list(MAT_BOUNDS.values())).T
def job(a):
    f, u, m = a; p = {n: lo + v * (hi - lo) for (n, lo, hi), v in zip(PARAMS[FAMILIES[f]], u)}       # no clipping: dimensions may leave their range
    try: c = build(FAMILIES[f], p)
    except ValueError: return None
    if check(c): return None
    r = solve(c, Material(*map(float, m)), data.FREQ); return (r.s11, r.s21) if r.converged else None
def draw(kind, n, rng):
    fam = rng.choice([0, 1, 2], n, p=[.25, .5, .25]); u = rng.random((n, 7)); m = LO + rng.random((n, 3)) * (HI - LO)
    if kind in ("shape10", "shape25"):                                     # every cell has two or more dimensions 0-10 % or 10-25 % of the range outside
        a, b = ((.0, .1), (.1, .25))[kind == "shape25"]
        for i in range(n):
            k = len(PARAMS[FAMILIES[fam[i]]]); 
            for j in rng.choice(k, max(2, k // 2), replace=False): d = rng.uniform(a, b); u[i, j] = 1 + d if rng.random() < .5 else -d
    R_ = dict(eps_low=(0, 2.1, 3), eps_high=(0, 4.8, 6.5), loss_high=(1, .03, .05), h_high=(2, 2, 3), h_low=(2, .25, .5)).get(kind)
    if R_: m[:, R_[0]] = rng.uniform(R_[1], R_[2], n)
    return fam, u, m
def feats(fam, u, m):
    from gengnd.geometry.cells import USED
    return np.hstack([np.eye(NFAM)[fam], np.where(USED[fam], u, .5), (m - LO) / (HI - LO)]).astype(np.float32)
def sim():
    E = Ensemble.load(ROOT / "models/surrogate.pt"); out, ref = {}, None; torch.set_num_threads(2)
    with ProcessPoolExecutor(3) as ex:
        for i, k in enumerate(("inside", "shape10", "shape25", "eps_low", "eps_high", "loss_high", "h_high", "h_low")):
            fam, u, m = draw(k, 260, np.random.default_rng(700 + i)); r = list(ex.map(job, zip(fam, u, m), chunksize=8)); q = np.array([x is not None for x in r]); a, b = (np.array([x[j] for x in r if x]) for j in (0, 1))
            p1, p2, sd, _ = E(feats(fam[q], u[q], m[q]), data.FREQ); s = scores(data.FREQ, p1, p2, a, b); sm = sd.mean(1); er = np.abs(p2 - b).mean(1)
            if k == "inside": ref = sm
            from sklearn.metrics import roc_auc_score
            s.update(spread=float(sm.mean()), auc=float(roc_auc_score(np.r_[np.zeros(len(ref)), np.ones(len(sm))], np.r_[ref, sm]))); out[k] = s; print(k, s["n"], s["n_res"], round(s["s21_mae"], 4), round(s["tau0_err"], 3), round(s["f0_err_mhz"], 1), round(s["auc"], 2), flush=True)
    json.dump(out, open(R / "extrap.json", "w"), indent=1)
def finetune(seed):
    """The slotted ring, unseen so far: n labelled cells, starting from the trained ensemble or from nothing."""
    torch.set_num_threads(1); S3 = import_module("03_surrogate"); df, f, a, b, sp, X = S3.setup(); o = np.random.default_rng(seed).permutation(np.flatnonzero(sp == "ood")); te, va, pool = o[:250], o[250:300], o[300:]; X = X.copy(); out = []
    for n in (25, 50, 100, 200):
        for how in ("adapted", "scratch"):
            ms = []
            for i in range(3):
                torch.manual_seed(seed * 10 + i); m = copy.deepcopy(Ensemble.load(ROOT / "models/surrogate.pt").models[i]) if how == "adapted" else FosterNet(4); tr = pool[:n]
                if how == "adapted":                                    # start the unused output head from the head of the plain split ring
                    w = 15; L = m.enc.net[-1]; s, d = FAMILIES.index("srr"), FAMILIES.index("slot_ring")
                    with torch.no_grad(): L.weight[d * w:(d + 1) * w] = L.weight[s * w:(s + 1) * w]; L.bias[d * w:(d + 1) * w] = L.bias[s * w:(s + 1) * w]
                m, _ = fit(m, X[tr], a[tr], b[tr], f, X[va], a[va], b[va], epochs=int(min(600, 24000 / n)) // (2 if how == "adapted" else 1), lr=3e-4 if how == "adapted" else 1e-3, bs=16, seed=seed * 10 + i, patience=80); ms.append(m)
            p1, p2, _, _ = Ensemble(ms)(X[te], f); s = scores(f, p1, p2, a[te], b[te], boot=1); out.append(dict(seed=seed, n=n, how=how, **{k: s[k] for k in ("s21_mae", "tau0_err", "f0_err_mhz", "n_res")})); print(out[-1], flush=True)
    json.dump(out, open(R / f"finetune_{seed}.json", "w"), indent=1)
if __name__ == "__main__": sim() if sys.argv[1] == "sim" else finetune(int(sys.argv[2]))
