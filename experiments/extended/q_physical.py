"""Separate dielectric and conductor Q, cross-family and out-of-range checks of the substrate regression.  -> results/extended/q_physical.json

1/Qu = 1/Qc + p tan d.   p: dielectric share of the electric energy of a sheet on a slab of finite thickness,
p = eps F/(2 + (eps - 1) F),  F = 1 - exp(-h/d) (F -> 1: half space).   1/Qc = a sqrt(f/3 GHz) / w_min.
"""
import os, json
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import least_squares
from gengnd import data
from gengnd.config import ROOT
from gengnd.em.pmm import ETA0, slab, solve
from gengnd.geometry.cells import FAMILIES, Material
from gengnd.optimization.search import cell_of
from gengnd.physics.ngd import group_delay
def qu(c, m, f0):
    f = np.arange(f0 * .93, f0 * 1.07, 2e5); r = solve(c, m, f); yin, tr = slab(f, m); s = r.s21 / (tr * 2 / (1 + yin * ETA0)); t = group_delay(f, s); i = int(t.argmin())
    return -t[i] * np.pi * f[i] / (1 - abs(s[i])) if 0 < i < len(f) - 1 else np.nan
def split(a):
    fam, u, e, t, h, f0 = a; c = cell_of(FAMILIES.index(fam), np.array(u))
    return [qu(c, Material(e, t, h), f0), qu(c, Material(e, t, h, sigma=5.8e12), f0), qu(c, Material(e, 1e-7, h), f0)]
def outside(a):
    fam, u, e, t, h, f0 = a; return qu(cell_of(FAMILIES.index(fam), np.array(u)), Material(e, t, h), f0)
if __name__ == "__main__":
    z = np.load(data.PROC / "resonances.npz", allow_pickle=True); d = data.read("v1")[0].loc[z["idx"]].reset_index(drop=True); q, f0, sp, fam = z["q"], z["f0"], z["split"], z["fam"]
    from gengnd.geometry.cells import PARAMS, decode
    wm = np.array([min(v for k, v in decode(a, u).items() if k in ("w", "w2")) for a, u in zip(fam, d[[f"u{i}" for i in range(7)]].values)])
    E, T, H = d.eps_r.values, d.tan_d.values, d.h_mm.values
    lin = lambda E, T, H: np.c_[np.ones(len(E)), T, T * E, T * H]
    def flin(k): c = np.linalg.lstsq(lin(E, T, H)[k], 1 / q[k], rcond=None)[0]; return (lambda E, T, H, f, w: 1 / (lin(E, T, H) @ c)), c
    def fphys(k):
        g = lambda p, E, T, H, f, w: p[0] * 1e-3 * np.sqrt(f / 3e9) / w + T * E * (1 - np.exp(-H / p[1])) / (2 + (E - 1) * (1 - np.exp(-H / p[1])))
        r = least_squares(lambda p: np.log(g(p, E[k], T[k], H[k], f0[k], wm[k]) * q[k]), [.4, .5]); return (lambda *a: 1 / g(r.x, *a)), r.x
    err = lambda m, k: np.abs(m(E[k], T[k], H[k], f0[k], wm[k]) / q[k] - 1); s = lambda e: dict(n=len(e), median=float(np.median(e)), mean=float(e.mean()), p90=float(np.percentile(e, 90)))
    tr, te = sp == "train", sp == "test"; out = dict(test={}, lofo={}, outside={}); L, cl = flin(tr); Pm, cp = fphys(tr)
    out["coef_phys"] = cp.tolist(); out["test"] = dict(linear=s(err(L, te)), physical=s(err(Pm, te)))
    for a in sorted(set(fam)):
        k = (fam != a); out["lofo"][a] = dict(linear=s(err(flin(k)[0], fam == a)), physical=s(err(fphys(k)[0], fam == a)), coef=flin(k)[1].tolist(), n_other=int(k.sum()))
    rng = np.random.default_rng(5); pick = rng.choice(np.flatnonzero(te), 80, replace=False); rows = lambda I, E_=None, T_=None, H_=None: [(fam[i], d.loc[i, [f"u{j}" for j in range(7)]].tolist(), *(float(v) for v in (E[i] if E_ is None else E_[n], T[i] if T_ is None else T_[n], H[i] if H_ is None else H_[n])), float(f0[i] * (1 if E_ is None else np.sqrt((1 + E[i]) / (1 + E_[n]))))) for n, i in enumerate(I)]
    with ProcessPoolExecutor(3) as ex:
        R = np.array(list(ex.map(split, rows(pick)))); k = np.isfinite(R).all(1); sumr = 1 / (1 / R[k, 1] + 1 / R[k, 2]) / R[k, 0]
        out["split"] = dict(n=int(k.sum()), sum_rule_pct=np.percentile(sumr, [5, 50, 95]).tolist(), qd=float(np.median(R[k, 1])), qc=float(np.median(R[k, 2])), qc_range=np.percentile(R[k, 2], [5, 95]).tolist(), cond_share=np.percentile(R[k, 0] / R[k, 2], [5, 50, 95]).tolist())
        for n, kw in dict(eps_low=dict(E_=rng.uniform(2.1, 3, 60)), eps_high=dict(E_=rng.uniform(4.8, 7, 60)), loss_high=dict(T_=rng.uniform(.03, .06, 60)), h_high=dict(H_=rng.uniform(2, 3.2, 60)), h_low=dict(H_=rng.uniform(.2, .5, 60))).items():
            I = rng.choice(np.flatnonzero(te & (f0 > 2.3e9) & (f0 < 3.7e9)), 60, replace=False); J = rows(I, **kw)
            if "H_" in kw: J = [(*j[:5], j[5]) for j in J]
            v = np.array(list(ex.map(outside, J))); g = np.isfinite(v) & (v > 5) & (v < 900); A = np.array([j[2:6] for j in J])[g].T; W = wm[I][g]
            out["outside"][n] = {a: s(np.abs(m(*A, W) / v[g] - 1)) for a, m in (("linear", L), ("physical", Pm))}
    json.dump(out, open(ROOT / "results/extended/q_physical.json", "w"), indent=1); print(json.dumps(out, indent=0))
