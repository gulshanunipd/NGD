"""Two-branch extension of the loss limit, against every resonant cell.  -> results/extended/two_res.json, two_res.npz

y(f) = j b1 f + sum_k G_k/(1 + j Q_k (f/f_k - f_k/f)),  S = 1/(1 + y/2'),  with y the sheet admittance seen by the
bare slab: S_norm = 1/(1 + y_s/(1 + y_in)).  One branch is Eq. (2) plus a background; two branches add the second ring.
"""
import os, json
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import least_squares
from gengnd import data
from gengnd.config import ROOT
from gengnd.em.pmm import ETA0, s_to_sheet, slab
from gengnd.geometry.cells import Material
from gengnd.physics.ngd import group_delay
from gengnd.physics.theory import band_product
G = data.FREQ
def model(p, f, n):
    y = 1j * p[0] * f / 3
    for k in range(n): g, q, f0 = np.exp(p[1 + 3 * k]), np.exp(p[2 + 3 * k]), p[3 + 3 * k]; y = y + g / (1 + 1j * q * (f / f0 - f0 / f))
    return y
def meas(f, s):
    t = group_delay(f, s); j = int(t.argmin()); a, b = np.flatnonzero(t[:j] > 0), np.flatnonzero(t[j:] > 0)
    if t[j] >= 0 or not len(a) or not len(b): return None
    z = lambda k: f[k] + (f[k + 1] - f[k]) * t[k] / (t[k] - t[k + 1])
    return f[j], abs(s[j]), t[j], abs(t[j]) * (z(j + b[0] - 1) - z(a[-1]))
def job(a):
    s11, m = a; m = Material(*m); y = s_to_sheet(s11, G, m) * ETA0; g = G / 1e9; yin = slab(G, m)[0] * ETA0; S = 1 / (1 + y / (1 + yin))
    re = y.real; pk = [i for i in range(2, len(re) - 2) if re[i] == re[max(0, i - 8):i + 9].max()]; pk = sorted(pk, key=lambda i: -re[i])[:3] or [int(re.argmax())]
    yf, Sf = None, None; out = {}
    F = data.FINE; yinf = slab(F, m)[0] * ETA0; ref = data.densify(s11, [m])[0][0]; Sr = (1 + ref) / (2 / (1 + yinf)); r = meas(F, Sr)
    if r is None: return None
    for n in (1, 2):
        best = None; st = [pk[:1]] if n == 1 else [[pk[0], q] for q in pk[1:]] + [[pk[0], q] for q in (g.searchsorted(4.3), 60, 740)]
        for init in st:
            p0 = [0.3]
            for i in init: f0 = g[i] if i < len(g) else 4.5; p0 += [np.log(max(re[min(i, len(re) - 1)], 1e-2)), np.log(60.), f0]
            fun = lambda p: (lambda d: np.r_[d.real, d.imag])(1 / (1 + model(p, g, n) / (1 + yin)) - S)
            q = least_squares(fun, p0, x_scale=np.r_[1, [1, 1, .02] * n], max_nfev=150)
            if best is None or q.cost < best.cost: best = q
        s = 1 / (1 + model(best.x, F / 1e9, n) / (1 + yinf)); w = meas(F, s)
        out[n] = (np.sqrt(2 * best.cost / len(g)), *(w or (np.nan,) * 4), *best.x)
    return [*r, *out[1][:5], *out[2][:5], *out[2][5:]]
if __name__ == "__main__":
    z = np.load(data.PROC / "resonances.npz", allow_pickle=True); df, f, a, b = data.read("v1"); idx = z["idx"]
    M = df.loc[idx, ["eps_r", "tan_d", "h_mm"]].values.astype(float)
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(job, [(a[i], tuple(m)) for i, m in zip(idx, M)], chunksize=20))
    k = np.array([r is not None for r in R]); R = np.array([r for r in R if r]); fam = z["fam"][k]
    np.savez(ROOT / "results/extended/two_res.npz", R=R, fam=fam, idx=idx[k])
    single, one, two = R[:, 3] / band_product(R[:, 1]), R[:, 8] / R[:, 3], R[:, 13] / R[:, 3]; out = {}
    for n, q in [("all", fam == fam), ("off", single < .9), *[(u, fam == u) for u in sorted(set(fam))]]:
        pc = lambda v: np.nanpercentile(v[q], [5, 50, 95]).round(4).tolist()
        out[n] = dict(n=int(q.sum()), eq6=pc(single), one=pc(one), two=pc(two), rms1=float(np.median(R[q, 4])), rms2=float(np.median(R[q, 9])), nan1=int(np.isnan(one[q]).sum()), nan2=int(np.isnan(two[q]).sum()),
                      within5=dict(eq6=float((abs(single[q] - 1) < .05).mean()), two=float((abs(two[q] - 1) < .05).mean())))
    json.dump(out, open(ROOT / "results/extended/two_res.json", "w"), indent=1)
    for n, v in out.items(): print(n, v)
