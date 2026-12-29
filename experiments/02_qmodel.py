"""Unloaded Q from full-wave training cells and the substrate regression used for targets."""
import json
import numpy as np
from gengnd import data, splits
from gengnd.em.pmm import ETA0, slab
from gengnd.geometry.cells import Material
from gengnd.physics.ngd import group_delay
from gengnd.physics.theory import band_product, external_q
df, f, s11, s21 = data.read("v1")
sp = splits.make(df)
c = group_delay(f, s21)
keep = np.flatnonzero((c.min(1) < -0.3e-9) & (c.argmin(1) >= 40) & (c.argmin(1) <= 760))
f, tau_all = data.FINE, {}
rows = []
for i in keep:
    r = df.loc[i]
    m = Material(r.eps_r, r.tan_d, r.h_mm)
    sf = data.densify(s11[i], [m])[1][0]
    if group_delay(f, sf).min() > -0.5e-9:
        continue
    yin, tr = slab(f, m)
    n = sf / (tr * 2 / (1 + yin * ETA0))
    tn = group_delay(f, n)
    j = int(tn.argmin())
    t0, w0 = abs(n[j]), 2 * np.pi * f[j]
    q = -tn[j] * w0 / 2 / (1 - t0)
    a = np.flatnonzero(tn[:j] > 0); b = np.flatnonzero(tn[j:] > 0)
    if not len(a) or not len(b):
        continue
    lo, hi = a[-1], j + b[0]
    z = lambda k: f[k] + (f[k + 1] - f[k]) * tn[k] / (tn[k] - tn[k + 1])
    rows.append((i, f[j], t0, tn[j], q, abs(tn[j]) * (z(hi - 1) - z(lo)), band_product(t0)))
R = np.array(rows)
idx = R[:, 0].astype(int)
d = df.loc[idx]
A = np.c_[np.ones(len(d)), d.tan_d, d.tan_d * d.eps_r, d.tan_d * d.h_mm]
tr = sp[idx] == "train"
te = np.isin(sp[idx], ["test"])
c = np.linalg.lstsq(A[tr], 1 / R[tr, 4], rcond=None)[0]
p = 1 / (A @ c)
e = np.abs(p / R[:, 4] - 1)
qe = external_q(R[:, 2], R[:, 4])          # set by the shape, not by the loss
out = dict(coef=c.tolist(), n_train=int(tr.sum()), n_test=int(te.sum()), mape_test=float(e[te].mean()), median_ape_test=float(np.median(e[te])),
           n_resonant=len(R), qe_max=float(qe[tr].max()), qe_pct=np.percentile(qe[tr], [1, 50, 99]).tolist(), product_ratio_pct=np.percentile(R[:, 5] / R[:, 6], [5, 25, 50, 75, 95]).tolist())
json.dump(out, open(data.PROC / "q_model.json", "w"), indent=1)
np.savez(data.PROC / "resonances.npz", idx=idx, f0=R[:, 1], t0=R[:, 2], tau0=R[:, 3], q=R[:, 4], prod=R[:, 5], bound=R[:, 6], split=sp[idx].astype(str), fam=d.family.values.astype(str))
print(json.dumps(out, indent=1))
print(df.groupby("family").apply(lambda g: dict(n=len(g), res=int(np.isin(g.index, idx).sum()), usable=int((g.ngd_bw_hz > 0).sum()))))
print({k: int((sp == k).sum()) for k in set(sp)})
