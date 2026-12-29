"""Interval calibration: raw ensemble spread, one factor, and conformal factors per family; fitted on validation cells, checked on test and fresh cells."""
import json, numpy as np, torch, sys
from importlib import import_module
from gengnd import data
from gengnd.config import ROOT
from gengnd.models.surrogate import Ensemble
sys.path.insert(0, str(ROOT / "experiments")); torch.set_num_threads(2)
df, f, a, b, sp, X = import_module("03_surrogate").setup(); E = Ensemble.load(ROOT / "models/surrogate.pt"); Z = np.load(ROOT / "results/extended/fresh_labels.npz"); Q = {}
for n, x, t in (("val", X[sp == "val"], b[sp == "val"]), ("test", X[sp == "test"], b[sp == "test"]), ("ood", X[sp == "ood"], b[sp == "ood"]), ("fresh", Z["X"], Z["b"])):
    _, p, sd, _ = E(x, f); e = np.abs(p - t); Q[n] = (x[:, :6].argmax(1), e, np.maximum(sd, 1e-5))
fam, e, sd = Q["val"]; out = {}
for lv in (.5, .8, .9, .95):
    # cell-wise conformal: per cell take its own lv quantile of |error|/spread, then the lv quantile over cells is not needed for average cover; use pooled quantile
    one = np.quantile(e / sd, lv); per = {k: np.quantile((e / sd)[fam == k], lv) for k in np.unique(fam)}; g = np.sqrt(-np.log(1 - lv))      # Rayleigh modulus if real and imaginary errors are normal with the stated total spread
    mx = (e / sd).max(1); m = len(mx); curve = np.sort(mx)[min(m - 1, int(np.ceil((m + 1) * lv)) - 1)]
    for n in ("test", "fresh", "ood"):
        F, ee, s = Q[n]; r = ee / s; k = np.array([per.get(i, one) for i in F]); out[f"{n}_{lv}"] = dict(raw=float((r <= g).mean()), one=float((r <= one).mean()), family=float((r <= k[:, None]).mean()), curve=float((r.max(1) <= curve).mean()), by={str(i): float((r[F == i] <= one).mean()) for i in np.unique(F)}, by_fam={str(i): float((r[F == i] <= per.get(i, one)).mean()) for i in np.unique(F)}); print(n, lv, {a_: b_ if isinstance(b_, dict) else round(b_, 3) for a_, b_ in out[f"{n}_{lv}"].items()} if lv == .9 else [round(out[f"{n}_{lv}"][q], 3) for q in ("raw", "one", "family", "curve")])
    out[f"factor_{lv}"] = dict(one=float(one), curve=float(curve), raw=float(g))
json.dump(out, open(ROOT / "results/extended/calib.json", "w"), indent=1)
