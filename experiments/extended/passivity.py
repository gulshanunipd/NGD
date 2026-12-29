"""Singular values of the complete two-port, pole positions and positive-real check of the Foster surrogate.  -> results/extended/passivity.json"""
import json, numpy as np, torch
from gengnd import data, splits
from gengnd.config import ROOT
from gengnd.models.surrogate import DirectNet, Ensemble, FosterNet, denorm_mat, df_features
torch.set_num_threads(1); C = 299792458.
def elements(m, X):
    with torch.no_grad(): return {k: v.double().numpy() for k, v in m.elements(torch.as_tensor(X)).items()}
def ys(e, f):
    g = f[None] / 1e9; s = 1j * g; y = s * e["c0"] + e["g0"] / (e["r0"] + s)
    for k in range(4): y = y + e["gk"][:, k:k + 1] * s / (e["fk"][:, k:k + 1] ** 2 - g ** 2 + s * e["dk"][:, k:k + 1])
    return y
def twoport(y, X, f):
    """All four S-parameters of sheet + slab from chain matrices; wave impedances normalised to free space."""
    m = denorm_mat(torch.as_tensor(X[:, -3:]).double()).numpy(); n = np.sqrt(m[:, :1] * (1 - 1j * m[:, 1:2])); th = 2 * np.pi * f[None] / C * n * m[:, 2:] * 1e-3
    a, b, c = np.cos(th), 1j * np.sin(th) / n, 1j * n * np.sin(th); A, B, Cc, D = a, b, c + y * a, a + y * b; d = A + B + Cc + D
    return np.moveaxis(np.array([[(A + B - Cc - D) / d, 2 / d], [2 / d, (-A + B - Cc + D) / d]]), (0, 1), (-2, -1))
if __name__ == "__main__":
    df, *_ = data.read("v1"); sp = splits.make(df); X = df_features(df)[(sp == "test") | (sp == "ood")]; E = Ensemble.load(ROOT / "models/surrogate.pt"); band = np.linspace(2e9, 4e9, 401); wide = np.linspace(5e7, 2e10, 400); out = {}
    rnd = []
    for s in range(20): torch.manual_seed(s); m = FosterNet(4).double().float(); [p.data.mul_(3) for p in m.parameters()]; rnd.append(m)
    for n, ms, x in (("trained", E.models, X), ("random", rnd, X[::10])):
        sv, re, dm, agree = [], [], [], []
        for m in ms:
            e = elements(m, x); dm.append(min(e["dk"].min(), e["r0"].min(), e["c0"].min(), e["g0"].min(), e["gk"].min()))
            for f in (band, wide): y = ys(e, f); re.append(y.real.min()); sv.append(np.linalg.svd(twoport(y, x, f), compute_uv=False)[..., 0].max())
            if n == "trained":
                S = twoport(ys(e, band), x, band)
                with torch.no_grad(): p1, p2 = m(torch.as_tensor(x), torch.as_tensor(band, dtype=torch.float32))
                agree.append(max(np.abs(p1.numpy() - S[..., 0, 0]).max(), np.abs(p2.numpy() - S[..., 1, 0]).max()))
        out[n] = dict(networks=len(ms), cells=len(x), sigma_max=float(max(sv)), sigma_max_band=float(max(sv[::2])), min_re_ys=float(min(re)), min_element=float(min(dm)), max_pole_re_ghz=float(-min(dm) / 2), code_agreement=float(max(agree)) if agree else None)
    # the averaged S-parameters of the ensemble are a convex combination of contractions
    S = np.mean([twoport(ys(elements(m, X), band), X, band) for m in E.models], 0); out["mean"] = dict(sigma_max=float(np.linalg.svd(S, compute_uv=False)[..., 0].max()))
    json.dump(out, open(ROOT / "results/extended/passivity.json", "w"), indent=1); print(json.dumps(out, indent=1))
