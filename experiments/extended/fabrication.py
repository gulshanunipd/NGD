"""Sensitivity, robust selection and mesh survey.  fabrication.py sens | robust | mesh | pulse   -> results/extended/<name>.json"""
import os, sys, json
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "experiments/extended")
from gengnd import data
from gengnd.config import ROOT, load_target
from gengnd.em.adapters import FINE
from gengnd.em.pmm import solve
from gengnd.geometry.cells import FAMILIES, PARAMS, USED, Material, build, encode, bias
from gengnd.geometry.validate import check
from gengnd.physics.ngd import group_delay
from gengnd.target import Target, errors, from_spec
from gengnd.validation.robustness import PROFILES, perturb, pulse
R = ROOT / "results/extended"; CASES = ("fr4_2p6ghz", "fr4_3ghz", "fr4_3p5ghz"); W = 4
def best(n): return build("nested_srr", json.loads((ROOT / "results/cases.json").read_text())[n]["retuned"]["params_mm"]), from_spec(load_target(ROOT / f"configs/target_{n}.yaml"))
def cut(t, s=.3e9): k = np.abs(t.f - t.f0) <= s; return Target(t.f[k], t.s21[k], t.tau[k], t.f0, t.band[k], t.mat)
def pk(f, s):
    t = group_delay(f, s); i = int(t.argmin()); i = min(max(i, 1), len(t) - 2); y = t[i - 1:i + 2]; d = .5 * (y[0] - y[2]) / (y[0] - 2 * y[1] + y[2]); return f[i] + d * (f[1] - f[0]), t[i]
def _s(a): c, m, f, cfg = a; r = solve(c, m, f, *([cfg] if cfg else [])); return r.s21
def sens():
    out = {}
    with ProcessPoolExecutor(W) as ex:
        for n in CASES:
            c, t = best(n); w = cut(t); m = t.mat; P = PARAMS["nested_srr"]; J, L = [], []
            for q, *_ in P:
                for s in (-1, 1): J.append((build("nested_srr", {**c.params, q: c.params[q] + s * .02}), m, w.f, FINE)); L.append(q)
            for s in (-1, 1): J.append((bias(c, s * .02), m, w.f, FINE)); L.append("etch")
            for q, d in (("eps_r", .05), ("h_mm", .075 * m.h_mm), ("tan_d", .0003)):
                for s in (-1, 1): J.append((c, Material(**{**dict(eps_r=m.eps_r, tan_d=m.tan_d, h_mm=m.h_mm), q: getattr(m, q) + s * d}), w.f, FINE)); L.append(q)
            r = [pk(w.f, s) for s in ex.map(_s, J)]; o = {}
            for i in range(0, len(r), 2): o[L[i]] = dict(df_mhz=float((r[i + 1][0] - r[i][0]) / 2e6), dtau_ns=float((r[i + 1][1] - r[i][1]) / 2 * 1e9))
            var = dict(etch=(o["etch"]["df_mhz"] / 2) ** 2, **{k: o[k]["df_mhz"] ** 2 / 3 for k in ("eps_r", "h_mm", "tan_d")}); s = sum(var.values()); o["share"] = {k: v / s for k, v in var.items()}; o["sigma_mhz"] = float(np.sqrt(s)); out[n] = o      # etch: sigma = half-range/2; substrate: uniform
            print(n, {k: (round(v["df_mhz"], 1), round(v["dtau_ns"], 2)) for k, v in o.items() if isinstance(v, dict) and k != "share"}, o["share"], o["sigma_mhz"], flush=True)
    json.dump(out, open(R / "sens.json", "w"), indent=1)
def mc(ex, c, t, prof, n=200, seed=11):
    w = cut(t); jobs = [(a, m, w.f, None) for a, m in perturb(c, t.mat, prof, n, seed)]; S = np.array(list(ex.map(_s, jobs, chunksize=5))); j, d, _ = errors(w, S); tau = group_delay(w.f, S); i = tau.argmin(1); i0 = int(np.abs(w.f - t.f0).argmin()); al = []
    for s, q in zip(S, i):                                     # the same copy after its frequency offset has been tuned out
        x = np.interp(w.f + (w.f[q] - w.f[i0]), w.f, s.real) + 1j * np.interp(w.f + (w.f[q] - w.f[i0]), w.f, s.imag); a, b, _ = errors(w, x); al.append(a <= .2 and b <= 1.5)
    ok = (j <= .2) & (d <= 1.5); return dict(ok=float(ok.mean()), aligned=float(np.mean(al)), J_mean=float(j.mean()), J_sd=float(j.std()), sigma_mhz=float((w.f[i]).std() / 1e6), hits=ok.astype(int).tolist())
def robust():
    """min E[J] + lambda sd-type penalty over fabrication draws, on the surrogate; judged by full-wave Monte Carlo with other draws."""
    import torch; torch.set_num_threads(2)
    from gengnd.models import generative as G
    from gengnd.models.surrogate import MAT_BOUNDS, NFAM, Ensemble
    from gengnd.optimization import search as S
    from gengnd.pipeline import norm_mat
    ens = Ensemble.load(ROOT / "models/surrogate.pt"); lo, hi = np.array(list(MAT_BOUNDS.values())).T; P = PARAMS["nested_srr"]; plo, phi = np.array([[a, b] for _, a, b in P]).T; D = np.array([2, 2, 2, -2, -2, 2, -2.])      # etch bias d moves every edge: lx, ly, w, w2 +2d; g, s, g2 -2d
    prof = PROFILES["low_loss_laminate"]; out = {}
    def risk(t, u, n=32, seed=3, etch_only=False):
        g = np.random.default_rng(seed); d = np.clip(g.normal(0, prof["etch_mm"] / 2, n), -prof["etch_mm"], prof["etch_mm"]); z = g.uniform(-1, 1, (n, 3)); m = np.c_[t.mat.eps_r + z[:, 0] * prof["eps_r"], t.mat.tan_d + z[:, 1] * prof["tan_d"], t.mat.h_mm * (1 + z[:, 2] * prof["h_rel"])]
        U = (u[:, None] * (phi - plo) + plo + d[None, :, None] * D - plo) / (phi - plo); X = np.concatenate([np.broadcast_to(np.eye(NFAM)[1], (*U.shape[:2], NFAM)), U, np.broadcast_to((m - lo) / (hi - lo), (len(u), n, 3))], 2).reshape(-1, NFAM + 10).astype(np.float32)
        b = np.flatnonzero(t.band); a, e = b[0] - 1, b[-1] + 2; _, s, _, _ = ens(X, t.f[a:e]); w = Target(t.f[a:e], t.s21[a:e], t.tau[a:e], t.f0, t.band[a:e], t.mat); j, dm, _ = errors(w, s); j, dm = j.reshape(len(u), n), dm.reshape(len(u), n); return j.mean(1), j.var(1), ((j <= .2) & (dm <= 1.5)).mean(1)
    with ProcessPoolExecutor(W) as ex:
        for n in CASES:
            t = from_spec(load_target(ROOT / f"configs/target_{n}.yaml")); g = G.load(ROOT / "models/diffusion.pt"); fam, u, _ = g.sample(G.condition(t.f, t.s21, t.f0, t.tau0, norm_mat(t.mat))[0], 3000, 5); k = np.array([f == 1 and not check(S.cell_of(f, v)) for f, v in zip(fam, u)]); u = u[k]
            nom = S.score(S.surrogate_eval(ens, t, np.ones(len(u), int), u)); u = u[np.argsort(nom)[:300]]; nom = np.sort(nom)[:300]; Ej, V, p = risk(t, u, 64); J = Ej + 1.0 * V
            sel = dict(nominal=np.argsort(nom), robust=np.argsort(J), chance=np.lexsort((Ej, -p))); rec = dict(n=len(u), surrogate_yield=dict(nominal=float(p[sel["nominal"][0]]), robust=float(p[sel["robust"][0]]), chance=float(p[sel["chance"][0]]), best=float(p.max())))
            for q, o in sel.items():
                r = [];
                for i in S.diverse(o, np.ones(len(u), int), u, 4): r.append(dict(u=u[i].tolist(), **mc(ex, S.cell_of(1, u[i]), t, prof)))
                rec[q] = r
            c = S.cell_of(1, u[sel["chance"][0]]); rec["etch_only"] = mc(ex, c, t, dict(prof, eps_r=0, h_rel=0, tan_d=0)); rec["substrate_only"] = mc(ex, c, t, dict(prof, etch_mm=1e-9)); rec["half"] = mc(ex, c, t, {k: v / 2 for k, v in prof.items()}); out[n] = rec
            print(n, rec["surrogate_yield"], {q: [(round(x["ok"], 2), round(x["aligned"], 2), round(x["sigma_mhz"], 1)) for x in rec[q]] for q in sel}, {q: (rec[q]["ok"], rec[q]["aligned"]) for q in ("etch_only", "substrate_only", "half")}, flush=True)
    json.dump(out, open(R / "robust.json", "w"), indent=1)
def _mesh(a):
    import graded
    n, u, ti = a
    if n == "bench": import bench2 as B; t = B.targets("specval")[ti][0]; F = u.pop("fam"); c = __import__("gengnd.optimization.search", fromlist=["x"]).cell_of(F, u["u"])
    w = cut(t, .25e9); f0 = []
    for m in (0, 1, 2): s = _s((c, t.mat, w.f, None if m == 0 else FINE)) if m < 2 else graded.solve(c, t.mat, w.f, .03).s21; j, d, _ = errors(w, s); f0.append((float(pk(w.f, s)[0]), bool(j <= .2 and d <= 1.5)))
    x, H, ok = 1., [], False
    for it in range(6):                                       # the retuning step of the software, on the refined mesh
        cc = build(c.family, {**c.params, "lx": c.params["lx"] * x, "ly": c.params["ly"] * x})
        if check(cc): break
        s = _s((cc, t.mat, w.f, FINE)); f = pk(w.f, s)[0]; j, d, _ = errors(w, s); H.append((x, float(f))); ok = bool(j <= .2 and d <= 1.5)
        if abs(f - t.f0) < .6e6: break
        if len(H) > 1 and H[-1][1] != H[-2][1]: x *= float(np.exp(np.clip(np.log(H[-1][0] / H[-2][0]) / (H[-1][1] - H[-2][1]) * (t.f0 - f), -.05, .05)))
        else: x *= f / t.f0
    return dict(family=c.family, f=f0, f0=t.f0, band=float(w.band.sum() * .5), retuned=ok, solves=len(H), scale=x)
def mesh():
    """Up to three designs that passed on the standard mesh for every validation specification."""
    import bench2 as B; J = []; d = B.table("specval")["diffusion_mix_rank"]
    for ti, r in sorted(d.items()): J += [("bench", dict(fam=e["fam"], u=e["u"]), ti) for e in r["log"] if B.ok(e)][:3]
    with ProcessPoolExecutor(W) as ex: r = list(ex.map(_mesh, J))
    json.dump(r, open(R / "mesh.json", "w"), indent=1); s = np.array([[(q["f"][i][0] / q["f"][0][0] - 1) * 100 for i in (1, 2)] for q in r]); print(len(r), "shift %", np.percentile(s, [5, 50, 95], axis=0).round(2).tolist(), "still pass", np.mean([q["f"][1][1] for q in r]), np.mean([q["f"][2][1] for q in r]), "retuned", np.mean([q["retuned"] for q in r]), "solves", np.mean([q["solves"] for q in r]))
def pulse_():
    out = {}; f = data.FINE; df = f[1] - f[0]; n = 1 << 15; t = np.fft.fftfreq(n, df)
    for q in CASES:
        c, tg = best(q); s = solve(c, tg.mat, f, FINE).s21; tau = group_delay(f, s); i0 = int(np.abs(f - tg.f0).argmin()); f0 = f[i0]; k = np.round((f - f0) / df).astype(int); H = np.zeros(n, complex); H[k] = s; out[q] = dict(tau0=float(tau[i0] * 1e9))
        for bw in (2e6, 5e6, 10e6, 20e6, 40e6):
            T = .4413 / bw                                      # half-amplitude-power duration of the Gaussian of that bandwidth, used for every shape
            env = dict(gaussian=np.exp(-2 * np.log(2) * (t / T) ** 2), sech=1 / np.cosh(np.clip(1.763 * t / T, -300, 300)), raised_cosine=np.where(np.abs(t) < 1.373 * T, .5 * (1 + np.cos(np.pi * t / (1.373 * T))), 0), chirped=np.exp(-2 * np.log(2) * (t / T) ** 2 * (1 + 1j)))
            for nm, a in env.items():
                A = np.fft.fft(a); lost = float((np.abs(A[~np.isin(np.arange(n), k % n)]) ** 2).sum() / (np.abs(A) ** 2).sum()); b = np.fft.ifft(A * H); x, y = np.abs(a), np.abs(b); p = lambda v: (lambda i: t[i] + .5 * (v[i - 1] - v[(i + 1) % n]) / (v[i - 1] - 2 * v[i] + v[(i + 1) % n]) / (n * df))(int(v.argmax()))
                adv = p(x) - p(y); cen = (t * x ** 2).sum() / (x ** 2).sum() - (t * y ** 2).sum() / (y ** 2).sum(); wd = lambda v: np.sqrt((t ** 2 * v ** 2).sum() / (v ** 2).sum() - ((t * v ** 2).sum() / (v ** 2).sum()) ** 2); o = np.argsort(t); z = np.interp(t[o] - adv, t[o], y[o]); r = float(np.corrcoef(x[o], z)[0, 1])
                out[q][f"{nm}_{bw / 1e6:g}"] = dict(advance_ns=float(adv * 1e9), centroid_ns=float(cen * 1e9), peak=float(y.max() / x.max()), energy=float((y ** 2).sum() / (x ** 2).sum()), width=float(wd(y) / wd(x)), corr=r, lost=lost)
        print(q, out[q]["tau0"], {k: {a: round(b, 3) for a, b in v.items()} for k, v in out[q].items() if k in ("gaussian_5", "gaussian_40", "sech_5", "raised_cosine_5", "chirped_5", "raised_cosine_40", "chirped_40")}, flush=True)
    json.dump(out, open(R / "pulse.json", "w"), indent=1)
if __name__ == "__main__": dict(sens=sens, robust=robust, mesh=mesh, pulse=pulse_)[sys.argv[1]]()
