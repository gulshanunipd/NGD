"""Paired statistics of the benchmarks.  -> results/extended/stats.json"""
import json, sys, numpy as np
sys.path.insert(0, "experiments/extended")
from scipy.stats import binomtest
from bench2 import K, table, ok
from gengnd.config import ROOT
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / 2 / n; h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n); return [max(0, (c - h) / d), min(1, (c + h) / d)]
def hits(d, ids): return np.array([[ok(e) for e in d[i]["log"]] + [False] * (K - len(d[i]["log"])) for i in ids])
out = {}; g = np.random.default_rng(0)
for s in ("spec100", "qscale", "asym", "double", "outside"):
    T = table(s); ids = sorted(T["diffusion_mix_rank"]); n = len(ids); B = g.integers(0, n, (10000, n)); o = out[s] = {}; H = {m: hits(d, ids) for m, d in T.items()}
    for m, h in H.items():
        y = h.mean(1); k = int(h.any(1).sum()); first = np.where(h.any(1), h.argmax(1) + 1, np.inf); med = float(np.median(first)); j = [min((e["J1"] for e in T[m][i]["log"]), default=np.nan) for i in ids]
        o[m] = dict(n=n, met=k, met_ci=wilson(k, n), top1=int(h[:, 0].sum()), top1_ci=wilson(int(h[:, 0].sum()), n), yield_=float(y.mean()), yield_ci=np.percentile(y[B].mean(1), [2.5, 97.5]).tolist(), quart=np.percentile(y, [25, 50, 75]).tolist(), zero=float((y == 0).mean()), within={k_: float(h[:, :k_].any(1).mean()) for k_ in (1, 3, 5, 10, 20)}, t_model=float(np.median([T[m][i]["t_model"] for i in ids])), jbest=float(np.nanmedian(j)), per=y.tolist())
    a = H["diffusion_mix_rank"]
    for m, h in H.items():
        if m == "diffusion_mix_rank": continue
        x, z = a.any(1), h.any(1); p, q = int((x & ~z).sum()), int((~x & z).sum()); d = a.mean(1) - h.mean(1)
        o[m]["vs"] = dict(only_diff=p, only_other=q, p=float(binomtest(p, p + q).pvalue) if p + q else 1., dyield=float(d.mean()), dyield_ci=np.percentile(d[B].mean(1), [2.5, 97.5]).tolist())
    if s == "spec100":
        S = [m for m in H if m.startswith("diffusion_mix")]; o["seeds"] = {q: dict(met=[int(H[m].any(1).sum()) for m in S if ("#" in m) == (q == "sampling") or m == "diffusion_mix_rank"]) for q in ("sampling", "training")}
        o["any3"] = {m: int((H["diffusion_mix_rank"].any(1) | H[m].any(1)).sum()) for m in ("opt_i", "library_nsga2")}
    if s == "double":
        o["J"] = {m: sorted(float(min(e["J1"] for e in T[m][i]["log"])) for i in ids)[:5] for m in T}
        o["dmag"] = {m: float(np.median([min(e["dmag"] for e in T[m][i]["log"]) for i in ids])) for m in T}
    if s == "outside":
        for m in H: o[m]["by"] = {k: int(H[m].any(1)[[T[m][i]["info"]["out"] == k for i in ids]].sum()) for k in ("eps_low", "eps_high", "loss_high", "h_high")}
    if s in ("asym", "qscale"):
        v = np.array([abs(T["opt_i"][i]["info"]["b"]) if s == "asym" else abs(np.log(T["opt_i"][i]["info"]["scale"])) for i in ids]); o["split"] = {m: [int(H[m].any(1)[v <= np.median(v)].sum()), int(H[m].any(1)[v > np.median(v)].sum())] for m in H}
json.dump(out, open(ROOT / "results/extended/stats.json", "w"), indent=1)
for s, o in out.items():
    print("==", s, {k: o[k] for k in ("seeds", "any3", "J", "dmag", "split") if k in o})
    for m, r in o.items():
        if isinstance(r, dict) and "met" in r and "met_ci" in r: print(f"{m:24s}{r['met']}/{r['n']} {np.round(r['met_ci'], 2)} t1 {r['top1']} y {r['yield_']:.3f} {np.round(r['yield_ci'], 3)} q {np.round(r['quart'], 2)} J {r['jbest']:.3f}", r.get("vs"), r.get("by", ""), list(r["within"].values()))
