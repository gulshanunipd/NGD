"""Equal-budget inverse-design benchmark on held-out targets.

  python 05_benchmark.py run [workers]   -> results/bench.jsonl (restartable)
  python 05_benchmark.py report
Every score is a full-wave result.  Targets are responses of test-split cells, so each is reachable.
"""
import json, os, sys, time
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import torch
from gengnd import data, splits
from gengnd.config import ROOT
from gengnd.geometry.cells import Material, mask_to_cell, pin, FAMILIES
from gengnd.geometry.validate import check
from gengnd.models import generative as G
from gengnd.models.surrogate import Ensemble, features
from gengnd.optimization import search as S
from gengnd.pipeline import norm_mat, shortlist
from gengnd.physics.ngd import group_delay
from gengnd.target import from_response, errors
SET = os.environ.get("BENCH_SET", "test")         # test | deep: test cells below the 20 dB transmission floor | val: model choice | spec, specval: written specifications
DEEP = SET == "deep"
NAME = "bench" if SET == "test" else f"bench_{SET}"
OUT = ROOT / f"results/{NAME}.jsonl"
N_T, B_DIRECT, K = 24, 200, 20
DIRECT = ["sobol", "grid", "ga", "nsga2"]
LEARNED = ["surrogate_random", "surrogate_nsga2", "inverse_mlp", "cvae_raw", "cvae_rank", "gengnd", "diffusion_raw", "diffusion_rank", "diffusion_nsga2", "diffusion_mix_rank", "diffusion_mix_nsga2", "cvae_mix_nsga2", "library_rank", "library_nsga2",
           "cvae_desc_raw", "cvae_nosur_raw", "cvae_nodiv_raw", "mask_raw", "mask_noman_raw"]


@lru_cache(1)
def targets():
    """Test cells drawn at random within three delay terciles (fixed seed, no manual choice)."""
    if SET.startswith("spec"):
        return spec_targets()
    df, f, a, b = data.read("v1")
    sp = splits.make(df)
    tau = group_delay(f, b); j = tau.argmin(1)
    k = np.flatnonzero((sp == ("val" if SET == "val" else "test")) & (tau.min(1) < -0.5e-9) & (j > 60) & (j < 740)
                       & ((np.abs(b[np.arange(len(b)), j]) >= 0.1) != DEEP))      # 20 dB floor, the loosest limit a user can set
    q = np.quantile(tau.min(1)[k], [1 / 3, 2 / 3])
    b3 = np.digitize(tau.min(1)[k], q)
    rng = np.random.default_rng(2026)
    ids = np.concatenate([rng.choice(k[b3 == i], N_T // 3, replace=False) for i in range(3)])
    out = []
    for i in ids:                                    # target curves are fresh full-wave sweeps on the 0.5 MHz grid
        m = Material(*df.loc[i, ["eps_r", "tan_d", "h_mm"]].astype(float))
        u = df.loc[i, [f"u{q}" for q in range(7)]].values.astype(float)
        s = S.solve(S.cell_of(FAMILIES.index(df.family[i]), u), m, data.FINE).s21
        out.append((int(i), from_response(data.FINE, s, m), df.family[i]))
    return out


def spec_targets():
    """Random specifications: centre 2.3 to 3.7 GHz, any substrate, transmission at resonance 0.1 to 0.7.

    Unlike the cell targets they come with no guarantee that any cell of the six families can meet them.
    """
    from gengnd.physics import theory
    from gengnd.target import Target, half_depth_band, ideal_curve, unloaded_q
    rng = np.random.default_rng(3001 if SET == "spec" else 3002)
    out = []
    while len(out) < N_T:
        m = Material(rng.uniform(3, 4.8), rng.uniform(.002, .03), rng.uniform(.5, 2))
        f0, t0 = round(rng.uniform(2.3e9, 3.7e9) / 5e5) * 5e5, rng.uniform(.1, .7)
        q = unloaded_q(m)
        if theory.delay_from_t0(f0, t0, q) < -8e-9:      # below what the software accepts
            continue
        s = ideal_curve(f0, t0, q, m); tau = group_delay(data.FINE, s)
        out.append((-1, Target(data.FINE, s, tau, f0, half_depth_band(data.FINE, tau, int(np.abs(data.FINE - f0).argmin())), m), "spec"))
    return out


def work(a):
    ti, method = a
    torch.set_num_threads(1)
    idx, t, fam0 = targets()[ti]
    t0 = time.time()
    rec = dict(target=ti, index=idx, method=method, family=fam0)
    if method in DIRECT:
        rec["log"] = S.direct(method, t, B_DIRECT, seed=ti)
    elif method.startswith("mask"):
        m = G.MaskCVAE(); m.load_state_dict(torch.load(ROOT / f"models/parts/{method[:-4]}.pt", weights_only=True)); m.eval()
        c = G.condition(t.f, t.s21, t.f0, t.tau0, norm_mat(t.mat))[0]
        ms = m.sample(c, 200, ti)
        codes = [check(mask_to_cell(q)) if q.any() else ["DEGENERATE"] for q in ms]
        ok = [i for i, q in enumerate(codes) if not q]
        rec.update(valid=len(ok) / len(ms), unique=len({ms[i].tobytes() for i in ok}) / max(len(ok), 1), log=[])
        for i in ok[:K]:
            b = np.flatnonzero(t.band)
            r = S.solve(mask_to_cell(ms[i]), t.mat, t.f[max(b[0] - 10, 0):b[-1] + 11])
            e = errors(S.window(t, r.f), r.s21)
            rec["log"].append(dict(J1=float(e[0]), dmag=float(e[1]), cplx=float(e[2])))
    else:
        ens = Ensemble.load(ROOT / "models/surrogate.pt")
        rng = np.random.default_rng(ti)
        if method.startswith("surrogate"):
            fam, u = rng.integers(0, len(FAMILIES), 1000), rng.random((1000, 7))
        elif method.startswith("library"):                # resonant training shapes, re-scored on the target's substrate
            df, f, _, s = data.read("v1")
            tau = group_delay(f, s); j = tau.argmin(1)
            k = np.flatnonzero((splits.make(df) == "train") & (tau.min(1) < -0.5e-9) & (j > 40) & (j < 760))
            fam = df.family.map({q: i for i, q in enumerate(FAMILIES)}).values[k]
            u = df.loc[k, [f"u{i}" for i in range(7)]].values
        else:
            name = {"gengnd": "cvae"}.get(method, method.rsplit("_", 1)[0] if method.endswith(("_raw", "_rank", "_nsga2")) else method)
            g = G.load(ROOT / f"models/parts/{name}.pt")
            c = G.condition(t.f, t.s21, t.f0, t.tau0, norm_mat(t.mat), "descriptor" if name == "cvae_desc" else "full")[0]
            if name == "inverse_mlp":
                with torch.no_grad():
                    lo, u = g(torch.as_tensor(c)[None])
                fam = lo.argmax(1).numpy(); u = pin(fam, u.numpy())
            else:
                fam, u, _ = g.sample(c, 1000, ti)
        ok = np.array([not check(S.cell_of(p, q)) for p, q in zip(fam, u)])
        rec["valid"] = float(ok.mean())
        fam, u = fam[ok], u[ok]
        if len(fam) > 1:
            pr = rng.integers(0, len(fam), (500, 2))
            rec["diversity"] = float(np.mean([S.distance(fam[p], u[p], fam[q], u[q]) for p, q in pr]))
            rec["n_families"] = len(set(fam.tolist()))
        if method.endswith("_raw") or method == "inverse_mlp":
            fam, u = fam[:K], u[:K]
        else:
            fam, u, _, _ = shortlist(ens, t, fam, u, K, seed=ti, refine_=method == "gengnd" or method.endswith("_nsga2"))
        rec["t_model"] = time.time() - t0
        tr = S.Tracker(t, K)
        for p, q in zip(fam, u):
            tr(p, q)
        rec["log"] = tr.log
    rec["t"] = time.time() - t0
    return rec


def run(workers, methods=None):
    done = {(r["target"], r["method"]) for r in map(json.loads, open(OUT))} if OUT.exists() else set()
    jobs = [(t, m) for m in (methods or LEARNED + DIRECT) for t in range(N_T) if (t, m) not in done]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex, open(OUT, "a") as fh:
        for n, q in enumerate(as_completed([ex.submit(work, j) for j in jobs]), 1):
            fh.write(json.dumps(q.result()) + "\n"); fh.flush()
            if n % 24 == 0:
                print(n, len(jobs), round(time.time() - t0), flush=True)


def ok(e):
    return e["J1"] <= 0.20 and e["dmag"] <= 1.5


def report():
    R = [json.loads(l) for l in open(OUT)]
    out = {}
    for m in LEARNED + DIRECT:
        r = [q for q in R if q["method"] == m]
        if not r:
            continue
        sc = [[e["J1"] + e["cplx"] for e in q["log"]] or [9.0] for q in r]
        hit = [[i for i, e in enumerate(q["log"]) if ok(e)] for q in r]
        at = lambda n: float(np.mean([bool([i for i in h if i < n]) for h in hit]))
        rng = np.random.default_rng(0)
        s20 = np.array([bool([i for i in h if i < 20]) for h in hit], float)
        bs = [s20[rng.integers(0, len(s20), len(s20))].mean() for _ in range(2000)]
        d = lambda k: float(np.mean([q[k] for q in r if k in q])) if any(k in q for q in r) else None
        divp = []
        for q, h in zip(r, hit):
            L = [q["log"][i] for i in h if "u" in q["log"][i]]
            divp.append(len(S.diverse(range(len(L)), [e["fam"] for e in L], [e["u"] for e in L], 99)) if L else 0)
        out[m] = dict(n=len(r), top1=at(1), top5=at(5), top20=at(20), top20_ci=[float(v) for v in np.percentile(bs, [2.5, 97.5])],
                      at200=at(200) if m in DIRECT else None, pass_fraction=float(np.mean([len([i for i in h if i < 20]) / max(1, min(20, len(q["log"]))) for h, q in zip(hit, r)])),
                      best20=float(np.median([min(s[:20]) for s in sc])), best200=float(np.median([min(s) for s in sc])) if m in DIRECT else None,
                      median_first_hit=float(np.median([h[0] + 1 if h else np.inf for h in hit])), valid=d("valid"), diversity=d("diversity"),
                      distinct_hits=float(np.mean(divp)), t=d("t"), t_model=d("t_model"))
    json.dump(out, open(ROOT / f"results/{NAME}.json", "w"), indent=1)
    for m, v in out.items():
        print(f"{m:18s}", {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()})


if __name__ == "__main__":
    run(int(sys.argv[2]) if len(sys.argv) > 2 else 5, sys.argv[3].split(",") if len(sys.argv) > 3 else None) if sys.argv[1] == "run" else report()
