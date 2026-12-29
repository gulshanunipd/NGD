"""Target -> generator -> surrogate -> NSGA-II -> full-wave validation -> exported run."""
from __future__ import annotations
import csv
import datetime as dt
import json
import platform
import time
import uuid
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import __version__, data
from .config import ROOT, FabSpec, TargetSpec, digest
from .geometry.cells import FAMILIES, Cell
from .geometry.export import gds, svg, to_json
from .geometry.validate import FabRules, check, complexity
from .models import generative as G
from .models.surrogate import Ensemble, features
from .optimization.search import cell_of, diverse, pareto, refine, score, surrogate_eval
from .physics.ngd import db, group_delay, metrics
from .target import Target, errors, from_spec, objectives, success

MODELS, RUNS = ROOT / "models", ROOT / "runs"


GENERATORS = ("diffusion", "cvae")          # the first is the default; chosen on validation targets, see docs/MODEL_CARD.md


@lru_cache(maxsize=2)
def load_models(generator=GENERATORS[0]):
    if generator not in GENERATORS:
        raise ValueError(f"generator must be one of {', '.join(GENERATORS)}")
    if not (MODELS / "surrogate.pt").exists() or not (MODELS / f"{generator}.pt").exists():
        raise RuntimeError("Trained models not found. Run `gengnd train-surrogate` and `gengnd train-generator` first.")
    return Ensemble.load(MODELS / "surrogate.pt"), G.load(MODELS / f"{generator}.pt"), \
        json.loads((MODELS / "model_card.json").read_text())


def norm_mat(m):
    return features([0], np.zeros((1, 7)), [[m.eps_r, m.tan_d, m.h_mm]])[0, -3:]


def generate(gen, ens, t: Target, n=1000, seed=0, rules=FabRules()):
    """Sample n designs and keep the ones that obey the rules.  Returns fam, u, validity list."""
    c = G.condition(t.f, t.s21, t.f0, t.tau0, norm_mat(t.mat))
    fam, u, z = gen.sample(c[0], n, seed)
    codes = ["+".join(check(cell_of(a, b), rules)) for a, b in zip(fam, u)]
    return fam, u, z, codes


def shortlist(ens, t, fam, u, k, gens=30, seed=0, rules=FabRules(), refine_=True, dmin=0.05):
    """Rank by surrogate error, evolve, keep k diverse designs from the low-error end."""
    o = np.argsort(score(surrogate_eval(ens, t, fam, u)))
    fam, u = fam[o], u[o]
    if refine_:
        fam, u = refine(ens, t, fam, u, gens=gens, seed=seed, rules=rules)
    e = surrogate_eval(ens, t, fam, u)
    rank = pareto(np.c_[score(e), e["il"], e["unc"]])
    s = score(e)
    sel = diverse(np.argsort(s), fam, u, k, dmin)
    return fam[sel], u[sel], {q: v[sel] for q, v in e.items()}, rank[sel]


def run(spec: TargetSpec, n=1000, k=8, seed=0, out: Path | None = None, progress=lambda f, m: None, workers=4,
        generator=GENERATORS[0]):
    """The cVAE is followed by NSGA-II on the surrogate; diffusion samples are ranked as they are."""
    t0 = time.time()
    ens, gen, card = load_models(generator)
    t = from_spec(spec)
    rid = f"{dt.datetime.now():%Y%m%d-%H%M%S}-{spec.name}-{uuid.uuid4().hex[:4]}"
    out = Path(out or RUNS) / rid
    out.mkdir(parents=True)
    (out / "target.json").write_text(spec.model_dump_json(indent=1))
    rules = FabRules(spec.fab.min_width_mm, spec.fab.min_gap_mm)
    progress(0.05, "Generating candidate geometries")
    fam, u, z, codes = generate(gen, ens, t, n, seed, rules)
    ok = np.array([not c for c in codes])
    if not ok.any():
        raise RuntimeError("No generated geometry satisfies the fabrication rules. Relax the minimum width or gap.")
    progress(0.25, f"{ok.sum()} of {n} geometries are manufacturable; ranking them")
    fs, us, e, rank = shortlist(ens, t, fam[ok], u[ok], k, seed=seed, rules=rules, refine_=generator == "cvae")
    if not len(fs):
        raise RuntimeError("Optimisation returned no manufacturable design. Relax the fabrication rules.")
    progress(0.55, f"Full-wave simulation of {len(fs)} finalists")
    raw = data.RAW / "runs" / rid
    tags = [dict(stage="run", run_id=rid, candidate=i, u=[float(v) for v in us[i]], acquisition="pareto_shortlist")
            for i in range(len(fs))]
    res = data.run_batch([(FAMILIES[a], b, t.mat, g) for a, b, g in zip(fs, us, tags)], raw, workers=workers, freq=data.FINE)
    cards = []
    x = features(fs, us, np.tile([t.mat.eps_r, t.mat.tan_d, t.mat.h_mm], (len(us), 1)))
    p11, p21, sd, _ = ens(x, t.f)
    for i, (sid, st) in enumerate(res):
        cell = cell_of(fs[i], us[i])
        c = dict(id=f"C{i + 1:02d}", candidate_uuid=str(uuid.uuid5(data.NS, f"{rid}/{i}")), family=cell.family,
                 params_mm={q: round(v, 4) for q, v in cell.params.items()}, u=us[i].tolist(), pareto_rank=int(rank[i]),
                 manufacturable=not check(cell, rules), complexity=complexity(cell),
                 surrogate=dict(J1=float(e["J1"][i]), dmag_db=float(e["dmag"][i]), uncertainty=float(e["unc"][i])),
                 out_of_distribution=bool(e["unc"][i] > card["surrogate"]["ood_threshold"]),
                 simulation_id=sid, status="simulation_failed" if st != "ok" else "", svg=svg(cell))
        if st == "ok":
            f, s11, s21, meta = data.load(sid, raw)
            ob = {q: float(v) for q, v in objectives(t, s11, s21, spec.ngd.min_return_loss_db).items()}
            b = t.band
            tau = group_delay(f, s21)
            chk = dict(delay=ob["J1_delay"] <= 0.20, magnitude=ob["dmag_db"] <= 1.5,
                       loss=float(-db(s21[b]).min()) <= spec.ngd.max_insertion_loss_db,
                       matching=float(-db(s11[b]).max()) >= spec.ngd.min_return_loss_db)
            c.update(fullwave=dict(ob, il_max_db=float(-db(s21[b]).min()), rl_min_db=float(-db(s11[b]).max()),
                                   delay_center_ns=float(tau[np.argmin(abs(f - t.f0))] * 1e9),
                                   delay_peak_ns=float(tau.min() * 1e9), f_peak_ghz=float(f[tau.argmin()] / 1e9),
                                   **{q: meta["metrics"][q] for q in ("ngd_bw_hz", "fbw")}),
                     checks=chk, status="validated" if all(chk.values()) else "missed_target")
            np.savetxt(out / f"{c['id']}_sparams.csv", np.c_[f, s11.real, s11.imag, s21.real, s21.imag, tau, p21[i].real,
                       p21[i].imag, sd[i]], delimiter=",", comments="", fmt="%.9g",
                       header="frequency_hz,s11_re,s11_im,s21_re,s21_im,group_delay_s,surrogate_s21_re,surrogate_s21_im,surrogate_std")
        (out / f"{c['id']}.svg").write_text(c["svg"])
        (out / f"{c['id']}.json").write_text(to_json(cell))
        gds(cell, out / f"{c['id']}.gds")
        cards.append(c)
    key = {"validated": 0, "missed_target": 1, "simulation_failed": 2}
    cards.sort(key=lambda c: (key[c["status"]], c.get("fullwave", {}).get("J1_delay", 9)))
    np.savetxt(out / "target_curve.csv", np.c_[t.f, t.s21.real, t.s21.imag, t.tau, t.band], delimiter=",", comments="",
               header="frequency_hz,s21_re,s21_im,group_delay_s,in_band", fmt="%.9g")
    summ = dict(run_id=rid, created=dt.datetime.now(dt.timezone.utc).isoformat(), spec=spec.model_dump(), notes=list(t.notes),
                n_generated=n, n_manufacturable=int(ok.sum()), rejection_codes=_count(codes), candidates=cards,
                n_validated=sum(c["status"] == "validated" for c in cards), wall_s=round(time.time() - t0, 1),
                target=dict(f0_ghz=t.f0 / 1e9, delay_ns=t.tau0 * 1e9, s21_db=t.t0_db),
                provenance=dict(gengnd=__version__, code_hash=data.code_hash(), python=platform.python_version(),
                                config_hash=digest(spec.model_dump()), seed=seed, models=card["hashes"], generator=generator,
                                dataset=card["dataset"]))
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    with open(out / "candidates.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "status", "family", "pareto_rank", "delay_center_ns", "delay_error", "il_mean_db", "rl_min_db",
                    "uncertainty", "ood", "parameters_mm"])
        for c in cards:
            q = c.get("fullwave", {})
            w.writerow([c["id"], c["status"], c["family"], c["pareto_rank"], q.get("delay_center_ns"), q.get("J1_delay"),
                        q.get("J2_il_db"), q.get("rl_min_db"), c["surrogate"]["uncertainty"], c["out_of_distribution"],
                        json.dumps(c["params_mm"])])
    from .reports.html import write
    write(out)
    progress(1.0, "Done")
    return out, summ


def _count(codes):
    r = {}
    for c in codes:
        if c:
            r[c] = r.get(c, 0) + 1
    return r


def tolerance(run_dir: Path, cid: str, profile="low_loss_laminate", n=40, workers=4):
    from .validation.robustness import monte_carlo
    s = json.loads((run_dir / "summary.json").read_text())
    c = next((c for c in s["candidates"] if c["id"] == cid), None)
    if c is None:
        raise KeyError(cid)
    t = from_spec(TargetSpec(**s["spec"]))
    r, _ = monte_carlo(t, cell_of(FAMILIES.index(c["family"]), c["u"]), profile, n, workers=workers)
    c["tolerance"] = r
    (run_dir / "summary.json").write_text(json.dumps(s, indent=1))
    from .reports.html import write
    write(run_dir)
    return r


def retune(run_dir: Path, cid: str, max_solves=6, span_hz=0.6e9, progress=lambda f, m: None):
    """Rescale lx and ly of one candidate until its notch on the refined mesh sits at the requested frequency.

    The search runs on the standard mesh, whose frequency error (about 1 %) can exceed a narrow band.  One common
    factor on the two outer dimensions is enough to remove it; widths and gaps stay as they are.
    """
    from .em.adapters import FINE as FINE_MESH
    from .em.pmm import solve
    from .geometry.cells import build
    from .target import errors
    s = json.loads((run_dir / "summary.json").read_text())
    c = next((c for c in s["candidates"] if c["id"] == cid), None)
    if c is None:
        raise KeyError(cid)
    spec = TargetSpec(**s["spec"])
    t = from_spec(spec)
    k0 = np.abs(t.f - t.f0) <= span_hz / 2
    w = t.__class__(t.f[k0], t.s21[k0], t.tau[k0], t.f0, t.band[k0], t.mat)
    base = cell_of(FAMILIES.index(c["family"]), c["u"])
    rules = FabRules(spec.fab.min_width_mm, spec.fab.min_gap_mm)
    hist, x = [], 1.0
    for n in range(max_solves):
        progress(0.1 + 0.8 * n / max_solves, f"Refined-mesh simulation {n + 1}")
        cell = build(c["family"], {**base.params, "lx": base.params["lx"] * x, "ly": base.params["ly"] * x}, base.period_mm)
        bad = check(cell, rules)
        if bad:
            raise ValueError("Retuning would break the design rules: " + ", ".join(bad))
        r = solve(cell, t.mat, w.f, FINE_MESH)
        tau = group_delay(w.f, r.s21)
        i = int(tau.argmin())
        if tau[i] >= 0 or i in (0, len(tau) - 1):
            raise ValueError("No negative group delay near the requested frequency, so there is nothing to retune.")
        j, d, _ = errors(w, r.s21)
        hist.append(dict(scale=x, f_peak_ghz=float(w.f[i] / 1e9), delay_error=float(j), dmag_db=float(d)))
        if abs(w.f[i] - t.f0) <= 0.5e6 + 1:
            break
        if n and hist[-1]["f_peak_ghz"] != hist[-2]["f_peak_ghz"]:            # secant step on ln(size)
            a, b = hist[-2], hist[-1]
            g = np.log(b["scale"] / a["scale"]) / (b["f_peak_ghz"] - a["f_peak_ghz"])
            x = float(x * np.exp(np.clip(g * (t.f0 / 1e9 - b["f_peak_ghz"]), -0.05, 0.05)))
        else:
            x *= float(w.f[i] / t.f0)
    good = bool(j <= 0.20 and d <= 1.5)
    name = f"{cid}_retuned"
    out = dict(before=hist[0], after=hist[-1], simulations=len(hist), on_target=good, delay_center_ns=float(tau[np.argmin(abs(w.f - t.f0))] * 1e9),
               s21_db=float(db(r.s21)[np.argmin(abs(w.f - t.f0))]), params_mm={q: round(v, 4) for q, v in cell.params.items()}, file=f"{name}.gds")
    (run_dir / f"{name}.svg").write_text(svg(cell))
    (run_dir / f"{name}.json").write_text(to_json(cell))
    gds(cell, run_dir / f"{name}.gds")
    np.savetxt(run_dir / f"{name}_sparams.csv", np.c_[w.f, r.s11.real, r.s11.imag, r.s21.real, r.s21.imag, tau], delimiter=",", comments="",
               fmt="%.9g", header="frequency_hz,s11_re,s11_im,s21_re,s21_im,group_delay_s")
    c["retuned"] = out
    (run_dir / "summary.json").write_text(json.dumps(s, indent=1))
    return out


def independent_check(run_dir: Path, cid: str, solver="pmm-fine", workers=2, resolution=6, span_hz=0.8e9):
    """Repeat one candidate with a refined mesh, or with Meep, and store both results side by side."""
    from .em.adapters import FINE as FINE_MESH, MeepSolver
    from .em.pmm import SolverConfig, solve
    from .target import errors
    s = json.loads((run_dir / "summary.json").read_text())
    c = next((c for c in s["candidates"] if c["id"] == cid), None)
    if c is None:
        raise KeyError(cid)
    t = from_spec(TargetSpec(**s["spec"]))
    cell = cell_of(FAMILIES.index(c["family"]), c["u"])
    lo, hi = max(data.FINE[0], t.f0 - span_hz / 2), min(data.FINE[-1], t.f0 + span_hz / 2)
    f = data.FINE[(data.FINE >= lo - 1) & (data.FINE <= hi + 1)]
    if solver == "pmm-fine":
        a, b = solve(cell, t.mat, f), solve(cell, t.mat, f, FINE_MESH)
    elif solver == "meep":
        # both solvers use a conductivity loss model here, the only one the time-domain deck supports
        a = solve(cell, t.mat, f, SolverConfig(loss_model="conductivity"))
        b = MeepSolver(data.RAW / "meep", resolution, workers, pad_mm=10, pml_mm=15, t_ring_mm=2000).run(cell, t.mat, f)
    else:
        raise ValueError("solver must be pmm-fine or meep")
    r = {}
    for n, q in (("reference", a), ("check", b)):
        tau = group_delay(f, q.s21)
        i = int(tau.argmin())
        r[n] = dict(f_peak_ghz=float(f[i] / 1e9), delay_peak_ns=float(tau[i] * 1e9), s21_db=float(db(q.s21)[i]))
    w = t.__class__(f, t.s21[np.isin(data.FINE, f)], t.tau[np.isin(data.FINE, f)], t.f0, t.band[np.isin(data.FINE, f)], t.mat)
    j, d, _ = errors(w, b.s21)
    r.update(solver=solver, frequency_shift_pct=100 * (r["check"]["f_peak_ghz"] / r["reference"]["f_peak_ghz"] - 1),
             delay_error=float(j), dmag_db=float(d), still_on_target=bool(j <= 0.20 and d <= 1.5))
    c.setdefault("independent_check", {})[solver] = r
    (run_dir / "summary.json").write_text(json.dumps(s, indent=1))
    return r
