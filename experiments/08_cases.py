"""Six specifications, run end to end.  python 08_cases.py design | checks | retune   -> results/cases.json

The specifications in configs/target_*.yaml were written before any of them was run.  Each case reports its
best validated design (lowest full-wave delay error), or its best miss when nothing passed.
"""
import json, sys
import numpy as np
from gengnd import data, pipeline
from gengnd.config import ROOT, load_target
from gengnd.em.adapters import FINE as FINE_MESH
from gengnd.em.pmm import solve
from gengnd.geometry.cells import FAMILIES
from gengnd.optimization.search import cell_of
from gengnd.physics.ngd import group_delay
from gengnd.target import errors, from_spec
from gengnd.validation.robustness import monte_carlo, pulse
OUT = ROOT / "results/cases.json"
CASES = sorted(p.stem.removeprefix("target_") for p in (ROOT / "configs").glob("target_*.yaml"))


def design():
    out = {}
    for n in CASES:
        d, s = pipeline.run(load_target(ROOT / f"configs/target_{n}.yaml"), 1000, 8, 0, workers=6)
        c = pipeline.run(load_target(ROOT / f"configs/target_{n}.yaml"), 1000, 8, 0, workers=6, generator="cvae")[1]
        out[n] = dict(n_validated_cvae=c["n_validated"], best_error_cvae=min(q["fullwave"]["J1_delay"] for q in c["candidates"] if "fullwave" in q),
                      run=str(d.relative_to(ROOT)), n_validated=s["n_validated"], n=len(s["candidates"]), wall_s=s["wall_s"],
                      manufacturable=s["n_manufacturable"], best=s["candidates"][0]["id"])
        print(n, out[n], flush=True)
        json.dump(out, open(OUT, "w"), indent=1)


def checks():
    out = json.loads(OUT.read_text())
    npz = {}
    for n, r in out.items():
        s = json.loads((ROOT / r["run"] / "summary.json").read_text())
        c = next(c for c in s["candidates"] if c["id"] == r["best"])
        t = from_spec(load_target(ROOT / f"configs/target_{n}.yaml"))
        if not s["n_validated"]:                      # a miss: record it, there is nothing to analyse further
            r.update(family=c["family"], status=c["status"], fullwave=c["fullwave"],
                     target=dict(f0_ghz=t.f0 / 1e9, delay_ns=t.tau0 * 1e9, s21_db=t.t0_db, notes=list(t.notes)))
            json.dump(out, open(OUT, "w"), indent=1)
            print(n, "missed", t.notes, flush=True)
            continue
        cell = cell_of(FAMILIES.index(c["family"]), c["u"])
        a, b = solve(cell, t.mat, data.FINE), solve(cell, t.mat, data.FINE, FINE_MESH)
        r.update(family=c["family"], params_mm=c["params_mm"], status=c["status"], fullwave=c["fullwave"], surrogate=c["surrogate"],
                 target=dict(f0_ghz=t.f0 / 1e9, delay_ns=t.tau0 * 1e9, s21_db=t.t0_db, notes=list(t.notes)))
        j, d, _ = errors(t, b.s21)
        ta, tb = group_delay(data.FINE, a.s21), group_delay(data.FINE, b.s21)
        r["fine_mesh"] = dict(delay_error=float(j), dmag_db=float(d), shift_mhz=float((data.FINE[tb.argmin()] - data.FINE[ta.argmin()]) / 1e6),
                              peak_ns=[float(ta.min() * 1e9), float(tb.min() * 1e9)], passes=bool(j <= .2 and d <= 1.5))
        # three independent ways of taking the derivative
        i = int(ta.argmin())
        r["derivative_ns"] = {m: float(group_delay(data.FINE, a.s21, method=m)[i] * 1e9) for m in ("log", "fd", "savgol")}
        r["tolerance"] = {p: monte_carlo(t, cell, p, 100, workers=6)[0] for p in ("low_loss_laminate", "standard_fr4")}
        f0 = float(data.FINE[i]); r["pulse"] = {}
        for bw in (2e6, 5e6, 10e6, 20e6, 40e6):
            q = pulse(data.FINE, a.s21, f0, bw)
            r["pulse"][f"{bw / 1e6:g}"] = {k: q[k] for k in ("advance_ns", "peak_ratio", "envelope_correlation")}
            if bw == 5e6:
                k = np.abs(q["t_ns"]) < 400
                npz.update({f"{n}_t": q["t_ns"][k], f"{n}_in": q["inp"][k], f"{n}_out": q["out"][k]})
        npz.update({f"{n}_target": t.s21, f"{n}_s21": a.s21, f"{n}_s11": a.s11, f"{n}_fine": b.s21, f"{n}_band": t.band})
        print(n, r["status"], r["family"], "fine", r["fine_mesh"], "tol", {p: v["pass_rate"] for p, v in r["tolerance"].items()},
              "neg@f0", {p: v["negative_at_f0_rate"] for p, v in r["tolerance"].items()}, "deriv", r["derivative_ns"], "pulse", r["pulse"], flush=True)
        json.dump(out, open(OUT, "w"), indent=1)
    np.savez(ROOT / "results/cases.npz", f=data.FINE, **npz)


def retune():
    out = json.loads(OUT.read_text())
    for n, r in out.items():
        if r["n_validated"]:
            r["retuned"] = pipeline.retune(ROOT / r["run"], r["best"])
            print(n, r["retuned"], flush=True)
    json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    dict(design=design, checks=checks, retune=retune)[sys.argv[1]]()
