"""The retuned designs and the double-split designs in the finite-element solver.  fem_designs.py CASE [order h_edge h_metal threads]"""
import json, sys, numpy as np
sys.path.insert(0, "experiments/extended")
from fem import run, peak
from gengnd.config import ROOT, load_target
from gengnd.em.adapters import FINE
from gengnd.em.pmm import solve
from gengnd.geometry.cells import build
from gengnd.target import errors, from_spec
from trapped import cell as dcell
n = sys.argv[1]; o, he, hm, th = int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
t = from_spec(load_target(ROOT / f"configs/target_{n}.yaml"))
if n.startswith("fr4"): c = build("nested_srr", json.loads((ROOT / "results/cases.json").read_text())[n]["retuned"]["params_mm"])
else: h = json.loads((ROOT / "results/extended/trapped.json").read_text())["designs"][n]["hist"][-1]; c = dcell(h["a"], h["k"])
k = np.abs(t.f - t.f0) <= .2e9; w = t.__class__(t.f[k], t.s21[k], t.tau[k], t.f0, t.band[k], t.mat); f = w.f
z = run(f"{n}_o{o}_{he}", c.rects, t.mat, f, o, he, hm, th, period_mm=c.period_mm); a = solve(c, t.mat, f, FINE)
out = dict(case=n, ndof=int(z["ndof"]), wall=float(z["wall"]), residual=float(z["residual"]), fem=peak(f, z["s21"]), pmm=peak(f, a.s21), J_fem=[float(v) for v in errors(w, z["s21"])], J_pmm=[float(v) for v in errors(w, a.s21)])
(ROOT / f"results/extended/fem_{n}_o{o}_{he}.json").write_text(json.dumps(out, indent=1)); print(out, flush=True)
