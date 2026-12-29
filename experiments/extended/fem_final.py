"""Converged comparison of two independent solvers on the Table I cell and on all six final designs.  fem_final.py CASE [threads]  | report"""
import json, sys, numpy as np
sys.path.insert(0, "experiments/extended")
import graded
from fem import run, peak
from gengnd.config import ROOT, load_target
from gengnd.geometry.cells import build, Cell, Material
from trapped import cell as dcell
def get(n):
    if n == "nested":
        c = json.loads(str(np.load(ROOT / "data/raw/meep/check_nested_r8.npz")["config"])); return Cell("x", {}, 12., tuple(map(tuple, c["rects"]))), Material(c["eps_r"], c["tan_d"], c["h_mm"]), 2.4e9
    s = load_target(ROOT / f"configs/target_{n}.yaml"); m = Material(s.material.eps_r, s.material.tan_d, s.material.h_mm); f0 = s.ngd.f_center_ghz * 1e9
    if n.startswith("fr4"): return build("nested_srr", json.loads((ROOT / "results/cases.json").read_text())[n]["retuned"]["params_mm"]), m, f0
    h = json.loads((ROOT / "results/extended/trapped_v1.json").read_text())["designs"][n]["hist"][-1]; return dcell(h["a"], h["k"]), m, f0
if __name__ == "__main__":
    n = sys.argv[1]; c, m, f0 = get(n); th = int(sys.argv[2]) if len(sys.argv) > 2 else 4; f = np.arange(f0 * .955, f0 * 1.03, 2.5e5 if n.startswith("ro") else 5e5); out = dict(case=n, pmm=[], fem=[])
    k = c.period_mm / 12
    for d0 in (.12, .06, .03, .018): r = graded.solve(c, m, f, d0 * k, .45 * k); out["pmm"].append(dict(edge_mm=d0 * k, unknowns=r.n_unknowns, **peak(f, r.s21)))
    for o, he, hm in ((2, .5, .7), (2, .2, .6), (2, .1, .6)):
        z = run(f"final_{n}_{o}_{he}", c.rects, m, f, o, he * k, hm * k, th, period_mm=c.period_mm, pad_mm=14. * k); out["fem"].append(dict(order=o, edge_mm=he * k, unknowns=int(z["ndof"]), wall_s=float(z["wall"]), residual=float(z["residual"]), **peak(f, z["s21"])))
    (ROOT / f"results/extended/conv_{n}.json").write_text(json.dumps(out, indent=1))
    print(n, *["\n  P %.3f %.4f %.3f %.2f" % (q["edge_mm"], q["f0_ghz"], q["tau_ns"], q["s21_db"]) for q in out["pmm"]], *["\n  F %d %.3f %.4f %.3f %.2f %d %.0fs" % (q["order"], q["edge_mm"], q["f0_ghz"], q["tau_ns"], q["s21_db"], q["unknowns"], q["wall_s"]) for q in out["fem"]], flush=True)
