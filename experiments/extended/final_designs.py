"""The three FR4 designs retuned on the edge-graded (converged) mesh, then computed by the finite-element solver.  final_designs.py pmm | fem CASE"""
import json, sys, numpy as np
sys.path.insert(0, "experiments/extended")
import graded
from fem import run, peak
from fabrication import CASES, best, cut
from gengnd.config import ROOT
from gengnd.em.pmm import solve
from gengnd.geometry.cells import build
from gengnd.geometry.validate import check
from gengnd.physics.ngd import group_delay
from gengnd.target import errors
R = ROOT / "results/extended"; D = .018
def one(n):
    c, t = best(n); w = cut(t, .15e9); x, H = 1., []
    for _ in range(7):
        cc = build(c.family, {**c.params, "lx": c.params["lx"] * x, "ly": c.params["ly"] * x}); s = graded.solve(cc, t.mat, w.f, D).s21; p = peak(w.f, s); j, d, _ = errors(w, s); H.append(dict(scale=x, J1=float(j), dmag=float(d), **p)); f = p["f0_ghz"] * 1e9
        if abs(f - t.f0) < .6e6: break
        x *= f / t.f0 if len(H) < 2 else float(np.exp(np.clip(np.log(H[-1]["scale"] / H[-2]["scale"]) / ((H[-1]["f0_ghz"] - H[-2]["f0_ghz"]) * 1e9) * (t.f0 - f), -.03, .03)))
    s0 = solve(cc, t.mat, w.f).s21; j, d, _ = errors(w, s0)
    return n, dict(params_mm=cc.params, rules=check(cc), hist=H, standard_mesh=dict(J1=float(j), **peak(w.f, s0)), band_mhz=float(w.band.sum() * .5))
if __name__ == "__main__":
    P = R / "final_designs.json"
    if sys.argv[1] == "pmm":
        out = dict(map(one, CASES)); P.write_text(json.dumps(out, indent=1))
        for n, d in out.items(): print(n, d["params_mm"], d["rules"], len(d["hist"]), d["hist"][-1], d["standard_mesh"], d["band_mhz"], flush=True)
    else:
        n = sys.argv[2]; d = json.loads(P.read_text())[n]; _, t = best(n); w = cut(t, .15e9); c = build("nested_srr", d["params_mm"]); z = run(f"last_{n}", c.rects, t.mat, w.f, 2, .1, .6, 4); s = z["s21"]; j, m, _ = errors(w, s); p = peak(w.f, s); g = w.f + (p["f0_ghz"] * 1e9 - t.f0); q = np.interp(g, w.f, s.real) + 1j * np.interp(g, w.f, s.imag); ja, ma, _ = errors(w, q)
        r = dict(J1=float(j), dmag=float(m), aligned=dict(J1=float(ja), dmag=float(ma)), residual=float(z["residual"]), unknowns=int(z["ndof"]), **p); (R / f"final_fem_{n}.json").write_text(json.dumps(r)); print(n, r, flush=True)
