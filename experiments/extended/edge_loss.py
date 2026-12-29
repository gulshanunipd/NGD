"""Is the delay gap between the two solvers a copper-edge effect?  Both repeated with a lossless sheet.  -> results/extended/edge_loss.json"""
import sys, json, numpy as np
sys.path.insert(0, "experiments/extended")
import graded
from dataclasses import replace
from fem import run, peak
from fem_final import get
from gengnd.config import ROOT
out = {}
for n in ("nested", "fr4_3ghz"):
    c, m, f0 = get(n); f = np.arange(f0 * .955, f0 * 1.03, 5e5); q = replace(m, sigma=5.8e13); r = {}
    r["pmm"] = {str(d): peak(f, graded.solve(c, q, f, d).s21) for d in (.06, .03, .018)}
    r["fem"] = {str(h): peak(f, run(f"pec_{n}_{h}", c.rects, q, f, 2, h, .6, 3)["s21"]) for h in (.3, .15)}; out[n] = r; print(n, json.dumps(r), flush=True)
json.dump(out, open(ROOT / "results/extended/edge_loss.json", "w"), indent=1)
