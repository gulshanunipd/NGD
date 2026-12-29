"""MoM on meshes graded geometrically towards every copper edge (edge cell d0, doubling inwards)."""
import numpy as np
from gengnd.em import pmm
from gengnd.em.pmm import SolverConfig
def lines(d0, hmax):
    def f(edges, P, div, narrow):
        e = np.unique(np.round(np.r_[-P / 2, edges, P / 2], 9)); e = e[np.r_[True, np.diff(e) > 1e-6]]; out = [e[0]]
        for a, b in zip(e[:-1], e[1:]):
            L, s, d = b - a, [], d0
            while 2 * (sum(s) + d) < L and d < hmax: s.append(d); d *= 2
            r = L - 2 * sum(s); n = max(1, int(np.ceil(r / min(hmax, max(d, d0)) - 1e-9))); w = np.r_[s, np.full(n, r / n), s[::-1]]; out += list(a + np.cumsum(w))
        return np.array(out)
    return f
def solve(cell, m, f, d0, hmax=.45, modes=1.0, loss="constant_tan_d"):
    old = pmm._lines; pmm._lines = lines(d0, hmax)
    try: return pmm.solve(cell, m, f, SolverConfig(modes_per_cell=modes, max_modes=int(12 / d0 * modes) + 1, loss_model=loss))
    finally: pmm._lines = old
if __name__ == "__main__":
    import json, time
    from gengnd.config import ROOT
    from gengnd.geometry.cells import build, Material, Cell
    from gengnd.physics.ngd import group_delay, db
    A = (build("nested_srr", json.loads((ROOT / "results/cases.json").read_text())["fr4_3ghz"]["retuned"]["params_mm"]), Material(4.2, .02, 1.6), np.arange(2.9e9, 3.0801e9, .5e6))
    c = json.loads(str(np.load(ROOT / "data/raw/meep/check_nested_r8.npz")["config"])); B = (Cell("x", {}, 12., tuple(map(tuple, c["rects"]))), Material(c["eps_r"], c["tan_d"], c["h_mm"]), np.arange(2.3e9, 2.5e9, .5e6))
    for c, m, g in (A, B):
        for d0, h, k in ((.06, .45, 1), (.03, .45, 1), (.03, .3, 1), (.03, .45, 1.6), (.018, .45, 1)):
            t = time.time(); r = solve(c, m, g, d0, h, k); q = group_delay(g, r.s21); i = q.argmin(); print(d0, h, k, r.n_unknowns, g[i] / 1e9, round(q[i] * 1e9, 3), round(float(db(r.s21)[i]), 2), round(time.time() - t, 1), flush=True)
