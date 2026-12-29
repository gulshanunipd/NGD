"""Solver against a closed form (Marcuvitz strip grating) and against Meep.  -> results/solver.json"""
import json
from dataclasses import replace
import numpy as np
from gengnd.config import ROOT
from gengnd.em.adapters import FINE
from gengnd.em.pmm import C0, ETA0, SolverConfig, s_to_sheet, slab, solve
from gengnd.geometry.cells import Cell, Material
from gengnd.physics.ngd import db, group_delay
P = 12.0


def marcuvitz(w, lam):
    """Reactance of a zero-thickness inductive strip grating, normalised to eta0 (Waveguide Handbook, sec. 5.18)."""
    b = np.sin(np.pi * w / 2 / P); A = 1 / np.sqrt(1 - (P / lam) ** 2) - 1
    c = (1 - b * b) ** 2 * (2 * A * (1 - b * b / 4) + 4 * b * b * A * A) / 2
    return P / lam * (np.log(1 / b) + c / ((1 - b * b / 4) + b * b * A * (1 + b * b / 2 - b**4 / 8) + 2 * A * A * b**6))


out = dict(strip={}, meep={})
f = np.linspace(2e9, 4e9, 5); air = Material(1.0, 0.0, 1.6, 5.8e12, 35)
for w in (0.5, 1.0, 2.0, 4.0):
    for n, cfg in (("standard", SolverConfig()), ("fine", SolverConfig(base_div=80, edge_cells=16, modes_per_cell=1.5, max_modes=600))):
        r = solve(Cell("strip", {}, P, ((-w / 2, -P / 2, w / 2, P / 2),)), air, f, cfg)
        x = (1 / (s_to_sheet(r.s11, f, air) * ETA0)).imag
        out["strip"].setdefault(n, {})[str(w)] = float(100 * np.abs(x / marcuvitz(w, C0 * 1e3 / f) - 1).max())
D = ROOT / "data/raw/meep"
z = np.load(D / "check_slab_r4.npz"); c = json.loads(str(z["config"])); m = Material(c["eps_r"], c["tan_d"], c["h_mm"])
yin, t = slab(z["f"], m, SolverConfig(loss_model="conductivity")); v = 2 / (1 + yin * ETA0)
out["meep_slab"] = dict(s11=float(np.abs(z["s11"] - (v - 1)).max()), s21=float(np.abs(z["s21"] - t * v).max()))
row = lambda f, s: dict(f0_ghz=float(f[group_delay(f, s).argmin()] / 1e9), tau_ns=float(group_delay(f, s).min() * 1e9), s21_db=float(db(s)[group_delay(f, s).argmin()]))
for p in sorted(D.glob("check_nested_r*.npz")):
    z = np.load(p); c = json.loads(str(z["config"])); out["meep"][f"r{c['resolution']}"] = dict(row(z["f"], z["s21"]), wall_min=float(z["wall"]) / 60)
cell, m = Cell("x", {}, P, tuple(map(tuple, c["rects"]))), Material(c["eps_r"], c["tan_d"], c["h_mm"])
out["meep"]["pmm_standard"] = row(z["f"], solve(cell, m, z["f"], SolverConfig(loss_model="conductivity")).s21)
out["meep"]["pmm_fine"] = row(z["f"], solve(cell, m, z["f"], replace(FINE, loss_model="conductivity")).s21)
json.dump(out, open(ROOT / "results/solver.json", "w"), indent=1); print(json.dumps(out, indent=1))
