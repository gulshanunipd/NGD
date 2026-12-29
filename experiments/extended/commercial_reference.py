"""Writes commercial_check/reference/<case>.csv: target, moment-method and finite-element S21 of one final design."""
import json, sys, numpy as np
sys.path.insert(0, "experiments/extended")
import graded
from fabrication import best, cut
from gengnd.config import ROOT
from gengnd.geometry.cells import build
from gengnd.target import errors
n = sys.argv[1]
_, t = best(n); w = cut(t, .15e9)
c = build("nested_srr", json.loads((ROOT / "results/extended/final_designs.json").read_text())[n]["params_mm"])
z = np.load(ROOT / f"data/raw/fem/last_{n}.npz"); assert np.allclose(z["f"], w.f)
m = graded.solve(c, t.mat, w.f, .018).s21; e = z["s21"]
print(n, "MoM", errors(w, m)[:2], "FEM", errors(w, e)[:2])
np.savetxt(ROOT / f"commercial_check/reference/{n}.csv", np.c_[w.f, w.band, w.s21.real, w.s21.imag, w.tau, m.real, m.imag, e.real, e.imag], delimiter=",", fmt=["%.0f", "%d"] + ["%.9e"] * 7, comments="",
           header="f_hz,in_band,target_re,target_im,target_delay_s,mom_re,mom_im,fem_re,fem_im")
