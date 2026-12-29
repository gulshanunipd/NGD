"""Pareto ranking, diversity, surrogate-side NSGA-II and direct full-wave baselines.

A design is a row (g, u1..u7): g in [0,1) selects the family, u is the normalised shape.
"""
from __future__ import annotations
import warnings
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from ..config import PERIOD_MM
from ..em.pmm import SolverConfig, solve
from ..geometry.cells import FAMILIES, PARAMS, SHAPE_DIM, build, decode, pin
from ..geometry.validate import FabRules, check
from ..models.surrogate import features
from ..target import Target, errors

BAD = 10.0
warnings.filterwarnings("ignore", message="The balance properties of Sobol")      # budgets need not be powers of 2


def pack(fam, u):
    return np.c_[(np.asarray(fam) + 0.5) / len(FAMILIES), np.asarray(u)]


def unpack(x):
    x = np.atleast_2d(x)
    fam = np.minimum((x[:, 0] * len(FAMILIES)).astype(int), len(FAMILIES) - 1)
    return fam, pin(fam, np.clip(x[:, 1:], 0, 1))


def cell_of(fam, u):
    f = FAMILIES[int(fam)]
    return build(f, decode(f, u), PERIOD_MM)


def distance(fa, ua, fb, ub):
    """Mean absolute difference over used parameters; 1 between families."""
    if fa != fb:
        return 1.0
    k = len(PARAMS[FAMILIES[int(fa)]])
    return float(np.abs(np.asarray(ua)[:k] - np.asarray(ub)[:k]).mean())


def diverse(order, fam, u, k, dmin=0.05):
    """Greedy pick in the given order, skipping near-duplicates."""
    sel = []
    for i in order:
        if all(distance(fam[i], u[i], fam[j], u[j]) >= dmin for j in sel):
            sel.append(int(i))
            if len(sel) == k:
                break
    return sel


def pareto(F):
    fr = NonDominatedSorting().do(np.asarray(F))
    rank = np.empty(len(F), int)
    for r, idx in enumerate(fr):
        rank[idx] = r
    return rank


def surrogate_eval(ens, t: Target, fam, u):
    """Errors, loss and spread on the target band plus two guard samples."""
    b = np.flatnonzero(t.band)
    a, z = max(b[0] - 1, 0), min(b[-1] + 2, len(t.f))
    m = [t.mat.eps_r, t.mat.tan_d, t.mat.h_mm]
    s11, s21, sd, _ = ens(features(fam, u, np.tile(m, (len(u), 1))), t.f[a:z])
    sub = Target(t.f[a:z], t.s21[a:z], t.tau[a:z], t.f0, t.band[a:z], t.mat)
    j1, dm, ce = errors(sub, s21)
    k = sub.band
    return dict(J1=j1, dmag=dm, cplx=ce, il=-20 * np.log10(np.abs(s21[:, k])).mean(1),
                unc=sd[:, k].mean(1) / np.abs(s21[:, k]).mean(1))


def score(e):
    """Scalar target error used by every method for ordering."""
    return e["J1"] + e["cplx"]


def score_log(e):
    """The same score for one row of a Tracker log."""
    return e["J1"] + e["cplx"]


def refine(ens, t, fam, u, gens=30, pop=100, seed=0, rules=FabRules()):
    """NSGA-II on the surrogate started from the given designs (error, insertion loss, spread)."""
    class P(Problem):
        def __init__(self):
            super().__init__(n_var=1 + SHAPE_DIM, n_obj=3, xl=0.0, xu=1.0)

        def _evaluate(self, X, out, *a, **k):
            e = surrogate_eval(ens, t, *unpack(X))
            out["F"] = np.c_[score(e), e["il"], e["unc"]]
    r = minimize(P(), NSGA2(pop_size=pop, sampling=pack(fam, u)[:pop]), ("n_gen", gens), seed=seed, verbose=False)
    X = np.vstack([r.pop.get("X"), pack(fam, u)])
    f2, u2 = unpack(X)
    ok = np.array([not check(cell_of(a, b), rules) for a, b in zip(f2, u2)])
    return f2[ok], u2[ok]


def fullwave(t: Target, fam, u, cfg=SolverConfig()):
    c = cell_of(fam, u)
    if check(c):
        return None
    b = np.flatnonzero(t.band)                       # target band plus a guard for the derivative
    f = t.f[max(b[0] - 10, 0):b[-1] + 11]
    r = solve(c, t.mat, f, cfg)
    return r if r.converged else None


def window(t: Target, f):
    """The target restricted to the grid slice f."""
    i = int(np.argmin(np.abs(t.f - f[0])))
    k = slice(i, i + len(f))
    return Target(t.f[k], t.s21[k], t.tau[k], t.f0, t.band[k], t.mat)


class Tracker:
    """Counts full-wave calls and records the running best."""
    def __init__(self, t, budget):
        self.t, self.budget, self.log = t, budget, []

    def __call__(self, fam, u):
        r = fullwave(self.t, fam, u)
        if r is None:
            row = (BAD, BAD, BAD)
        else:
            w = window(self.t, r.f)
            row = tuple(float(v) for v in errors(w, r.s21))
        self.log.append(dict(fam=int(fam), u=[float(v) for v in u], J1=row[0], dmag=row[1], cplx=row[2],
                             il=float(-20 * np.log10(np.abs(r.s21[w.band])).mean()) if r is not None else BAD))
        return self.log[-1]


def direct(method, t: Target, budget, seed=0):
    """Full-wave-in-the-loop baselines without learning."""
    from scipy.stats import qmc
    tr = Tracker(t, budget)
    if method == "sobol":
        X = qmc.Sobol(1 + SHAPE_DIM, seed=seed).random(budget)
        for f, u in zip(*unpack(X)):
            tr(f, u)
    elif method == "grid":
        # conventional sweep: ring size x gap for every family at mid-range widths
        n = budget // len(FAMILIES)
        a = int(np.ceil(np.sqrt(n)))
        for f in range(len(FAMILIES)):
            for q in range(n):
                u = np.full(SHAPE_DIM, 0.5)
                u[0] = u[1] = (q % a + 0.5) / a
                u[3] = (q // a + 0.5) / a
                tr(f, u)
    else:
        class P(Problem):
            def __init__(self):
                super().__init__(n_var=1 + SHAPE_DIM, n_obj=1 if method == "ga" else 2, xl=0.0, xu=1.0)

            def _evaluate(self, X, out, *a, **k):
                e = [tr(f, u) for f, u in zip(*unpack(X))]
                s = [q["J1"] + q["cplx"] for q in e]
                out["F"] = np.array(s) if method == "ga" else np.c_[s, [q["il"] for q in e]]
        init = qmc.Sobol(1 + SHAPE_DIM, seed=seed).random(20)
        alg = (GA if method == "ga" else NSGA2)(pop_size=20, n_offsprings=10, sampling=init)
        minimize(P(), alg, ("n_evals", budget), seed=seed, verbose=False)
    return tr.log[:budget]
