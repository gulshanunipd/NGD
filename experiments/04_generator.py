"""Generators and ablations.  python 04_generator.py [part NAME | combine]"""
import json, subprocess, sys, time
import numpy as np
import torch
from gengnd import data, splits
from gengnd.config import ROOT, digest
from gengnd.geometry.cells import Material
from gengnd.models import generative as G
from gengnd.models.surrogate import Ensemble, df_features
from gengnd.physics.ngd import group_delay
P = ROOT / "models/parts"
# name: (kind, condition mode, surrogate-loss weight, diversity weight)
VAR = {"cvae": ("cvae", "full", 1.0, 0.1), "cvae_desc": ("cvae", "descriptor", 1.0, 0.1), "cvae_nosur": ("cvae", "full", 0.0, 0.1),
       "cvae_nodiv": ("cvae", "full", 1.0, 0.0), "inverse_mlp": ("inverse_mlp", "full", 1.0, 0.0), "diffusion": ("diffusion", "full", 0.0, 0.0),
       # conditioned on simulated curves and, in equal number, on the ideal curve a user specification turns into
       "diffusion_mix": ("diffusion", "mixed", 0.0, 0.0), "cvae_mix": ("cvae", "mixed", 1.0, 0.1)}
MASK = {"mask": 1.0, "mask_noman": 0.0}


def setup(mode="full"):
    df, f, s11, s21 = data.read("v1")
    sp = splits.make(df)
    X = df_features(df)
    tau = group_delay(f, s21)
    j = tau.argmin(1)
    # generators learn from cells that have a resonance inside the operating band
    res = (tau.min(1) < -0.5e-9) & (j > 40) & (j < 760)
    # delay and frequency descriptors come from the fine grid, as they do at design time
    f0, t0 = f[j].copy(), tau.min(1).copy()
    for i in np.flatnonzero(res):
        t = group_delay(data.FINE, data.densify(s11[i], [Material(*df.loc[i, ["eps_r", "tan_d", "h_mm"]].astype(float))])[1][0])
        f0[i], t0[i] = data.FINE[t.argmin()], t.min()
    C = G.condition(f, s21, f0, t0, X[:, -3:], mode)
    return df, f, s21, sp, X, C, res


def ideal_conditions(df, X, C, idx):
    """Condition vectors of the ideal single-resonance curves with the delay, frequency and substrate of cells idx."""
    from gengnd.physics import theory
    from gengnd.target import ideal_curve, unloaded_q
    out = []
    for i in idx:
        m = Material(*df.loc[i, ["eps_r", "tan_d", "h_mm"]].astype(float))
        f0, tau0 = (C[i, 202] + 3) * 1e9, C[i, 203] * 5e-9
        q = unloaded_q(m)
        s = ideal_curve(f0, float(np.clip(theory.t0_from_delay(f0, tau0, q), 0.03, 0.97)), q, m)
        k = int(np.abs(data.FINE - f0).argmin())
        out.append(G.condition(data.FINE, s, f0, group_delay(data.FINE, s)[k], X[i, -3:])[0])
    return np.array(out)


def part(name):
    name, _, seed = name.partition("@")                 # "diffusion_mix@1": the same variant with training seed 1
    seed = int(seed or 0)
    torch.set_num_threads(2)
    t = time.time()
    if name in VAR:
        kind, mode, ls, ld = VAR[name]
        df, f, s21, sp, X, C, res = setup("full" if mode == "mixed" else mode)
        tr, va = (sp == "train") & res, (sp == "val") & res
        sur = Ensemble.load(ROOT / "models/surrogate.pt").models[0] if ls else None
        ep = 400 if kind == "diffusion" else 120
        Xt, Ct, St, Xv, Cv = X[tr], C[tr], s21[tr], X[va], C[va]
        if mode == "mixed":                         # twice the pairs, half the epochs: same number of updates
            Ct, Cv = (np.vstack([c, ideal_conditions(df, X, C, np.flatnonzero(k))]) for c, k in ((Ct, tr), (Cv, va)))
            Xt, St, Xv, ep = np.vstack([Xt, Xt]), np.vstack([St, St]), np.vstack([Xv, Xv]), ep // 2
        m, h = G.train_vector(kind, Xt, Ct, St, f, Xv, Cv, sur, l_sur=ls, l_div=ld, epochs=ep, seed=seed)
        G.save(m, P / (f"{name}_s{seed}.pt" if seed else f"{name}.pt"), dict(mode=mode))
    else:
        from importlib import import_module
        sys.path.insert(0, str(ROOT / "experiments"))
        df, f, s21, sp, X, C, res = setup()
        M = import_module("03_surrogate").masks(df)[:, 0] > 0.5
        tr, va = (sp == "train") & res, (sp == "val") & res
        m = G.train_mask(M[tr], C[tr], M[va], C[va], l_man=MASK[name])
        torch.save(m.state_dict(), P / f"{name}.pt")
        h = [0]
    print(name, "n", int(tr.sum()), round(time.time() - t), "s", round(float(min(h)), 4), flush=True)


def combine():
    import shutil
    c = json.loads((ROOT / "models/model_card.json").read_text())
    for n in ("diffusion", "cvae"):
        shutil.copy(P / f"{n}_mix.pt", ROOT / f"models/{n}.pt")
        c["hashes"][n] = digest((ROOT / f"models/{n}.pt").read_bytes().hex())
    c["hashes"].pop("generator", None)
    c["generator"] = dict(default="diffusion", alternative="cvae followed by NSGA-II", trained_on="resonant cells of the training split, each with its simulated and its ideal single-resonance curve as condition",
                          chosen_on="24 random validation specifications (results/bench_specval.json)")
    (ROOT / "models/model_card.json").write_text(json.dumps(c, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 2:
        part(sys.argv[2])
    elif len(sys.argv) > 1:
        combine()
    else:
        todo, run = [n for n in [*VAR, *MASK] if not (P / f"{n}.pt").exists()], []
        while todo or run:
            run = [r for r in run if r.poll() is None]
            if todo and len(run) < 3:
                run.append(subprocess.Popen([sys.executable, __file__, "part", todo.pop(0)]))
            time.sleep(1)
        combine()
