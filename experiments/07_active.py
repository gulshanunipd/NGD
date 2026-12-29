"""Active learning on the training pool, replayed offline.  python 07_active.py [part STRATEGY SEED | report]

All labels exist already, so acquisition is replayed: a strategy only sees the labels it has asked for.
Every strategy of one seed starts from the same 400 random cells and adds 200 per round.
"""
import json, os, subprocess, sys, time
import numpy as np
import torch
from importlib import import_module
from gengnd.config import ROOT
from gengnd.models.surrogate import Ensemble, FosterNet, fit
from gengnd.physics.ngd import group_delay
sys.path.insert(0, str(ROOT / "experiments"))
S3 = import_module("03_surrogate")
N0, STEP, ROUNDS, MEMBERS, SEEDS = 400, 200, 3, 3, 4
STRATS = ["random", "uncertainty", "ngd_uncertainty"]
P = ROOT / "results/active"


def part(strategy, seed):
    torch.set_num_threads(2)
    df, f, a, b, sp, X = S3.setup()
    pool, va, te = (np.flatnonzero(sp == s) for s in ("train", "val", "test"))
    va = np.random.default_rng(0).choice(va, 150, replace=False)
    rng = np.random.default_rng(seed)
    have = list(rng.choice(pool, N0, replace=False))
    out = []
    for r in range(ROUNDS + 1):
        ms = []
        for i in range(MEMBERS):
            torch.manual_seed(100 * seed + i)
            m, _ = fit(FosterNet(4), X[have], a[have], b[have], f, X[va], a[va], b[va], epochs=90, lr=1e-3, bs=32, seed=100 * seed + i)
            ms.append(m)
        E = Ensemble(ms)
        p1, p2, _, _ = E(X[te], f)
        s = S3.scores(f, p1, p2, a[te], b[te], boot=1)
        out.append(dict(strategy=strategy, seed=seed, n=len(have), **{k: s[k] for k in ("s21_mae", "gd_mae_ns", "tau0_err", "f0_err_mhz")}))
        if r == ROUNDS:
            break
        rest = np.setdiff1d(pool, have)
        if strategy == "random":
            new = rng.choice(rest, STEP, replace=False)
        else:
            _, q, sd, _ = E(X[rest], f[::4])
            v = sd.mean(1)
            if strategy == "ngd_uncertainty":           # favour cells predicted to resonate in band
                t = group_delay(f[::4], q)
                v = v * (1 + 2 * (t.min(1) < -0.3e-9))
            new = rest[np.argsort(-v)[:2 * STEP]]
            new = rng.choice(new, STEP, replace=False)  # thin the top 2x to avoid near-duplicates
        have += list(new)
    P.mkdir(parents=True, exist_ok=True)
    (P / f"{strategy}_{seed}.json").write_text(json.dumps(out))
    print(strategy, seed, [round(o["s21_mae"], 4) for o in out], flush=True)


def report():
    R = [o for p in sorted(P.glob("*.json")) for o in json.loads(p.read_text())]
    out = {}
    for s in STRATS:
        for n in range(N0, N0 + ROUNDS * STEP + 1, STEP):
            q = [o for o in R if o["strategy"] == s and o["n"] == n]
            out.setdefault(s, {})[n] = {k: [o[k] for o in sorted(q, key=lambda o: o["seed"])] for k in ("s21_mae", "gd_mae_ns", "tau0_err")}
    json.dump(out, open(ROOT / "results/active.json", "w"), indent=1)
    for s, v in out.items():
        print(s, {n: (round(np.mean(q["s21_mae"]), 4), round(np.std(q["s21_mae"], ddof=1), 4), round(np.mean(q["gd_mae_ns"]), 3)) for n, q in v.items()})


if __name__ == "__main__":
    if len(sys.argv) > 2:
        part(sys.argv[2], int(sys.argv[3]))
    elif len(sys.argv) > 1:
        report()
    else:
        todo, run = [(s, i) for i in range(SEEDS) for s in STRATS if not (P / f"{s}_{i}.json").exists()], []
        while todo or run:
            run = [r for r in run if r.poll() is None]
            if todo and len(run) < 3:
                s, i = todo.pop(0); run.append(subprocess.Popen([sys.executable, __file__, "part", s, str(i)]))
            time.sleep(1)
        report()
