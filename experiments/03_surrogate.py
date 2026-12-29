"""Forward surrogates.  Parts are independent and restartable:
  python 03_surrogate.py            run everything, three parts at a time
  python 03_surrogate.py part NAME  one of foster0..4, direct, cnn, rf, xgb
  python 03_surrogate.py combine    metrics, calibration, model card
"""
import json, subprocess, sys, time
import numpy as np
import torch
from gengnd import data, splits
from gengnd.config import ROOT, digest
from gengnd.geometry.cells import raster
from gengnd.models.surrogate import DirectNet, Ensemble, FosterNet, df_features, fit, predict
from gengnd.physics.ngd import group_delay, passivity
P = ROOT / "models/parts"
PARTS = [f"foster{i}" for i in range(5)] + ["direct", "cnn", "rf", "xgb"]
HP = dict(w=512, d=4, K=4, lr=1e-3, epochs=110, bs=64)


def setup():
    df, f, s11, s21 = data.read("v1")
    sp = splits.make(df)
    return df, f, s11.astype(np.complex64), s21.astype(np.complex64), sp, df_features(df)


def masks(df):
    from gengnd.optimization.search import cell_of
    from gengnd.geometry.cells import FAMILIES
    U = df[[f"u{i}" for i in range(7)]].values
    return np.array([raster(cell_of(FAMILIES.index(a), u))[24:] for a, u in zip(df.family, U)], np.float32)[:, None]


def part(name):
    torch.set_num_threads(2)
    df, f, a, b, sp, X = setup()
    tr, va = sp == "train", sp == "val"
    t = time.time()
    if name[:3] in ("fos", "dir", "cnn"):
        seed = int(name[-1]) if name.startswith("foster") else 0
        torch.manual_seed(seed)
        m = dict(fos=lambda: FosterNet(HP["K"], w=HP["w"], d=HP["d"]), dir=lambda: DirectNet(w=HP["w"], d=HP["d"]),
                 cnn=lambda: FosterNet(HP["K"], kind="cnn"))[name[:3]]()
        M = masks(df) if name == "cnn" else None
        m, h = fit(m, X[tr], a[tr], b[tr], f, X[va], a[va], b[va], None if M is None else M[tr], None if M is None else M[va],
                   epochs=60 if name == "cnn" else HP["epochs"], lr=HP["lr"], bs=HP["bs"], seed=seed, device="mps" if name == "cnn" else "cpu")
        m = m.cpu()
        torch.save(m.state_dict(), P / f"{name}.pt")
        p1, p2 = predict(m, torch.as_tensor(X), torch.as_tensor(f, dtype=torch.float32), None if M is None else torch.as_tensor(M), bs=256)
        p1, p2 = p1.numpy(), p2.numpy()
    else:
        from sklearn.decomposition import PCA
        Y = np.hstack([q[:, ::4] for q in (a.real, a.imag, b.real, b.imag)])
        pca = PCA(40).fit(Y[tr])
        Z = pca.transform(Y)
        if name == "rf":
            from sklearn.ensemble import RandomForestRegressor
            r = RandomForestRegressor(300, n_jobs=2, random_state=0, min_samples_leaf=2).fit(X[tr], Z[tr])
        else:
            from xgboost import XGBRegressor
            r = XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.06, subsample=0.8, n_jobs=2, random_state=0).fit(X[tr], Z[tr])
        q = pca.inverse_transform(r.predict(X)).reshape(len(X), 4, -1)
        g = f[::4]
        q = np.stack([[np.interp(f, g, v) for v in row] for row in q])
        p1, p2 = q[:, 0] + 1j * q[:, 1], q[:, 2] + 1j * q[:, 3]
        h = []
    np.savez(P / f"{name}.npz", s11=p1.astype(np.complex64), s21=p2.astype(np.complex64), hist=h, t=time.time() - t)
    print(name, round(time.time() - t), "s", "val", min(h) if len(h) else "", flush=True)


def scores(f, p1, p2, a, b, boot=500, seed=0):
    """Response errors on all cells; delay errors only on cells that have a resonance in band."""
    e = np.abs(p2 - b).mean(1)
    tp, tt = group_delay(f, p2), group_delay(f, b)
    i, j = tp.argmin(1), tt.argmin(1)
    r = (tt.min(1) < -0.5e-9) & (j > 40) & (j < 760)
    df0 = np.abs(f[i] - f[j])[r] / 1e6
    dt = np.abs(tp.min(1) / tt.min(1) - 1)[r]
    db = lambda x: 20 * np.log10(np.abs(x) + 1e-6)
    ph = np.abs(np.angle(p2 * np.conj(b)))
    rng = np.random.default_rng(seed)
    bs = [e[rng.integers(0, len(e), len(e))].mean() for _ in range(boot)]
    var = np.var(b, axis=0)
    return dict(n=len(e), n_res=int(r.sum()), s21_mae=float(e.mean()), s21_ci=[float(q) for q in np.percentile(bs, [2.5, 97.5])],
                s21_rmse=float(np.sqrt((np.abs(p2 - b) ** 2).mean())), s11_mae=float(np.abs(p1 - a).mean()),
                mag_db_mae=float(np.abs(db(p2) - db(b)).mean()), phase_deg_mae=float(np.degrees(ph.mean())),
                r2_mean=float(np.mean(1 - (np.abs(p2 - b) ** 2).mean(0) / var)),
                gd_mae_ns=float(np.abs(tp - tt)[r].mean() * 1e9), f0_err_mhz=float(np.median(df0)), f0_err_p90=float(np.percentile(df0, 90)),
                tau0_err=float(np.median(dt)), nonpassive=float((passivity(p1, p2).min(1) < -1e-3).mean()))


def combine():
    df, f, a, b, sp, X = setup()
    out = {}
    pr = {n: np.load(P / f"{n}.npz") for n in PARTS}
    ens = np.stack([pr[f"foster{i}"]["s21"] for i in range(5)])
    ens1 = np.stack([pr[f"foster{i}"]["s11"] for i in range(5)])
    for s in ("test", "ood"):
        k = sp == s
        out[s] = {n: scores(f, pr[n]["s11"][k], pr[n]["s21"][k], a[k], b[k]) for n in ("rf", "xgb", "direct", "cnn", "foster0")}
        out[s]["ensemble"] = scores(f, ens1[:, k].mean(0), ens[:, k].mean(0), a[k], b[k])
        out[s]["r2_by_f"] = (1 - (np.abs(ens[:, k].mean(0) - b[k]) ** 2).mean(0) / np.var(b[k], axis=0))[::20].tolist()
    m = ens.mean(0)
    sd = np.sqrt((np.abs(ens - m) ** 2).mean(0)).mean(1)
    er = np.abs(m - b).mean(1)
    from scipy.stats import spearmanr
    va, te, od = (sp == q for q in ("val", "test", "ood"))
    sc = float((er[va] / sd[va]).mean())
    cov = {s: {str(q): float(np.mean(er[k] <= np.quantile(er[va] / sd[va], q) * sd[k])) for q in (0.5, 0.8, 0.9, 0.95)} for s, k in (("test", te), ("ood", od))}
    out["uncertainty"] = dict(spearman_test=float(spearmanr(sd[te], er[te])[0]), spearman_ood=float(spearmanr(sd[od], er[od])[0]),
                              scale=sc, coverage=cov, sd_test=float(sd[te].mean()), sd_ood=float(sd[od].mean()))
    from sklearn.metrics import roc_auc_score
    out["uncertainty"]["ood_auc"] = float(roc_auc_score(np.r_[np.zeros(te.sum()), np.ones(od.sum())], np.r_[sd[te], sd[od]]))
    # threshold for the relative in-band spread used at design time
    tau = group_delay(f, b); rel = []
    for i in np.flatnonzero(va & (tau.min(1) < -0.5e-9)):
        j = tau[i].argmin(); q = slice(max(j - 8, 0), j + 9)
        rel.append(np.sqrt((np.abs(ens[:, i, q] - m[i, q]) ** 2).mean(0)).mean() / np.abs(m[i, q]).mean())
    out["ood_threshold"] = float(np.percentile(rel, 95))
    out["train_s"] = {n: float(pr[n]["t"]) for n in PARTS}
    ms = []
    for i in range(5):
        q = FosterNet(HP["K"], w=HP["w"], d=HP["d"]); q.load_state_dict(torch.load(P / f"foster{i}.pt", weights_only=True)); ms.append(q)
    E = Ensemble(ms)
    E.save(ROOT / "models/surrogate.pt")
    torch.set_num_threads(1)
    t = time.time(); E(X[:1000], f); out["ensemble_ms_per_design"] = (time.time() - t)
    out["hp"] = HP
    json.dump(out, open(ROOT / "results/surrogate.json", "w"), indent=1)
    np.savez(ROOT / "results/surrogate_unc.npz", sd=sd, er=er, sp=sp.astype(str))
    man = json.loads((ROOT / "data/manifests/v1.json").read_text())
    card = dict(name="GenNGD forward surrogate and generators", intended_use="Screening of planar cells, 2-4 GHz, normal incidence, 12 mm period. Never a substitute for full-wave validation.",
                dataset=dict(name="v1", content_hash=man["content_hash"], n=man["n_ok"]), surrogate=dict(out["test"]["ensemble"], ood_threshold=out["ood_threshold"], hp=HP),
                hashes=dict(surrogate=digest((ROOT / "models/surrogate.pt").read_bytes().hex())))
    (ROOT / "models/model_card.json").write_text(json.dumps(card, indent=1))
    for s in ("test", "ood"):
        for n, v in out[s].items():
            if n != "r2_by_f":
                print(s, n, {q: (round(w, 4) if isinstance(w, float) else w) for q, w in v.items() if q != "s21_ci"})
    print(json.dumps(out["uncertainty"]), out["ood_threshold"], out["ensemble_ms_per_design"])


if __name__ == "__main__":
    if len(sys.argv) > 2:
        part(sys.argv[2])
    elif len(sys.argv) > 1:
        combine()
    else:
        P.mkdir(parents=True, exist_ok=True)
        todo = [n for n in PARTS if not (P / f"{n}.npz").exists()]
        run = []
        while todo or run:
            run = [r for r in run if r.poll() is None]
            if todo and len(run) < 3:
                run.append(subprocess.Popen([sys.executable, __file__, "part", todo.pop(0)]))
            time.sleep(1)
        combine()
