"""Raw simulation store and processed dataset.

Each run is one immutable ``raw/<dataset>/<id>.npz`` written atomically; the id is a UUID5 of
geometry, material and solver settings, so reruns skip finished work and never duplicate it.
Failures are kept as ``<id>.fail.json`` with a code.
"""
from __future__ import annotations
import datetime as dt
import json
import os
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from .config import F_MAX, F_MIN, N_F, PERIOD_MM, ROOT, digest
from .em.adapters import PMMSolver, geometry_dict, material_dict
from .em.pmm import SolverConfig
from .geometry.cells import FAMILIES, PARAMS, SHAPE_DIM, Cell, Material, build, decode, mask_to_cell
from .geometry.validate import FabRules, check
from .physics.ngd import metrics

NS = uuid.UUID("6f1d6f0e-5d0f-5c1a-9c55-2a8a1f0b7e11")
FREQ = np.linspace(F_MIN, F_MAX, N_F)              # storage grid of the dataset, 2.5 MHz
FINE = np.linspace(F_MIN, F_MAX, 4001)              # grid for every delay evaluation, 0.5 MHz
RAW, PROC = ROOT / "data/raw", ROOT / "data/processed"
MAT_BOUNDS = dict(eps_r=(3.0, 4.8), tan_d=(0.002, 0.03), h_mm=(0.5, 2.0))
SCHEMA_VERSION = "1.0"


def code_hash() -> str:
    src = Path(__file__).parent
    return digest([(str(p.relative_to(src)), p.read_text()) for d in ("em", "geometry", "physics")
                   for p in sorted((src / d).glob("*.py"))])


def ids(cell: Cell, mat: Material, cfg: SolverConfig, freq=FREQ):
    g = geometry_dict(cell)
    gid = str(uuid.uuid5(NS, json.dumps(g, sort_keys=True)))
    return gid, str(uuid.uuid5(NS, json.dumps([g, material_dict(mat), cfg.dict()] + ([] if len(freq) == N_F else [len(freq)]), sort_keys=True)))


def densify(s11, mats, f=FREQ, g=FINE):
    """Resample responses to grid g.

    The sheet impedance Zs is almost linear through a series resonance and Ys through a parallel
    one, so a cubic spline of whichever is smaller is far more accurate than a spline of S21.
    s11: (n, len(f)); mats: list of Material.  Returns s11, s21 on g.
    """
    from scipy.interpolate import CubicSpline
    from .em.pmm import ETA0, s_to_sheet, sheet_to_s
    A, B = [], []
    for s, m in zip(np.atleast_2d(s11), mats):
        y = s_to_sheet(s, f, m) * ETA0
        z = 1 / y
        zi, yi = CubicSpline(f, z)(g), CubicSpline(f, y)(g)
        use = np.interp(g, f, np.abs(z)) < 1
        a, b = sheet_to_s(np.where(use, 1 / zi, yi) / ETA0, g, m)
        A.append(a); B.append(b)
    return np.array(A), np.array(B)


def simulate(cell: Cell, mat: Material, out: Path, cfg=SolverConfig(), rules=FabRules(), tag: dict | None = None, freq=FREQ):
    """Run one cell and persist it.  Returns (id, status)."""
    gid, sid = ids(cell, mat, cfg, freq)
    out.mkdir(parents=True, exist_ok=True)
    path, fail = out / f"{sid}.npz", out / f"{sid}.fail.json"
    if path.exists():
        return sid, "ok"
    if fail.exists():
        return sid, json.loads(fail.read_text())["code"]
    solver = PMMSolver(cfg)
    meta = dict(schema=SCHEMA_VERSION, sample_id=sid, geometry_id=gid, geometry=geometry_dict(cell),
                material=material_dict(mat), solver=solver.settings(), source="simulated", tag=tag or {},
                provenance=dict(code_hash=code_hash(), timestamp=dt.datetime.now(dt.timezone.utc).isoformat()))
    code = "+".join(check(cell, rules))
    if not code:
        try:
            r = solver.run(cell, mat, freq)
            if not r.converged:
                code = "SOLVER_NOT_CONVERGED"
            elif not (np.isfinite(r.s21).all() and np.isfinite(r.s11).all()):
                code = "SOLVER_NONFINITE"
        except (np.linalg.LinAlgError, MemoryError, ValueError) as e:
            code = f"SOLVER_ERROR:{type(e).__name__}"
    if code:
        _atomic(fail, json.dumps(dict(meta, code=code)).encode())
        return sid, code
    meta.update(solver_info=r.info, metrics=metrics(r.f, r.s11, r.s21))
    tmp = out / f".{sid}.{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, f=r.f, s11=r.s11, s21=r.s21, meta=json.dumps(meta))
    os.replace(tmp, path)
    return sid, "ok"


def _atomic(path: Path, b: bytes):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(b)
    os.replace(tmp, path)


def _job(a):
    fam, u, mat, out, cfg, tag, freq = a
    if fam == "mask":
        cell = mask_to_cell(u, PERIOD_MM)
    else:
        cell = build(fam, decode(fam, u), PERIOD_MM)
    return simulate(cell, mat, Path(out), cfg, tag=tag, freq=freq)


def _pin():
    for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def run_batch(jobs, out: Path, workers=6, cfg=SolverConfig(), progress=None, freq=FREQ):
    """jobs: iterable of (family, u, Material, tag).  Order of results matches jobs."""
    _pin()  # children inherit the environment before importing numpy
    jobs = [(f, u, m, str(out), cfg, t, freq) for f, u, m, t in jobs]
    if workers <= 1 or len(jobs) < 4:
        return [_job(j) for j in jobs]
    res = [None] * len(jobs)
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(_job, j): i for i, j in enumerate(jobs)}
        for n, q in enumerate(as_completed(fut), 1):
            res[fut[q]] = q.result()
            if progress and n % 200 == 0:
                progress(n, len(jobs))
    return res


def load(sid: str, out: Path):
    d = np.load(out / f"{sid}.npz")
    return d["f"], d["s11"], d["s21"], json.loads(str(d["meta"]))


def doe(family: str, n: int, seed: int, tag: dict):
    """Scrambled Sobol design over 7 shape and 3 substrate variables."""
    from scipy.stats import qmc
    m = int(np.ceil(np.log2(max(n, 2))))
    U = qmc.Sobol(SHAPE_DIM + 3, seed=seed).random_base2(m)[:n]
    k = len(PARAMS[family])
    out = []
    for u in U:
        v = np.full(SHAPE_DIM, 0.5)
        v[:k] = u[:k]
        lo, hi = np.array(list(MAT_BOUNDS.values())).T
        e, t, h = lo + u[SHAPE_DIM:] * (hi - lo)
        out.append((family, v, Material(float(e), float(t), float(h)), dict(tag, u=v.tolist())))
    return out


def process(raws: list[Path], name: str) -> Path:
    """Collect raw runs into one HDF5 file plus a manifest with a content hash."""
    rows, S11, S21 = [], [], []
    fails = []
    for raw in raws:
        for p in sorted(raw.glob("*.npz")):
            d = np.load(p)
            m = json.loads(str(d["meta"]))
            step = (len(d["s11"]) - 1) // (N_F - 1)            # design runs are stored on the finer grid
            s11, s21 = d["s11"][::step], d["s21"][::step]
            S11.append(s11); S21.append(s21)
            u = m["tag"].get("u")
            q = Material(**m["material"])
            m["metrics"] = metrics(FINE, *(v[0] for v in densify(s11, [q])))
            rows.append(dict(sample_id=m["sample_id"], geometry_id=m["geometry_id"], family=m["geometry"]["family"],
                             stage=m["tag"].get("stage", ""), acquisition=m["tag"].get("acquisition", "doe"), **{f"u{i}": v for i, v in enumerate(u)},
                             **{k: m["material"][k] for k in ("eps_r", "tan_d", "h_mm")}, **m["metrics"],
                             n_unknowns=m["solver_info"]["n_unknowns"], residual=m["solver_info"]["residual"]))
        fails += [json.loads(p.read_text())["code"] for p in raw.glob("*.fail.json")]
    df = pd.DataFrame(rows).drop_duplicates("sample_id")
    S11, S21 = np.array(S11)[df.index], np.array(S21)[df.index]
    df = df.reset_index(drop=True)
    order = np.argsort(df.sample_id.values)
    df = df.iloc[order].reset_index(drop=True)
    PROC.mkdir(parents=True, exist_ok=True)
    out = PROC / f"{name}.h5"
    with h5py.File(out, "w") as h:
        h["frequency_hz"] = FREQ
        h.create_dataset("s11", data=S11[order], compression="gzip")
        h.create_dataset("s21", data=S21[order], compression="gzip")
        h.attrs["schema"] = SCHEMA_VERSION
    df.to_parquet(PROC / f"{name}.parquet")
    man = dict(name=name, schema=SCHEMA_VERSION, n_ok=len(df), n_failed=len(fails),
               failure_codes=pd.Series(fails, dtype=str).value_counts().to_dict(),
               by_family=df.family.value_counts().to_dict(), by_stage=df.stage.value_counts().to_dict(),
               content_hash=digest(df.sample_id.tolist()), code_hash=code_hash(),
               created=dt.datetime.now(dt.timezone.utc).isoformat())
    (ROOT / "data/manifests").mkdir(exist_ok=True)
    (ROOT / f"data/manifests/{name}.json").write_text(json.dumps(man, indent=1))
    return out


def read(name: str):
    with h5py.File(PROC / f"{name}.h5") as h:
        return pd.read_parquet(PROC / f"{name}.parquet"), h["frequency_hz"][:], h["s11"][:], h["s21"][:]


__all__ = ["simulate", "run_batch", "doe", "process", "read", "load", "FREQ", "FAMILIES"]
