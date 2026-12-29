"""Solver adapters.  A record never depends on which solver produced it."""
from __future__ import annotations
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol
import numpy as np
from ..config import ROOT, digest
from ..geometry.cells import Cell, Material
from . import pmm


@dataclass
class SParams:
    f: np.ndarray
    s11: np.ndarray
    s21: np.ndarray
    converged: bool
    info: dict


class Solver(Protocol):
    name: str
    version: str
    def run(self, cell: Cell, mat: Material, f: np.ndarray) -> SParams: ...


class PMMSolver:
    name, version = "gengnd-pmm", pmm.VERSION

    def __init__(self, cfg: pmm.SolverConfig = pmm.SolverConfig()):
        self.cfg = cfg

    def settings(self):
        return dict(name=self.name, version=self.version, boundary="periodic (Floquet), normal incidence, E||y",
                    ports="zero-order plane waves; planes: sheet, far slab face", **self.cfg.dict())

    def run(self, cell, mat, f):
        r = pmm.solve(cell, mat, f, self.cfg)
        return SParams(r.f, r.s11, r.s21, r.converged,
                       dict(n_unknowns=r.n_unknowns, n_snapshots=r.n_snapshots, residual=r.residual))


FINE = pmm.SolverConfig(base_div=40, edge_cells=4, modes_per_cell=1.5, max_modes=260)


class MeepSolver:
    """Runs the Meep deck in its isolated environment (see docs/INSTALL)."""
    name, version = "meep", "1.36.0"

    def __init__(self, workdir: Path, resolution=6, np_=4, env=ROOT / ".tools/mamba/envs/meep/bin", **deck):
        self.workdir, self.res, self.np, self.env, self.deck = Path(workdir), resolution, np_, Path(env), deck

    def run(self, cell, mat, f):
        if cell.complement:
            raise ValueError("Meep deck supports drawn-metal cells only")
        if not (self.env / "python").exists():
            raise RuntimeError(f"Meep environment not found at {self.env}")
        deck = dict(self.deck, resolution=self.res, period_mm=cell.period_mm, h_mm=mat.h_mm, eps_r=mat.eps_r,
                    tan_d=mat.tan_d, f_ref_hz=2.5e9, f_min_hz=float(f[0]), f_max_hz=float(f[-1]),
                    n_freq=len(f), rects=cell.rects)
        tag = digest(deck)
        self.workdir.mkdir(parents=True, exist_ok=True)
        i, o, log = (self.workdir / f"{tag}.{e}" for e in ("json", "npz", "log"))
        i.write_text(json.dumps(deck))
        if not o.exists():
            with open(log, "w") as fh:
                subprocess.run([str(self.env / "mpirun"), "-np", str(self.np), str(self.env / "python"),
                                str(Path(__file__).parent / "templates/meep_cell.py"), str(i), str(o)],
                               stdout=fh, stderr=subprocess.STDOUT, check=True,
                               env={"OMP_NUM_THREADS": "1", "PATH": f"{self.env}:/usr/bin:/bin"})
        d = np.load(o)
        return SParams(d["f"], d["s11"], d["s21"], True, dict(wall_s=float(d["wall"]), tag=tag))


def geometry_dict(cell: Cell) -> dict:
    return dict(family=cell.family, params=cell.params, period_mm=cell.period_mm, complement=cell.complement,
                rects=[list(r) for r in cell.rects] if cell.family == "mask" else None)


def material_dict(m: Material) -> dict:
    return asdict(m)
