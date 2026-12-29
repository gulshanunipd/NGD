"""Local dashboard.  One background worker; every route validates its input."""
from __future__ import annotations
import io
import json
import re
import threading
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from .. import pipeline
from ..config import TargetSpec
from ..target import from_spec

app = FastAPI(title="GenNGD", docs_url="/api/docs", redoc_url=None)
STATIC = Path(__file__).parent / "static"
JOBS: dict[str, dict] = {}
POOL = ThreadPoolExecutor(1)
LOCK = threading.Lock()


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec: TargetSpec
    n: int = Field(1000, ge=50, le=5000)
    finalists: int = Field(8, ge=1, le=16)
    seed: int = Field(0, ge=0, le=2**31 - 1)


class TolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: str = Field("low_loss_laminate", pattern="^(low_loss_laminate|standard_fr4)$")
    n: int = Field(40, ge=5, le=200)


def _dir(rid: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", rid) or rid.startswith("."):
        raise HTTPException(404, "Run not found")
    p = pipeline.RUNS / rid
    if not (p / "summary.json").exists():
        raise HTTPException(404, "Run not found")
    return p


def _start(fn):
    jid = uuid.uuid4().hex
    JOBS[jid] = dict(state="queued", progress=0.0, message="Waiting for the previous job")

    def work():
        J = JOBS[jid]
        J.update(state="running", message="Starting")
        try:
            J["result"] = fn(lambda p, m: J.update(progress=p, message=m))
            J.update(state="done", progress=1.0)
        except (ValueError, RuntimeError, KeyError) as e:
            J.update(state="failed", message=str(e))
        except Exception as e:  # keep the worker alive and tell the user
            J.update(state="failed", message=f"Unexpected {type(e).__name__}. See the terminal for details.")
            raise
    POOL.submit(work)
    return dict(job=jid)


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(STATIC / "index.html")


@app.post("/api/feasibility")
def feasibility(spec: TargetSpec):
    """Immediate physics check used while the form is being edited."""
    try:
        t = from_spec(spec)
    except ValueError as e:
        return dict(ok=False, message=str(e))
    k = np.abs(t.f - t.f0) < 0.3e9
    return dict(ok=True, notes=t.notes, loss_db=-t.t0_db, f=(t.f[k] / 1e9).tolist(), tau=(t.tau[k] * 1e9).tolist(),
                s21=(20 * np.log10(np.abs(t.s21[k]))).tolist())


@app.post("/api/runs", status_code=202)
def start(r: RunRequest):
    try:
        from_spec(r.spec)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return _start(lambda p: pipeline.run(r.spec, r.n, r.finalists, r.seed, progress=p)[1]["run_id"])


@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in JOBS:
        raise HTTPException(404, "Job not found. The server may have restarted; finished runs are listed under Runs.")
    return JOBS[jid]


@app.get("/api/runs")
def runs():
    o = []
    for p in sorted(pipeline.RUNS.glob("*/summary.json"), reverse=True)[:100]:
        s = json.loads(p.read_text())
        o.append(dict(run_id=s["run_id"], name=s["spec"]["name"], created=s["created"], n_validated=s["n_validated"],
                      n=len(s["candidates"]), f0=s["target"]["f0_ghz"], delay=s["target"]["delay_ns"]))
    return o


@app.get("/api/runs/{rid}")
def run(rid: str):
    p = _dir(rid)
    s = json.loads((p / "summary.json").read_text())
    f0 = s["target"]["f0_ghz"]
    T = np.genfromtxt(p / "target_curve.csv", delimiter=",", names=True)
    k = np.abs(T["frequency_hz"] / 1e9 - f0) < 0.3
    mag = lambda a, b: (20 * np.log10(np.hypot(a, b) + 1e-12)).round(3).tolist()
    s["curves"] = dict(f=(T["frequency_hz"][k] / 1e9).tolist(), tau=(T["group_delay_s"][k] * 1e9).round(4).tolist(),
                       s21=mag(T["s21_re"][k], T["s21_im"][k]))
    for c in s["candidates"]:
        q = p / f"{c['id']}_sparams.csv"
        if q.exists():
            d = np.genfromtxt(q, delimiter=",", names=True)[k]
            c["curves"] = dict(tau=(d["group_delay_s"] * 1e9).round(4).tolist(), s21=mag(d["s21_re"], d["s21_im"]),
                               s11=mag(d["s11_re"], d["s11_im"]))
    return s


@app.post("/api/runs/{rid}/candidates/{cid}/tolerance", status_code=202)
def tol(rid: str, cid: str, r: TolRequest):
    p = _dir(rid)
    if not re.fullmatch(r"C\d{2}", cid):
        raise HTTPException(404, "Candidate not found")

    def go(prog):
        prog(0.2, f"Simulating {r.n} perturbed copies")
        pipeline.tolerance(p, cid, r.profile, r.n)
        return rid
    return _start(go)


@app.post("/api/runs/{rid}/candidates/{cid}/retune", status_code=202)
def ret(rid: str, cid: str):
    p = _dir(rid)
    if not re.fullmatch(r"C\d{2}", cid):
        raise HTTPException(404, "Candidate not found")

    def go(prog):
        pipeline.retune(p, cid, progress=prog)
        return rid
    return _start(go)


@app.get("/api/runs/{rid}/report", response_class=HTMLResponse)
def rep(rid: str):
    return FileResponse(_dir(rid) / "report.html")


@app.get("/api/runs/{rid}/download")
def dl(rid: str):
    p, b = _dir(rid), io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(p.iterdir()):
            if f.is_file():
                z.write(f, f"{rid}/{f.name}")
    return Response(b.getvalue(), media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="{rid}.zip"'})
