"""Command line.  Run `gengnd --help`."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Optional
import typer
import yaml
from pydantic import ValidationError
from .config import ROOT, load_target

app = typer.Typer(add_completion=False, no_args_is_help=True, pretty_exceptions_enable=False,
                  help="Generative design of negative-group-delay metasurfaces with full-wave validation.")


def fail(msg, code=2):
    typer.secho(f"Error: {msg}", fg="red", err=True)
    raise typer.Exit(code)


def _target(p):
    try:
        return load_target(p)
    except FileNotFoundError:
        fail(f"{p} does not exist")
    except ValidationError as e:
        fail("invalid target file\n" + "\n".join(f"  {'.'.join(map(str, q['loc'])) or 'file'}: {q['msg']}" for q in e.errors()))
    except (ValueError, yaml.YAMLError) as e:
        fail(str(e))


def _run(rid):
    import re
    p = ROOT / "runs" / rid
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", rid) or not (p / "summary.json").exists():
        fail(f"no run called {rid}. `gengnd runs` lists them.")
    return p


@app.command("validate-config")
def validate_config(target: Path):
    """Check a target file and report whether the physics allows it."""
    from .target import from_spec
    s = _target(target)
    try:
        t = from_spec(s)
    except ValueError as e:
        fail(str(e))
    typer.echo(f"Target '{s.name}' is valid: {t.tau0 * 1e9:.2f} ns at {t.f0 / 1e9:.3f} GHz, about {-t.t0_db:.1f} dB insertion loss.")
    for n in t.notes:
        typer.secho("Note: " + n, fg="yellow")


@app.command()
def simulate(design: Path, out: Path = ROOT / "data/raw/manual", solver: str = typer.Option("pmm", help="pmm or meep")):
    """Full-wave simulation of one design file (family, params, material)."""
    import numpy as np
    from . import data
    from .geometry.cells import PARAMS, Material, build
    from .geometry.validate import check
    if not design.exists():
        fail(f"{design} does not exist")
    try:
        d = yaml.safe_load(design.read_text())
        fam = d["family"]
        missing = {n for n, *_ in PARAMS[fam]} - set(d["params"])
        if missing:
            fail(f"missing parameters: {', '.join(sorted(missing))}")
        cell = build(fam, {k: float(v) for k, v in d["params"].items()}, float(d.get("period_mm", 12.0)))
        mat = Material(**{k: float(v) for k, v in d.get("material", {}).items()})
    except (KeyError, TypeError, AttributeError, ValueError, yaml.YAMLError) as e:
        fail(f"cannot read design: {e!r}")
    codes = check(cell)
    if codes:
        fail("design breaks the fabrication rules: " + ", ".join(codes))
    if solver == "meep":
        from .em.adapters import MeepSolver
        r = MeepSolver(ROOT / "data/raw/meep").run(cell, mat, data.FREQ)
        out.mkdir(parents=True, exist_ok=True)
        p = out / f"meep_{r.info['tag']}.npz"
        np.savez(p, f=r.f, s11=r.s11, s21=r.s21)
        typer.echo(str(p))
        return
    if solver != "pmm":
        fail("solver must be pmm or meep")
    sid, st = data.simulate(cell, mat, out, freq=data.FINE)
    if st != "ok":
        fail(f"simulation failed: {st}", 1)
    *_, meta = data.load(sid, out)
    typer.echo(json.dumps(dict(id=sid, **meta["metrics"]), indent=1))


@app.command("build-dataset")
def build_dataset(manifest: Path, workers: int = 4):
    """Run a DOE manifest (name, stage, seed, families) and build the processed dataset.  Restartable."""
    from . import data
    m = yaml.safe_load(manifest.read_text())
    jobs = [j for i, (f, n) in enumerate(m["families"].items()) for j in data.doe(f, int(n), int(m["seed"]) + i, dict(stage=m["stage"]))]
    raw = data.RAW / m["stage"]
    r = data.run_batch(jobs, raw, workers, progress=lambda a, b: typer.echo(f"{a}/{b}"))
    typer.echo(f"{sum(s == 'ok' for _, s in r)} of {len(r)} simulations succeeded")
    typer.echo(str(data.process([raw], m["name"])))


@app.command()
def augment(name: str, base: str = "pilot,core"):
    """Merge the full-wave results of all design runs with the base dataset into a new dataset version."""
    import re
    from . import data
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or (data.PROC / f"{name}.h5").exists():
        fail(f"'{name}' is not a new dataset name (letters, digits, dash, underscore)")
    raws = [data.RAW / b for b in base.split(",")] + sorted(p for p in (data.RAW / "runs").glob("*") if p.is_dir())
    data.process(raws, name)
    m = json.loads((ROOT / f"data/manifests/{name}.json").read_text())
    typer.echo(f"Dataset {name}: {m['n_ok']} samples, content hash {m['content_hash']}, by stage {m['by_stage']}")


def _script(name, args=()):
    import subprocess
    import sys
    raise typer.Exit(subprocess.call([sys.executable, str(ROOT / "experiments" / name), *args], cwd=ROOT))


@app.command("train-surrogate")
def train_surrogate():
    """Train the ensemble surrogate and the baselines, then write the model card."""
    _script("03_surrogate.py")


@app.command("train-generator")
def train_generator():
    """Train the cVAE, its ablations and the generative baselines."""
    _script("04_generator.py")


@app.command()
def generate(target: Path, n: int = typer.Option(1000, min=10, max=20000), finalists: int = typer.Option(8, "-k", min=1, max=40),
             seed: int = 0, workers: int = typer.Option(4, min=1, max=16),
             generator: str = typer.Option("diffusion", help="diffusion, or cvae followed by NSGA-II")):
    """Full design run: generate, optimise, validate with full-wave simulation, export."""
    from . import pipeline
    if generator not in pipeline.GENERATORS:
        fail("generator must be diffusion or cvae")
    s = _target(target)
    try:
        out, r = pipeline.run(s, n, finalists, seed, progress=lambda p, m: typer.echo(f"[{100 * p:3.0f}%] {m}"), workers=workers, generator=generator)
    except (ValueError, RuntimeError) as e:
        fail(str(e), 1)
    for x in r["notes"]:
        typer.secho("Note: " + x, fg="yellow")
    for c in r["candidates"]:
        w = c.get("fullwave", {})
        typer.echo(f"{c['id']}  {c['family']:<12} {c['status']:<14} delay {w.get('delay_center_ns', float('nan')):6.2f} ns"
                   f"  loss {w.get('J2_il_db', float('nan')):5.1f} dB  delay error {100 * w.get('J1_delay', float('nan')):3.0f}%")
    typer.echo(f"{r['n_validated']} of {len(r['candidates'])} designs validated. Report: {out / 'report.html'}")


@app.command()
def optimize(target: Path, method: str = typer.Option("nsga2", help="nsga2, ga, sobol or grid"),
             budget: int = typer.Option(200, min=12, max=5000), seed: int = 0, out: Optional[Path] = None):
    """Search with the full-wave solver only, without any trained model (the reference method)."""
    from .optimization.search import cell_of, direct, score_log
    from .target import from_spec
    if method not in ("nsga2", "ga", "sobol", "grid"):
        fail("method must be nsga2, ga, sobol or grid")
    s = _target(target)
    try:
        t = from_spec(s)
    except ValueError as e:
        fail(str(e), 1)
    log = sorted(direct(method, t, budget, seed), key=score_log)
    b = log[0]
    if b["J1"] >= 10:
        fail("no valid design was simulated; raise the budget", 1)
    c = cell_of(b["fam"], b["u"])
    r = dict(method=method, simulations=len(log), delay_error=b["J1"], magnitude_error_db=b["dmag"],
             on_target=b["J1"] <= 0.20 and b["dmag"] <= 1.5, family=c.family,
             params_mm={k: round(v, 4) for k, v in c.params.items()})
    typer.echo(json.dumps(r, indent=1))
    if out:
        out.write_text(json.dumps(dict(r, log=log), indent=1))


@app.command()
def validate(run_id: str, candidate: str, solver: str = typer.Option("pmm-fine", help="pmm-fine (refined mesh) or meep (slow)"),
             resolution: int = typer.Option(6, min=4, max=12), workers: int = typer.Option(2, min=1, max=8)):
    """Check one candidate again with a refined mesh or with the independent Meep solver."""
    from . import pipeline
    if solver not in ("pmm-fine", "meep"):
        fail("solver must be pmm-fine or meep")
    p = _run(run_id)
    try:
        typer.echo(json.dumps(pipeline.independent_check(p, candidate, solver, workers, resolution), indent=1))
    except KeyError:
        fail(f"run has no candidate {candidate}")
    except (RuntimeError, ValueError) as e:
        fail(str(e), 1)


@app.command()
def retune(run_id: str, candidate: str):
    """Move one candidate back on frequency with the refined mesh and write its corrected layout."""
    from . import pipeline
    try:
        typer.echo(json.dumps(pipeline.retune(_run(run_id), candidate), indent=1))
    except KeyError:
        fail(f"run has no candidate {candidate}")
    except (RuntimeError, ValueError) as e:
        fail(str(e), 1)


@app.command()
def tolerance(run_id: str, candidate: str, profile: str = "low_loss_laminate", n: int = typer.Option(40, min=5, max=1000)):
    """Monte Carlo tolerance analysis of one candidate."""
    from . import pipeline
    from .validation.robustness import PROFILES
    if profile not in PROFILES:
        fail(f"profile must be one of {', '.join(PROFILES)}")
    p = _run(run_id)
    try:
        typer.echo(json.dumps(pipeline.tolerance(p, candidate, profile, n), indent=1))
    except KeyError:
        fail(f"run has no candidate {candidate}")


@app.command()
def runs():
    """List finished runs."""
    for p in sorted((ROOT / "runs").glob("*/summary.json"), reverse=True):
        s = json.loads(p.read_text())
        typer.echo(f"{s['run_id']}  {s['n_validated']}/{len(s['candidates'])} validated")


@app.command()
def report(run_id: str):
    """Rebuild the HTML report of a run."""
    from .reports.html import write
    p = _run(run_id)
    write(p)
    typer.echo(str(p / "report.html"))


@app.command()
def dashboard(port: int = 8710, host: str = "127.0.0.1"):
    """Open the local web dashboard."""
    import uvicorn
    typer.echo(f"GenNGD dashboard: http://{host}:{port}")
    uvicorn.run("gengnd.web.app:app", host=host, port=port, log_level="warning")


if __name__ == "__main__":
    app()
