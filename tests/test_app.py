import csv
import io
import json
import time
import zipfile
import pytest
from typer.testing import CliRunner
from gengnd import pipeline
from gengnd.cli import app as cli
from gengnd.config import ROOT, TargetSpec
needs_fit = pytest.mark.skipif(not (ROOT / "data/processed/q_model.json").exists(), reason="needs the fitted loss model")

READY = all((ROOT / f"models/{n}.pt").exists() for n in pipeline.GENERATORS) and (ROOT / "models/model_card.json").exists()
need = pytest.mark.skipif(not READY, reason="models not trained")
run = CliRunner().invoke
SPEC = dict(name="ui-test", ngd=dict(f_center_ghz=3.0, delay_ns=-3.0))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("runs")
    old, pipeline.RUNS = pipeline.RUNS, d
    yield d
    pipeline.RUNS = old


@pytest.fixture(scope="module")
def client(runs):
    from fastapi.testclient import TestClient
    from gengnd.web.app import app
    return TestClient(app)


@needs_fit
def test_validate_config_ok_and_errors(tmp_path):
    r = run(cli, ["validate-config", str(ROOT / "configs/target_fr4_3ghz.yaml")])
    assert r.exit_code == 0 and "valid" in r.output
    p = tmp_path / "bad.yaml"
    p.write_text("name: a\nngd: {f_center_ghz: 9, delay_ns: 2}\n")
    r = run(cli, ["validate-config", str(p)])
    assert r.exit_code == 2 and "ngd.f_center_ghz" in r.output and "Traceback" not in r.output
    assert run(cli, ["validate-config", str(tmp_path / "none.yaml")]).exit_code == 2


def test_simulate_command(tmp_path):
    r = run(cli, ["simulate", str(ROOT / "configs/design_nested_srr.yaml"), "--out", str(tmp_path)])
    assert r.exit_code == 0 and json.loads(r.output)["tau_min_raw_s"] < 0
    p = tmp_path / "d.yaml"
    p.write_text("family: srr\nparams: {lx: 8, ly: 8, w: 0.05, g: 0.5}\n")
    r = run(cli, ["simulate", str(p), "--out", str(tmp_path)])
    assert r.exit_code == 2 and "MIN_WIDTH" in r.output
    p.write_text("family: triangle\nparams: {}\n")
    assert run(cli, ["simulate", str(p)]).exit_code == 2


@pytest.mark.parametrize("bad", ["../x", "nope", "a/b"])
def test_report_rejects_unknown_runs(bad):
    assert run(cli, ["report", bad]).exit_code == 2


@pytest.fixture(scope="module")
def finished(runs):
    if not READY:
        pytest.skip("models not trained")
    return pipeline.run(TargetSpec(**SPEC), n=300, k=4, workers=1)


@need
def test_pipeline_outputs_and_traceability(finished):
    out, s = finished
    assert len(s["candidates"]) == 4 and len({c["candidate_uuid"] for c in s["candidates"]}) == 4
    for k in ("code_hash", "config_hash", "models", "dataset", "seed"):
        assert s["provenance"][k] not in (None, "")
    for c in s["candidates"]:
        assert c["manufacturable"]
        # only a full-wave result may validate a design
        assert (c["status"] == "validated") == (bool(c.get("fullwave")) and all(c["checks"].values()))
        for e in (".gds", ".svg", ".json", "_sparams.csv"):
            assert (out / f"{c['id']}{e}").stat().st_size > 0
        raw = pipeline.data.load(c["simulation_id"], pipeline.data.RAW / "runs" / s["run_id"])[3]
        assert raw["tag"]["run_id"] == s["run_id"]
    assert len(list(csv.DictReader(open(out / "candidates.csv")))) == 4
    assert "does not carry information" in (out / "report.html").read_text()


@need
def test_pipeline_repeats_with_same_seed(runs, finished):
    s2 = pipeline.run(TargetSpec(**SPEC), n=300, k=4, workers=1)[1]
    assert [c["params_mm"] for c in s2["candidates"]] == [c["params_mm"] for c in finished[1]["candidates"]]


@need
def test_cvae_route(runs):
    s = pipeline.run(TargetSpec(**SPEC), n=200, k=2, workers=1, generator="cvae")[1]
    assert s["provenance"]["generator"] == "cvae" and s["candidates"]
    with pytest.raises(ValueError):
        pipeline.run(TargetSpec(**SPEC), generator="magic")


@needs_fit
def test_index_and_feasibility(client):
    assert "GenNGD" in client.get("/").text
    r = client.post("/api/feasibility", json=SPEC).json()
    assert r["ok"] and len(r["f"]) == len(r["tau"])
    r = client.post("/api/feasibility", json=dict(SPEC, ngd=dict(f_center_ghz=3, delay_ns=-7.9))).json()
    assert not r["ok"] and "out of reach" in r["message"]


@pytest.mark.parametrize("ngd", [dict(f_center_ghz=1, delay_ns=-3), dict(f_center_ghz=3, delay_ns=1), dict(f_center_ghz="x", delay_ns=-1), {}])
def test_api_rejects_bad_input(client, ngd):
    assert client.post("/api/runs", json=dict(spec=dict(name="a", ngd=ngd))).status_code == 422


@pytest.mark.parametrize("p", ["/api/runs/..%2f..%2fetc", "/api/runs/none", "/api/runs/.hidden/report", "/api/jobs/zzz", "/api/runs/none/download"])
def test_api_404(client, p):
    assert client.get(p).status_code == 404


def test_api_rejects_html_in_name(client):
    assert client.post("/api/runs", json=dict(spec=dict(SPEC, name="<script>"))).status_code == 422


@need
def test_full_job_through_api(client):
    def wait(j):
        for _ in range(600):
            s = client.get("/api/jobs/" + j).json()
            if s["state"] in ("done", "failed"):
                return s
            time.sleep(0.2)
    s = wait(client.post("/api/runs", json=dict(spec=SPEC, n=200, finalists=2)).json()["job"])
    assert s["state"] == "done", s
    rid = s["result"]
    assert rid in [r["run_id"] for r in client.get("/api/runs").json()]
    d = client.get(f"/api/runs/{rid}").json()
    assert len(d["curves"]["f"]) == len(d["candidates"][0]["curves"]["tau"])
    z = zipfile.ZipFile(io.BytesIO(client.get(f"/api/runs/{rid}/download").content))
    assert any(n.endswith("report.html") for n in z.namelist()) and z.testzip() is None
    t = wait(client.post(f"/api/runs/{rid}/candidates/C01/tolerance", json=dict(n=5)).json()["job"])
    assert t["state"] == "done", t
    c = next(c for c in client.get(f"/api/runs/{rid}").json()["candidates"] if c["id"] == "C01")
    assert c["tolerance"]["n_ok"] == 5
    assert client.post(f"/api/runs/{rid}/candidates/C99/tolerance", json=dict(n=5)).status_code == 202


@needs_fit
def test_optimize_command_needs_no_models(tmp_path):
    r = run(cli, ["optimize", str(ROOT / "configs/target_fr4_3ghz.yaml"), "--budget", "24", "--method", "sobol", "--out", str(tmp_path / "o.json")])
    d = json.loads(r.output)
    assert r.exit_code == 0 and d["simulations"] == 24 and len(json.loads((tmp_path / "o.json").read_text())["log"]) == 24
    assert run(cli, ["optimize", str(ROOT / "configs/target_fr4_3ghz.yaml"), "--method", "magic"]).exit_code == 2


@need
def test_independent_check(finished):
    out, s = finished
    r = pipeline.independent_check(out, "C01")
    assert abs(r["frequency_shift_pct"]) < 1.5 and set(r) >= {"reference", "check", "still_on_target"}
    c = next(c for c in json.loads((out / "summary.json").read_text())["candidates"] if c["id"] == "C01")
    assert c["independent_check"]["pmm-fine"] == r
    with pytest.raises(KeyError):
        pipeline.independent_check(out, "C77")


def test_retune_moves_the_notch_onto_target(finished):
    out = finished[0] if isinstance(finished, tuple) else finished
    import json
    s = json.loads((out / "summary.json").read_text())
    cid = next(c["id"] for c in s["candidates"] if c["status"] == "validated")
    r = pipeline.retune(out, cid)
    assert abs(r["after"]["f_peak_ghz"] - s["target"]["f0_ghz"]) <= 1e-3
    assert r["on_target"] and r["simulations"] <= 6 and 0.95 < r["after"]["scale"] < 1.05
    assert all((out / f"{cid}_retuned{e}").exists() for e in (".gds", ".svg", ".json", "_sparams.csv"))
    assert next(c for c in json.loads((out / "summary.json").read_text())["candidates"] if c["id"] == cid)["retuned"] == r
    with pytest.raises(KeyError):
        pipeline.retune(out, "C77")
