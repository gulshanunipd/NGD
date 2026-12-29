import json
import os
import numpy as np
import pytest
from gengnd import data, splits
from gengnd.geometry.cells import Material, build, decode

HAVE = (data.PROC / "v1.h5").exists()


def test_simulate_is_deterministic_and_restartable(tmp_path):
    c = build("srr", decode("srr", [0.5] * 7))
    a = data.simulate(c, Material(), tmp_path)
    p = tmp_path / f"{a[0]}.npz"
    t = os.stat(p).st_mtime_ns
    assert data.simulate(c, Material(), tmp_path) == a and os.stat(p).st_mtime_ns == t
    f, s11, s21, m = data.load(a[0], tmp_path)
    assert f.shape == s21.shape == (801,) and np.iscomplexobj(s21)
    for k in ("sample_id", "geometry_id", "geometry", "material", "solver", "metrics", "provenance", "source"):
        assert k in m
    assert m["source"] == "simulated" and not list(tmp_path.glob(".*tmp*"))


def test_failures_are_recorded(tmp_path):
    c = build("srr", dict(lx=8, ly=8, w=0.1, g=0.5))
    sid, code = data.simulate(c, Material(), tmp_path)
    assert code == "MIN_WIDTH" and json.loads((tmp_path / f"{sid}.fail.json").read_text())["code"] == code


def test_ids_change_with_any_input():
    c = build("srr", decode("srr", [0.5] * 7))
    from gengnd.em.pmm import SolverConfig
    i = {data.ids(c, m, s)[1] for m, s in [(Material(), SolverConfig()), (Material(4.3), SolverConfig()), (Material(), SolverConfig(edge_cells=3))]}
    assert len(i) == 3


def test_doe_within_bounds():
    for fam, u, m, t in data.doe("meander", 50, 1, {}):
        assert 0 <= u.min() and u.max() <= 1 and 3 <= m.eps_r <= 4.8 and 0.5 <= m.h_mm <= 2


@pytest.mark.skipif(not HAVE, reason="dataset not built")
def test_processed_dataset_integrity():
    df, f, a, b = data.read("v1")
    assert len(df) == len(a) == len(b) and df.sample_id.is_unique
    assert np.isfinite(b).all() and (1 - abs(a) ** 2 - abs(b) ** 2).min() > -1e-9
    r = df.sample(5, random_state=0)
    for i, q in r.iterrows():
        g = data.load(q.sample_id, data.RAW / q.stage)
        assert np.array_equal(g[2], b[i])


@pytest.mark.skipif(not HAVE, reason="dataset not built")
def test_split_has_no_leakage():
    df, *_ = data.read("v1")
    s = splits.make(df)
    assert set(df.family[s == "ood"]) == {splits.OOD_FAMILY} and splits.OOD_FAMILY not in set(df.family[s != "ood"])
    g = {k: set(df.geometry_id[s == k]) for k in set(s)}
    assert not g["train"] & g["test"] and not g["train"] & g["val"]
    assert (np.isin(s, ["test", "ood"])).mean() >= 0.15
    assert (splits.make(df) == s).all()


@pytest.mark.parametrize("tan_d", [0.002, 0.02])
def test_densify_matches_direct_fine_sweep(tan_d):
    """Low-loss notches are narrower than the 2.5 MHz storage grid; delays must still be right."""
    from gengnd.em.pmm import solve
    from gengnd.physics.ngd import group_delay
    m = Material(3.55, tan_d, 1.5)
    for fam in ("nested_srr", "srr", "coupled_srr"):
        c = build(fam, decode(fam, [0.7] * 7))
        a, b = solve(c, m, data.FREQ), solve(c, m, data.FINE)
        s = data.densify(a.s11, [m])[1][0]
        assert np.abs(s - b.s21).max() < 2e-3
        assert group_delay(data.FINE, s).min() == pytest.approx(group_delay(data.FINE, b.s21).min(), rel=0.01)


def test_design_runs_can_be_merged_into_a_new_version(tmp_path, monkeypatch):
    """Fine-grid run results and coarse DOE results share one dataset; the acquisition label survives."""
    monkeypatch.setattr(data, "PROC", tmp_path / "proc"); monkeypatch.setattr(data, "ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    c, m = build("srr", decode("srr", [0.5] * 7)), Material()
    c2 = build("srr", decode("srr", [0.6] * 7))
    data.simulate(c, m, tmp_path / "a", tag=dict(stage="core", u=[0.5] * 7))
    data.simulate(c2, m, tmp_path / "b", tag=dict(stage="run", u=[0.6] * 7, acquisition="pareto_shortlist"), freq=data.FINE)
    data.process([tmp_path / "a", tmp_path / "b", tmp_path / "a"], "x")
    df, f, s11, s21 = data.read("x")
    assert len(df) == 2 and s21.shape == (2, 801) and set(df.acquisition) == {"doe", "pareto_shortlist"}
    from gengnd.em.pmm import solve
    i = int(np.flatnonzero(df.acquisition == "pareto_shortlist")[0])
    assert np.allclose(s21[i], solve(c2, m, data.FREQ).s21, atol=1e-4)
