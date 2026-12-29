import json
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from gengnd.geometry.cells import FAMILIES, PARAMS, Cell, bias, build, decode, encode, mask_to_cell, raster
from gengnd.geometry.export import gds, svg, to_json
from gengnd.geometry.validate import FabRules, check, complexity, polygon

MID = {f: build(f, decode(f, [0.5] * 7)) for f in FAMILIES}


@pytest.mark.parametrize("fam", FAMILIES)
def test_midrange_cells_valid(fam):
    assert check(MID[fam]) == []
    assert complexity(MID[fam]) >= 8


@pytest.mark.parametrize("fam", FAMILIES)
def test_encode_decode_roundtrip(fam):
    u = np.linspace(0.1, 0.9, 7)
    k = len(PARAMS[fam])
    assert np.allclose(encode(fam, decode(fam, u))[:k], u[:k])


@settings(max_examples=60, deadline=None)
@given(st.sampled_from(FAMILIES), st.lists(st.floats(0, 1), min_size=7, max_size=7))
def test_valid_cells_really_obey_rules(fam, u):
    """Whatever the validator accepts keeps its topology when 0.09 mm is etched away from each edge."""
    c = build(fam, decode(fam, u))
    if check(c):
        return
    n = lambda p: len(getattr(p, "geoms", [p]))
    p = polygon(c)
    assert n(p.buffer(-0.09, join_style="mitre")) == n(p)
    assert n(p.buffer(0.09, join_style="mitre")) == n(p)
    x0, y0, x1, y1 = p.bounds
    assert max(abs(x0), abs(x1), abs(y0), abs(y1)) <= 5.9 + 1e-9


def r(*q):
    return Cell("srr", {}, 12.0, q)


@pytest.mark.parametrize("cell,code", [
    (r((0, -1, 0.1, 1)), "MIN_WIDTH"),
    (r((-1, -1, 0, 1), (0.1, -1, 1, 1)), "MIN_GAP"),
    (r((-7, -1, 0, 1)), "BOUNDARY"),
    (r((-1, 0, 1, 2)), "SYMMETRY"),
    (r((-3, -1, -1, 1), (1, -1, 3, 1)), "CONNECTIVITY"),
    (r((1, 1, 0, 0)), "DEGENERATE"),
    (r(), "DEGENERATE")])
def test_each_failure_code(cell, code):
    assert code in check(cell)


def test_user_rules_are_enforced():
    c = build("srr", dict(lx=8, ly=8, w=0.3, g=0.3))
    assert check(c) == [] and "MIN_WIDTH" in check(c, FabRules(0.5, 0.2)) and "MIN_GAP" in check(c, FabRules(0.2, 0.5))


def test_raster_area_and_symmetry():
    for c in MID.values():
        m = raster(c)
        a = polygon(c).area
        a = 144 - a if c.complement else a
        assert m.mean() * 144 == pytest.approx(a, rel=0.06)
        assert np.allclose(m, m[::-1])


def test_mask_roundtrip():
    c = build("srr", dict(lx=8, ly=8, w=0.5, g=0.5))
    q = mask_to_cell(raster(c) > 0.5)
    assert polygon(q).symmetric_difference(polygon(c)).area < 1e-6


def test_bias_changes_width_and_gap():
    c = bias(build("srr", dict(lx=8, ly=8, w=0.5, g=0.5)), 0.05)
    assert polygon(c).bounds[2] == pytest.approx(4.05)
    ys = [y for x0, y0, x1, y1 in c.rects for y in (y0, y1) if 0 < y < 1]
    assert min(ys) == pytest.approx(0.2)


@pytest.mark.parametrize("fam", FAMILIES)
def test_exports(fam, tmp_path):
    import gdstk
    c = MID[fam]
    p = tmp_path / "a.gds"
    gds(c, p)
    cell = gdstk.read_gds(str(p)).cells[0]
    area = sum(q.area() for q in cell.polygons if q.layer == 1)
    want = 144 - polygon(c).area if c.complement else polygon(c).area
    assert area == pytest.approx(want, rel=1e-4)
    assert svg(c).startswith("<svg") and json.loads(to_json(c))["family"] == fam
