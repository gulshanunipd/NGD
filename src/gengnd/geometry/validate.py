"""Design-rule checks.  Works on the exact polygon union, not on a raster."""
from __future__ import annotations
from dataclasses import dataclass
from shapely.geometry import box
from shapely.ops import unary_union
from .cells import Cell


@dataclass(frozen=True)
class FabRules:
    min_width_mm: float = 0.20
    min_gap_mm: float = 0.20


def polygon(cell: Cell):
    """Drawn shape (metal, or slot for a complementary cell)."""
    return unary_union([box(*r) for r in cell.rects])


def _opens_away(poly, d):
    """True if a morphological opening of half-width d/2 removes area."""
    h = d / 2 * 0.999
    o = poly.buffer(-h, join_style="mitre").buffer(h, join_style="mitre")
    return poly.difference(o.buffer(1e-6, join_style="mitre")).area > 1e-6


def check(cell: Cell, rules: FabRules = FabRules()) -> list[str]:
    """Return failure codes; an empty list means the cell is manufacturable."""
    if not cell.rects or any(x1 <= x0 or y1 <= y0 for x0, y0, x1, y1 in cell.rects):
        return ["DEGENERATE"]
    err, P = [], cell.period_mm
    poly = polygon(cell)
    x0, y0, x1, y1 = poly.bounds
    g_edge = rules.min_width_mm if cell.complement else rules.min_gap_mm
    if min(x0, y0) < -P / 2 + g_edge / 2 - 1e-9 or max(x1, y1) > P / 2 - g_edge / 2 + 1e-9:
        err.append("BOUNDARY")
    w, g = rules.min_width_mm, rules.min_gap_mm
    if cell.complement:
        w, g = g, w
    if _opens_away(poly, w):
        err.append("MIN_WIDTH" if not cell.complement else "MIN_GAP")
    if _opens_away(box(-P, -P, P, P).difference(poly), g):
        err.append("MIN_GAP" if not cell.complement else "MIN_WIDTH")
    mirrored = unary_union([box(a, -d, c, -b) for a, b, c, d in cell.rects])
    if poly.symmetric_difference(mirrored).area > 1e-6:
        err.append("SYMMETRY")
    n = len(getattr(poly, "geoms", [poly]))
    limit = {"nested_srr": 2, "coupled_srr": 2, "mask": 4}.get(cell.family, 1)
    if n > limit:
        err.append("CONNECTIVITY")
    return err


def complexity(cell: Cell) -> int:
    """Vertex count of the drawn polygons (objective J5)."""
    p = polygon(cell)
    n = 0
    for q in getattr(p, "geoms", [p]):
        q = q.simplify(1e-9)
        n += len(q.exterior.coords) - 1 + sum(len(i.coords) - 1 for i in q.interiors)
    return n
