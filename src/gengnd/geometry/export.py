"""SVG, GDSII and JSON geometry export."""
from __future__ import annotations
import json
from pathlib import Path
import gdstk
from ..em.adapters import geometry_dict
from .cells import Cell
from .validate import polygon


def _polys(cell):
    p = polygon(cell)
    return list(getattr(p, "geoms", [p]))


def svg(cell: Cell, px=240) -> str:
    P = cell.period_mm
    d = ""
    for q in _polys(cell):
        for ring in [q.exterior, *q.interiors]:
            d += "M" + "L".join(f"{x + P / 2:.4f},{P / 2 - y:.4f}" for x, y in list(ring.coords)[:-1]) + "Z"
    bg, fg = ("#b87333", "#e9efe4") if cell.complement else ("#e9efe4", "#b87333")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {P} {P}" width="{px}" height="{px}" role="img" '
            f'aria-label="{cell.family} unit cell"><rect width="{P}" height="{P}" fill="{bg}"/>'
            f'<path d="{d}" fill="{fg}" fill-rule="evenodd"/></svg>')


def gds(cell: Cell, path: Path, name="CELL"):
    """Layer 1 = copper, layer 10 = unit-cell outline.  Units: mm written on a 1 nm grid."""
    lib = gdstk.Library(unit=1e-3, precision=1e-9)
    c = lib.new_cell(name)
    P = cell.period_mm
    outline = gdstk.rectangle((-P / 2, -P / 2), (P / 2, P / 2), layer=10)
    m = gdstk.boolean([gdstk.rectangle(r[:2], r[2:]) for r in cell.rects], [], "or", precision=1e-6, layer=1)
    if cell.complement:
        m = gdstk.boolean([gdstk.rectangle((-P / 2, -P / 2), (P / 2, P / 2))], m, "not", precision=1e-6, layer=1)
    c.add(outline, *m)
    lib.write_gds(str(path))


def to_json(cell: Cell) -> str:
    return json.dumps(dict(geometry_dict(cell), rects_mm=[list(r) for r in cell.rects]), indent=1)
