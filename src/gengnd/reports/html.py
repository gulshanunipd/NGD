"""Self-contained HTML run report (no network access needed)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from jinja2 import Environment


def polyline(x, y, x0, x1, y0, y1, w=300, h=150):
    k = (x >= x0) & (x <= x1)
    px, py = (x[k] - x0) / (x1 - x0) * w, h - (np.clip(y[k], y0, y1) - y0) / (y1 - y0) * h
    return " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(px, py))


T = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GenNGD report {{ s.run_id }}</title><style>
body{font:15px/1.5 system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#1c2321}
h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem}table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px solid #d5dbd6;padding:.35rem .6rem;text-align:left;font-variant-numeric:tabular-nums}
.c{display:grid;grid-template-columns:170px 1fr 1fr;gap:1.2rem;border-top:1px solid #d5dbd6;padding:1rem 0;align-items:start}
.c>*{min-width:0}svg.p{width:100%;height:auto;overflow:visible}.ok{color:#19663c}.no{color:#8a4b08}.n{background:#fff6e0;padding:.6rem 1rem}
code{word-break:break-all}@media(max-width:700px){.c{grid-template-columns:1fr}}</style>
<h1>GenNGD design report: {{ s.spec.name }}</h1><p>Run <code>{{ s.run_id }}</code>, {{ s.created }}</p>
{% for n in s.notes %}<p class="n">{{ n }}</p>{% endfor %}
<h2>Target</h2><table><tr><th>Centre</th><th>Delay</th><th>|S21| at centre</th><th>Band</th><th>Substrate</th></tr>
<tr><td>{{ '%.3f'|format(s.target.f0_ghz) }} GHz</td><td>{{ '%.2f'|format(s.target.delay_ns) }} ns</td><td>{{ '%.1f'|format(s.target.s21_db) }} dB</td>
<td>{{ s.spec.ngd.band_mhz }} MHz</td><td>{{ s.spec.material.name }}, εr {{ s.spec.material.eps_r }}, tan δ {{ s.spec.material.tan_d }}, {{ s.spec.material.h_mm }} mm</td></tr></table>
<h2>Candidates</h2><p>{{ s.n_generated }} geometries generated, {{ s.n_manufacturable }} manufacturable, {{ s.candidates|length }} simulated, <b>{{ s.n_validated }} validated</b>.
A design counts as validated only when its full-wave response meets every limit. Solid line: full wave. Dashed: target.</p>
{% for c in s.candidates %}<div class="c"><div>{{ c.svg|safe }}</div><div><b>{{ c.id }}</b>, {{ c.family|replace('_',' ') }}<br>
<span class="{{ 'ok' if c.status=='validated' else 'no' }}">{{ c.status|replace('_',' ') }}</span>{% if c.out_of_distribution %}, outside training distribution{% endif %}
{% if c.fullwave %}<table><tr><td>Delay at centre</td><td>{{ '%.2f'|format(c.fullwave.delay_center_ns) }} ns</td></tr><tr><td>Mean delay error</td><td>{{ '%.0f'|format(100*c.fullwave.J1_delay) }}%</td></tr>
<tr><td>Mean insertion loss</td><td>{{ '%.1f'|format(c.fullwave.J2_il_db) }} dB</td></tr><tr><td>Worst return loss</td><td>{{ '%.1f'|format(c.fullwave.rl_min_db) }} dB</td></tr>
{% if c.tolerance %}<tr><td>Tolerance pass rate</td><td>{{ '%.0f'|format(100*c.tolerance.pass_rate) }}% of {{ c.tolerance.n_ok }}</td></tr>{% endif %}</table>{% endif %}</div>
<div>{% if c.plot %}<svg class="p" viewBox="-34 -6 344 178" role="img" aria-label="Group delay of {{ c.id }}"><line x1="0" x2="300" y1="{{ c.plot.z }}" y2="{{ c.plot.z }}" stroke="#aab4ad"/>
<polyline points="{{ c.plot.t }}" fill="none" stroke="#8a4b08" stroke-dasharray="5 4" stroke-width="1.6"/><polyline points="{{ c.plot.s }}" fill="none" stroke="#0b6e5f" stroke-width="2"/>
<text x="0" y="168" font-size="10">{{ c.plot.x0 }}</text><text x="300" y="168" font-size="10" text-anchor="end">{{ c.plot.x1 }} GHz</text>
<text x="-4" y="{{ c.plot.z+3 }}" font-size="10" text-anchor="end">0</text><text x="-4" y="152" font-size="10" text-anchor="end">{{ c.plot.y0 }} ns</text></svg>{% endif %}</div></div>{% endfor %}
<h2>Provenance</h2><table>{% for k,v in s.provenance.items() %}<tr><td>{{ k }}</td><td><code>{{ v }}</code></td></tr>{% endfor %}</table>
<p>Negative group delay reshapes a pulse inside a finite band. It does not carry information faster than light.</p></html>"""


def write(run: Path):
    s = json.loads((run / "summary.json").read_text())
    g = np.genfromtxt(run / "target_curve.csv", delimiter=",", names=True)
    f0 = s["target"]["f0_ghz"]
    x0, x1 = max(2.0, f0 - 0.3), min(4.0, f0 + 0.3)
    for c in s["candidates"]:
        p = run / f"{c['id']}_sparams.csv"
        if p.exists():
            d = np.genfromtxt(p, delimiter=",", names=True)
            f = d["frequency_hz"] / 1e9
            a, b = d["group_delay_s"] * 1e9, g["group_delay_s"] * 1e9
            k = (f >= x0) & (f <= x1)
            lo, hi = min(a[k].min(), b[k].min()) * 1.05, max(a[k].max(), b[k].max(), 0.1) * 1.1
            c["plot"] = dict(s=polyline(f, a, x0, x1, lo, hi), t=polyline(f, b, x0, x1, lo, hi), z=150 + lo / (hi - lo) * 150,
                             x0=f"{x0:.2f}", x1=f"{x1:.2f}", y0=f"{lo:.1f}")
    (run / "report.html").write_text(Environment(autoescape=True).from_string(T).render(s=s))
