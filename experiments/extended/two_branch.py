"""Delay-bandwidth product of two parallel resonances against Eq. (6) at the same transmission.  -> results/extended/two_branch.json"""
import json, numpy as np
from gengnd.config import ROOT
from gengnd.physics.ngd import group_delay
from gengnd.physics.theory import band_product
f0 = 3e9; out = {}
for Q in (60, 300):
    f = np.arange(f0 * (1 - 9 / Q), f0 * (1 + 9 / Q), f0 / Q / 600); rows = []
    for sep in (0, .25, .5, 1, 1.5, 2, 3, 5, 8):                                          # distance of the resonances in units of f0/Q
        for g1 in (.25, .5, 1, 2, 4, 9):
            for g2 in (.25, .5, 1, 2, 4, 9):
                fa, fb = f0 * (1 - sep / Q / 2), f0 * (1 + sep / Q / 2); s = 1 / (1 + g1 / (1 + 1j * Q * (f / fa - fa / f)) + g2 / (1 + 1j * Q * (f / fb - fb / f))); t = group_delay(f, s); j = int(t.argmin()); a, b = np.flatnonzero(t[:j] > 0), np.flatnonzero(t[j:] > 0)
                if t[j] < 0 and len(a) and len(b): rows.append((sep, abs(t[j]) * (f[j + b[0]] - f[a[-1]]) / band_product(abs(s[j]))))
    r = np.array(rows); out[Q] = {str(s): [float(v) for v in (r[r[:, 0] == s, 1].min(), np.median(r[r[:, 0] == s, 1]), r[r[:, 0] == s, 1].max())] for s in np.unique(r[:, 0])}
    print(Q, {k: np.round(v, 3).tolist() for k, v in out[Q].items()})
json.dump(out, open(ROOT / "results/extended/two_branch.json", "w"), indent=1)
