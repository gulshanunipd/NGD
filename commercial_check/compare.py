"""Compares a Touchstone file from CST or HFSS with the paper's results for one final design.

    python compare.py results/fr4_3p5ghz_hfss_wide.s4p

Needs numpy, scipy and matplotlib.  The design is read from the file name, or given with --design.
Writes a table row (results/summary.csv) and a figure next to the input file.
"""
import argparse, csv, re, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
CASES = ("fr4_2p6ghz", "fr4_3p5ghz", "fr4_3ghz")
DELAY_TOL, MAG_TOL_DB = 0.20, 1.5            # the pass rule of the paper
db = lambda s: 20 * np.log10(np.maximum(np.abs(s), 1e-12))


def read_touchstone(path):
    """Version 1 files, 2 or 4 ports.  Returns f (Hz) and S[k, i, j]."""
    m = re.search(r"\.s(\d+)p$", str(path), re.I)
    if not m:
        sys.exit("The file name must end in .s2p or .s4p")
    n, unit, kind, fmt, v = int(m[1]), 1e9, "S", "MA", []
    for line in Path(path).read_text(errors="replace").splitlines():
        line = line.split("!")[0].strip()
        if line.startswith("["):
            sys.exit("This is a Touchstone version 2 file; please export version 1.")
        if line.startswith("#"):
            for w in line[1:].upper().split():
                if w in ("HZ", "KHZ", "MHZ", "GHZ"):
                    unit = dict(HZ=1., KHZ=1e3, MHZ=1e6, GHZ=1e9)[w]
                elif w in ("S", "Y", "Z", "G", "H"):
                    kind = w
                elif w in ("MA", "DB", "RI"):
                    fmt = w
        elif line:
            v += [float(x) for x in line.split()]
    if kind != "S":
        sys.exit("The file does not hold S-parameters.")
    w = 1 + 2 * n * n
    if not v or len(v) % w:
        sys.exit("The number of values does not fit a %d-port file." % n)
    a = np.array(v).reshape(-1, w)
    x, y = a[:, 1::2], a[:, 2::2]
    s = x + 1j * y if fmt == "RI" else (x if fmt == "MA" else 10 ** (x / 20)) * np.exp(1j * np.radians(y))
    s = s.reshape(-1, n, n)
    f, k = np.unique(a[:, 0] * unit, return_index=True)
    return f, (s.transpose(0, 2, 1) if n == 2 else s)[k]      # 2-port files list S21 before S12


def group_delay(f, s):
    return -np.imag(np.gradient(s, f, edge_order=2) / s) / (2 * np.pi)


def score(f, s, r):
    """Peak delay, delay error and level error in the 20 MHz band, as in the paper."""
    b, t, i = r["in_band"] > 0, group_delay(f, s), 0
    i = int(np.argmin(t))
    j = np.abs(t[b] - r["target_delay_s"][b]).mean() / np.abs(r["target_delay_s"][b]).mean()
    d = np.abs(db(s[b]) - db(r["target"][b])).mean()
    return dict(f0_ghz=f[i] / 1e9, delay_ns=t[i] * 1e9, s21_db=db(s[i]), delay_error=j, level_error_db=d,
                passes=bool(j <= DELAY_TOL and d <= MAG_TOL_DB))


def pairs(s):
    """Transmission entries (i, j), one per polarisation, and the largest cross-polar level in dB."""
    n = s.shape[1]
    if n == 2:
        return [(1, 0)], None
    if n != 4:
        sys.exit("Expected 2 or 4 ports (two sides, one or two polarisations).")
    level = [np.abs(s[:, j, 0]).mean() for j in range(1, 4)]
    a = 1 + int(np.argmax(level))
    b = [k for k in (1, 2, 3) if k != a]
    return [(a, 0), (b[1], b[0])], db(max(np.abs(s[:, k, 0]).max() for k in b))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path)
    ap.add_argument("--design", choices=sorted(CASES))
    ap.add_argument("--entry", metavar="I,J", help="use this S-parameter (for example 3,1) instead of choosing the polarisation automatically")
    ap.add_argument("--label", help="name used in the table and figure; default: the file name")
    a = ap.parse_args()
    case = a.design or next((c for c in CASES if c in a.file.name.lower()), None)
    if case is None:
        sys.exit("The design is not in the file name; add for example --design fr4_3p5ghz")
    r = np.genfromtxt(HERE / "reference" / (case + ".csv"), delimiter=",", names=True)
    g = r["f_hz"]
    r = dict(in_band=r["in_band"], target_delay_s=r["target_delay_s"], target=r["target_re"] + 1j * r["target_im"],
             mom=r["mom_re"] + 1j * r["mom_im"], fem=r["fem_re"] + 1j * r["fem_im"])
    f, S = read_touchstone(a.file)
    band = g[r["in_band"] > 0]
    if f[0] > band[0] or f[-1] < band[-1]:
        sys.exit("The sweep does not cover the design band %.3f to %.3f GHz." % (band[0] / 1e9, band[-1] / 1e9))
    step = np.diff(f)[(f[1:] >= band[0]) & (f[:-1] <= band[-1])].max()
    if step > 2.01e6:
        sys.exit("The frequency step near the resonance is %.1f MHz. Delay needs 2 MHz or finer; please re-export." % (step / 1e6))
    k = (g >= f[0]) & (g <= f[-1])
    g, r = g[k], {q: v[k] for q, v in r.items()}
    on_grid = lambda e: CubicSpline(f, S[:, e[0], e[1]])(g)

    warn, note = [], []
    if a.entry:
        i, j = (int(x) - 1 for x in a.entry.split(","))
        use = (i, j)
    else:
        cand, cross = pairs(S)
        gap = [np.abs(on_grid(e) - r["mom"]).mean() for e in cand]
        use = cand[int(np.argmin(gap))]
        if len(cand) == 2:
            note.append("Polarisation: used S%d%d (mean distance to our curve %.3f; the other polarisation, S%d%d, %.3f)."
                        % (use[0] + 1, use[1] + 1, min(gap), *(q + 1 for q in cand[int(np.argmax(gap))]), max(gap)))
            if min(gap) > .5 * max(gap):
                warn.append("The two polarisations are not clearly told apart. Check which mode has its electric field along y and give it with --entry.")
            if cross > -30:
                warn.append("Cross-polar transmission reaches %.0f dB; this symmetric cell should have almost none. Check the port modes and mesh." % cross)
    s = on_grid(use)
    if np.abs(S).max() > 1.01:
        warn.append("Some |S| exceed 1. Check the port settings.")

    # Far from the resonance both codes must agree, unless the port planes or the port impedance differ.
    f0 = band.mean()
    far = np.abs(g - f0) > 1.0e8
    if min((far & (g < f0)).sum(), (far & (g > f0)).sum()) > 20:
        x = np.unwrap(np.angle(s / r["mom"]))
        ps = [-np.polyfit(2 * np.pi * (g[q] - f0), x[q], 1)[0] * 1e12 for q in (far & (g < f0), far & (g > f0))]
        extra, lev = np.mean(ps), np.abs(db(s[far]) - db(r["mom"][far])).mean()
        note.append("Away from the resonance: extra delay %.0f ps, level difference %.2f dB (both should be near zero)." % (extra, lev))
        if abs(extra) > 40 and lev <= 0.5:
            warn.append("Extra delay of %.0f ps away from the resonance. The ports are probably not de-embedded to the copper plane and the back of the slab (40 mm of air adds 133 ps)." % extra)
        if lev > 0.5:
            warn.append("The level differs by %.1f dB away from the resonance. Most likely the export was renormalised (for example to 50 ohm); fix this first. Otherwise check the materials." % lev)
    else:
        note.append("The sweep is too narrow to check the port planes; run the wide sweep file as well.")

    out = score(g, s, r)
    if not g[0] < out["f0_ghz"] * 1e9 < g[-1]:
        warn.append("The strongest negative delay is at the edge of the sweep; the resonance may lie outside.")
    if out["delay_ns"] >= 0:
        warn.append("No negative delay was found in this sweep.")
    rows = [("Moment method (paper)", score(g, r["mom"], r)), ("Finite elements (paper)", score(g, r["fem"], r)), (a.label or a.file.stem, out)]
    print("\nDesign %s, target %.2f ns at %.1f GHz\n" % (case, r["target_delay_s"][np.argmin(np.abs(g - f0))] * 1e9, f0 / 1e9))
    print("%-34s %8s %10s %9s %12s %12s  %s" % ("", "f0 GHz", "delay ns", "S21 dB", "delay err %", "level err dB", "pass"))
    for q, z in rows:
        print("%-34s %8.4f %10.2f %9.2f %12.0f %12.2f  %s" % (q[:34], z["f0_ghz"], z["delay_ns"], z["s21_db"], 100 * z["delay_error"], z["level_error_db"], "yes" if z["passes"] else "no"))
    print("\nPass: delay error at most 20 % and level error at most 1.5 dB over the 20 MHz band.\n")
    for q in note:
        print(q)
    for q in warn:
        print("WARNING:", q)

    (HERE / "results").mkdir(exist_ok=True)
    table = HERE / "results/summary.csv"
    old = []
    if table.exists():
        with table.open(newline="") as h:
            old = [q for q in csv.DictReader(h) if q["file"] != a.file.name]
    new = dict(file=a.file.name, design=case, label=rows[2][0], **{q: ("%.4f" % v if not isinstance(v, bool) else v) for q, v in out.items()}, warnings=len(warn))
    with table.open("w", newline="") as h:
        w = csv.DictWriter(h, list(new)); w.writeheader(); w.writerows(old + [new])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(6, 5.6), sharex=True, constrained_layout=True)
    curves = [("Target", r["target"], "#8a8a8a", "--"), ("Moment method", r["mom"], "#2a78d6", "-"), ("Finite elements", r["fem"], "#1baf7a", "-"), (rows[2][0], s, "#d1495b", "-")]
    for q, y, c, l in curves:
        ax[0].plot(g / 1e9, group_delay(g, y) * 1e9, l, color=c, lw=1.8, label=q)
        ax[1].plot(g / 1e9, db(y), l, color=c, lw=1.8)
    for x in ax:
        x.axvspan(band[0] / 1e9, band[-1] / 1e9, color="0.92", zorder=0); x.grid(color="0.9", lw=.6); x.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Group delay (ns)"); ax[1].set_ylabel("|S21| (dB)"); ax[1].set_xlabel("Frequency (GHz)")
    ax[0].legend(frameon=False, fontsize=8, loc="lower left")
    png = a.file.with_name(a.file.stem + "_comparison.png")
    fig.savefig(png, dpi=200)
    print("\nFigure:", png, "\nTable: ", table)


if __name__ == "__main__":
    main()
