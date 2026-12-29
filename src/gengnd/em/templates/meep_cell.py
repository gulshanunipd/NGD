"""Meep FDTD deck.  Runs in its own environment: mpirun -np N python meep_cell.py in.json out.npz

Lengths in mm (c = 1).  Substrate loss is a D-conductivity matched to tan_d at f_ref.
Copper is PEC, one voxel thick, sitting on the substrate.  S-parameters come from the
plane-averaged Ey (zero-order Floquet mode) and are referred to the same planes as the
MoM solver; Meep's exp(-iwt) phasors are conjugated on output.
"""
import json, sys, time
import numpy as np
import meep as mp

cfg = json.load(open(sys.argv[1]))
res, P, h = cfg["resolution"], cfg["period_mm"], cfg["h_mm"]
pad, dpml = cfg.get("pad_mm", 15.0), cfg.get("pml_mm", 20.0)
c_mm = 299792458e3
fmin, fmax, nf = cfg["f_min_hz"] / c_mm, cfg["f_max_hz"] / c_mm, cfg["n_freq"]
fc, df = (fmin + fmax) / 2, cfg.get("bw_factor", 1.6) * (fmax - fmin)
dx = 1 / res
sz = round((2 * (pad + dpml) + h) * res) / res
z_sheet = h / 2                       # incidence from +z
sub = mp.Medium(epsilon=cfg["eps_r"],
                D_conductivity=2 * np.pi * cfg["f_ref_hz"] / c_mm * cfg["tan_d"])
sub_geo = [mp.Block(mp.Vector3(mp.inf, mp.inf, h), center=mp.Vector3(), material=sub)]
metal = [mp.Block(mp.Vector3(x1 - x0, y1 - y0, dx),
                  center=mp.Vector3((x0 + x1) / 2, (y0 + y1) / 2, z_sheet + dx / 2),
                  material=mp.metal) for x0, y0, x1, y1 in cfg["rects"]]
z1, z2 = z_sheet + pad * 0.8, -h / 2 - pad * 0.8


def run(geo, P):
    """The empty reference is laterally uniform, so it uses a 4-voxel period."""
    src = [mp.Source(mp.GaussianSource(fc, fwidth=df), component=mp.Ey,
                     center=mp.Vector3(0, 0, sz / 2 - dpml - 0.5), size=mp.Vector3(P, P, 0))]
    s = mp.Simulation(cell_size=mp.Vector3(P, P, sz), resolution=res, geometry=geo, sources=src, k_point=mp.Vector3(),
                      boundary_layers=[mp.PML(dpml, direction=mp.Z)], force_complex_fields=False,
                      symmetries=[mp.Mirror(mp.Y, phase=-1)], eps_averaging=True)
    mon = [s.add_dft_fields([mp.Ey], list(np.linspace(fmin, fmax, nf)), center=mp.Vector3(0, 0, z), size=mp.Vector3(P, P, 0),
                            decimation_factor=cfg.get("decimation", 0))
           for z in (z1, z2)]
    # Fixed ring-down keeps truncation error explicit; vary t_ring_mm to test convergence.
    s.run(until_after_sources=cfg.get("t_ring_mm", 3000) if geo else 300)
    out = np.array([[np.mean(s.get_dft_array(m, mp.Ey, i)) for i in range(nf)] for m in mon])
    return out, s.meep_time()


t0 = time.time()
ref, _ = run([], 4 * dx)
tot, tsim = run(sub_geo + metal, P if metal else 4 * dx)
f = np.linspace(fmin, fmax, nf)
k = 2 * np.pi * f
s11 = np.conj((tot[0] - ref[0]) / ref[0] * np.exp(-2j * k * (z1 - z_sheet)))
s21 = np.conj(tot[1] / ref[1] * np.exp(1j * k * h))
if mp.am_master():
    np.savez(sys.argv[2], f=f * c_mm, s11=s11, s21=s21, wall=time.time() - t0, tsim=tsim,
             version=mp.__version__, config=json.dumps(cfg))
