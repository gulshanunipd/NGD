"""Finite-element deck (NGSolve, H(curl) tetrahedra).  .tools/fem/bin/python ngsolve_cell.py in.json out.npz

Same boundary-value problem as the MoM solver: zero-thickness sheet with the impedance Zs(f) of 35 um copper, loss
tangent constant with frequency, x periodic, E along y.  The mirror symmetry in y turns y = 0 and y = P/2 into
electric walls.  exp(+jwt).  The ports carry the exact absorbing condition of the zero-order wave.  Lengths in mm.
"""
import json, sys, time
import numpy as np
from ngsolve import *
from netgen.occ import *
cfg = json.load(open(sys.argv[1])); P, h, pad = cfg["period_mm"], cfg["h_mm"], cfg.get("pad_mm", 14.0)
SetNumThreads(cfg.get("threads", 2)); t0 = time.time()
air1 = Box(Pnt(-P/2, 0, 0), Pnt(P/2, P/2, pad)); sub = Box(Pnt(-P/2, 0, -h), Pnt(P/2, P/2, 0)); air2 = Box(Pnt(-P/2, 0, -h-pad), Pnt(P/2, P/2, -h))
air1.mat("air"); sub.mat("sub"); air2.mat("air")
metal = None
for x0, y0, x1, y1 in cfg["rects"]:
    y0 = max(y0, 0.0)
    if y1 <= y0: continue
    r = WorkPlane(Axes((0, 0, 0), Z, X)).MoveTo(x0, y0).Rectangle(x1 - x0, y1 - y0).Face()
    metal = r if metal is None else metal + r
metal.faces.name = "metal"; metal.faces.maxh = cfg["h_metal"]; metal.edges.maxh = cfg["h_edge"]
g = Glue([air1, sub, air2, metal])
for s in g.solids:
    s.faces.Min(X).Identify(s.faces.Max(X), "px", IdentificationType.PERIODIC)
for fc in g.faces:
    c = fc.center
    if abs(c.z - pad) < 1e-6: fc.name = "top"
    elif abs(c.z + h + pad) < 1e-6: fc.name = "bot"
    elif abs(c.y) < 1e-6 or abs(c.y - P/2) < 1e-6: fc.name = "wall"
mesh = Mesh(OCCGeometry(g).GenerateMesh(maxh=cfg.get("maxh", 3.0), grading=cfg.get("grading", .4)))
fes = Periodic(HCurl(mesh, order=cfg["order"], complex=True, dirichlet="wall"))
u, v = fes.TnT(); c0 = 299792458e3; eta0 = 376.730313668; mu0 = 4e-7 * np.pi
er = mesh.MaterialCF({"sub": cfg["eps_r"] * (1 - 1j * cfg["tan_d"])}, default=1)
area = P * P / 2
F = np.asarray(cfg["f_hz"], float); K = 2 * np.pi * F / c0
gam = (1 + 1j) * np.sqrt(np.pi * F * mu0 * cfg["sigma"]); ZS = gam / cfg["sigma"] / 2 / np.tanh(gam * cfg["t_um"] * 1e-6 / 2)
ports, sheet = u.Trace() * v.Trace() * ds("top|bot"), u.Trace() * v.Trace() * ds("metal")
coef = lambda i: (1.0, -K[i]**2, 1j * K[i], 1j * K[i] * eta0 / ZS[i])
rhs = lambda i: 2j * K[i] * np.exp(1j * K[i] * pad)
fd = fes.FreeDofs()
with TaskManager():
    mats = []
    for form in (curl(u) * curl(v) * dx, er * u * v * dx, ports, sheet):
        q = BilinearForm(fes, symmetric=False); q += form; q.Assemble(); mats.append(q.mat)
    l0 = LinearForm(v.Trace()[1] * ds("top")); l0.Assemble(); lb = LinearForm(v.Trace()[1] * ds("bot")); lb.Assemble()
    x = GridFunction(fes); proj = Projector(fd, True)


def snap(i):
    c = [complex(q) for q in coef(i)]
    a = BilinearForm(fes, symmetric=True, condense=True)
    a += c[0] * curl(u) * curl(v) * dx + c[1] * er * u * v * dx + c[2] * ports + c[3] * sheet
    b = LinearForm(complex(rhs(i)) * v.Trace()[1] * ds("top"))
    with TaskManager():
        a.Assemble(); b.Assemble(); inv = a.mat.Inverse(fes.FreeDofs(True), "sparsecholesky"); r = b.vec.CreateVector(); r.data = b.vec
        r.data += a.harmonic_extension_trans * r; x.vec.data = inv * r; x.vec.data += a.harmonic_extension * x.vec; x.vec.data += a.inner_solve * r
    return x.vec.FV().NumPy().copy()


# reduced basis: Galerkin projection on solved fields, enriched where the residual of the full system is largest
todo, done, Q, res = [0, len(F) - 1, len(F) // 2], [], None, np.inf
B0, BB = l0.vec.FV().NumPy() * np.array([bool(q) for q in fd]), lb.vec.FV().NumPy()
probe = np.unique(np.linspace(0, len(F) - 1, min(len(F), 41)).astype(int)); tmp = l0.vec.CreateVector(); w = l0.vec.CreateVector()
AQ = [np.zeros((fes.ndof, 0), complex) for _ in mats]; Q = np.zeros((fes.ndof, 0), complex)
while True:
    for i in todo:
        y = snap(i); done.append(i)
        for _ in range(2): y = y - Q @ (Q.conj().T @ y)
        y /= np.linalg.norm(y); Q = np.c_[Q, y]; w.FV().NumPy()[:] = y
        for n, mt in enumerate(mats):
            with TaskManager(): tmp.data = mt * w; tmp.data = proj * tmp
            AQ[n] = np.c_[AQ[n], tmp.FV().NumPy().copy()]
    G = [Q.T @ q for q in AQ]; r0 = Q.T @ B0
    C = np.array([np.linalg.solve(sum(c * g for c, g in zip(coef(i), G)), rhs(i) * r0) for i in range(len(F))])
    rn = np.array([np.linalg.norm(sum(c * (q @ C[i]) for c, q in zip(coef(i), AQ)) - rhs(i) * B0) / np.linalg.norm(rhs(i) * B0) for i in probe]); res = rn.max()
    print("snapshots", len(done), "residual", res, round(time.time() - t0, 1), flush=True)
    if res < cfg.get("tol", 1e-3) or len(done) >= 12: break
    todo = [int(probe[rn.argmax()])]
top, bot = C @ (Q.T @ l0.vec.FV().NumPy()) / area, C @ (Q.T @ BB) / area
s11, s21 = (top - np.exp(1j * K * pad)) * np.exp(1j * K * pad), bot * np.exp(1j * K * pad)
np.savez(sys.argv[2], f=F, s11=s11, s21=s21, ndof=fes.ndof, ne=mesh.ne, wall=time.time() - t0, residual=res, snapshots=len(done), config=json.dumps(cfg))
print(fes.ndof, mesh.ne, round(time.time() - t0, 1), flush=True)
