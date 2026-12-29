"""Forward surrogates: (geometry, substrate) -> complex S11, S21.

The main model predicts the elements of a passive Foster network for the sheet,

    Ys(w) = jw C0 + 1/(R0 + jw L0) + sum_k 1/(Rk + jw Lk + 1/(jw Ck)),   all elements > 0,

and evaluates the slab transmission line exactly.  Every prediction is therefore passive and
causal by construction, and its group delay is that of a realisable circuit.
"""
from __future__ import annotations
import copy
import math
import numpy as np
import torch
from torch import nn
from ..config import F_MAX, F_MIN
from ..data import MAT_BOUNDS
from ..em.pmm import ETA0
from ..geometry.cells import FAMILIES, SHAPE_DIM, PARAMS, pin

NFAM = len(FAMILIES)
C0 = 299792458.0


def features(fam_idx, U, mat):
    """One-hot family (6), shape (7), normalised substrate (3)."""
    lo, hi = np.array(list(MAT_BOUNDS.values())).T
    return np.hstack([np.eye(NFAM)[np.asarray(fam_idx)], pin(fam_idx, U), (np.asarray(mat) - lo) / (hi - lo)]).astype(np.float32)


def df_features(df):
    fi = df.family.map({f: i for i, f in enumerate(FAMILIES)}).values
    return features(fi, df[[f"u{i}" for i in range(SHAPE_DIM)]].values, df[list(MAT_BOUNDS)].values)


def denorm_mat(xm):
    lo = torch.tensor([v[0] for v in MAT_BOUNDS.values()], dtype=xm.dtype, device=xm.device)
    hi = torch.tensor([v[1] for v in MAT_BOUNDS.values()], dtype=xm.dtype, device=xm.device)
    return lo + xm * (hi - lo)


def slab_t(f, xm):
    m = denorm_mat(xm)
    er = m[:, :1] * torch.complex(torch.ones_like(m[:, 1:2]), -m[:, 1:2])
    n = torch.sqrt(er)
    kh = 2 * math.pi * f / C0 * n * m[:, 2:3] * 1e-3
    t = torch.tan(kh)
    yin = n * (1 + 1j * n * t) / (n + 1j * t)            # normalised to 1/eta0
    return yin, 1 / (torch.cos(kh) + 1j / n * torch.sin(kh))


def mlp(i, o, w, d, p=0.0):
    L = []
    for _ in range(d):
        L += [nn.Linear(i, w), nn.SiLU()] + ([nn.Dropout(p)] if p else [])
        i = w
    return nn.Sequential(*L, nn.Linear(i, o))


class Encoder(nn.Module):
    """Parameter MLP, or mask CNN followed by a material MLP."""
    def __init__(self, out, kind="param", w=256, d=4):
        super().__init__()
        self.kind = kind
        if kind == "param":
            self.net = mlp(NFAM + SHAPE_DIM + 3, out, w, d)
        else:
            ch = [1, 32, 64, 128, 128]
            L = []
            for a, b in zip(ch[:-1], ch[1:]):
                L += [nn.Conv2d(a, b, 3, padding=1), nn.SiLU(), nn.Conv2d(b, b, 3, stride=2, padding=1), nn.SiLU()]
            self.cnn = nn.Sequential(*L, nn.Flatten())
            self.net = mlp(128 * 2 * 3 + 3, out, w, 2)

    def forward(self, x, mask=None):
        if self.kind == "param":
            return self.net(x)
        return self.net(torch.cat([self.cnn(mask), x[:, -3:]], 1))


class FosterNet(nn.Module):
    def __init__(self, K=4, kind="param", w=512, d=4):
        super().__init__()
        self.K = K
        # One output head per family: a pole plays a different physical role in each topology.
        self.enc = Encoder((3 + 3 * K) * NFAM, kind, w, d)
        self.register_buffer("f0k", torch.linspace(math.log(2.4), math.log(7.0), K))

    def elements(self, x, mask=None):
        o = (self.enc(x, mask).reshape(len(x), NFAM, -1) * x[:, :NFAM, None]).sum(1)
        sp = nn.functional.softplus
        a, k = o[:, :3], o[:, 3:].reshape(-1, 3, self.K)
        # Poles start broad (0.22 GHz) and evenly spread; narrow or saturating ones get trapped.
        # f in GHz, impedances in units of eta0: jw L -> j f l,  resonance f_k, strength g_k = 1/l_k, damping d_k
        return dict(c0=sp(a[:, :1]) * 0.05, g0=sp(a[:, 1:2] - 3), r0=sp(a[:, 2:3] - 5),
                    fk=torch.exp(self.f0k + k[:, 0]),
                    gk=torch.exp(k[:, 1] - 1.0), dk=torch.exp(k[:, 2] - 1.5))

    def forward(self, x, f, mask=None):
        e = self.elements(x, mask)
        g = f / 1e9
        s = 1j * g
        ys = s * e["c0"] + e["g0"] / (e["r0"] + s)
        G = g[:, None, :] if g.dim() == 2 else g[None, None, :]
        fk, gk, dk = (e[n][:, :, None] for n in ("fk", "gk", "dk"))
        ys = ys + (gk * 1j * G / (fk**2 - G**2 + 1j * G * dk)).sum(1)
        yin, t = slab_t(f if f.dim() == 2 else f[None], x[:, -3:])
        v = 2 / (1 + yin + ys)
        return v - 1, t * v


class DirectNet(nn.Module):
    """Unconstrained baseline: predicts Re/Im of S11 and S21 on a fixed 201-point grid."""
    N = 201

    def __init__(self, kind="param", w=512, d=4):
        super().__init__()
        self.enc = Encoder(4 * self.N, kind, w, d)

    def forward(self, x, f, mask=None):
        o = self.enc(x, mask).reshape(-1, 4, self.N)
        p = (f - F_MIN) / (F_MAX - F_MIN) * (self.N - 1)
        p = p.expand(len(x), -1) if p.dim() == 2 else p[None].expand(len(x), -1)
        i = p.long().clamp(0, self.N - 2)
        w = (p - i)[:, None]
        i = i[:, None].expand(-1, 4, -1)
        y = torch.gather(o, 2, i) * (1 - w) + torch.gather(o, 2, i + 1) * w
        return torch.complex(y[:, 0], y[:, 1]), torch.complex(y[:, 2], y[:, 3])


def tau_t(f, s):
    """Group delay in ns by central difference of the complex response (matches physics.ngd)."""
    df = (f[..., 2:] - f[..., :-2]) / 1e9
    return -((s[..., 2:] - s[..., :-2]) / df / s[..., 1:-1]).imag / (2 * math.pi)


def fit(model, X, S11, S21, F, Xv, S11v, S21v, masks=None, masks_v=None, epochs=200, bs=128, lr=2e-3,
        seed=0, device="cpu", tau_w=0.0, log=None, patience=40):
    """AdamW + cosine schedule on random frequency subsets; keeps the best validation weights."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    T = lambda a, t: torch.as_tensor(np.asarray(a), dtype=t, device=device)
    X, Xv, f = T(X, torch.float32), T(Xv, torch.float32), T(F, torch.float32)
    A, B, Av, Bv = (T(s, torch.complex64) for s in (S11, S21, S11v, S21v))
    m = None if masks is None else T(masks, torch.float32)
    mv = None if masks_v is None else T(masks_v, torch.float32)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(X) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    best, state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        for b in torch.as_tensor(rng.permutation(len(X)), device=device).split(bs):
            j = torch.as_tensor(rng.integers(0, 6) + np.arange(0, len(F) - 6, 6), device=device)
            p11, p21 = model(X[b], f[j], None if m is None else m[b])
            t = B[b][:, j]
            # magnitude weighting by 1/|S21| keeps the notch, where the delay lives, in the loss
            wgt = 1 / (t.abs() + 0.1)
            loss = ((p21 - t).abs() * wgt).mean() + (p11 - A[b][:, j]).abs().mean()
            if tau_w and ep > epochs // 3:
                loss = loss + tau_w * nn.functional.smooth_l1_loss(tau_t(f[j], p21), tau_t(f[j], t))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
        p11, p21 = predict(model, Xv, f[::4], mv)
        v = float((p21 - Bv[:, ::4]).abs().mean() + (p11 - Av[:, ::4]).abs().mean())
        hist.append(v)
        if v < best:
            best, state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if log and ep % 20 == 0:
            log(ep, v)
        if bad > patience:
            break
    model.load_state_dict(state)
    model.eval()
    return model, hist


@torch.no_grad()
def predict(model, X, f, masks=None, bs=512):
    model.eval()
    o = [model(X[i:i + bs], f, None if masks is None else masks[i:i + bs]) for i in range(0, len(X), bs)]
    return torch.cat([a for a, _ in o]), torch.cat([b for _, b in o])


class Ensemble:
    """Deep ensemble; the spread of S21 is the uncertainty score."""
    def __init__(self, models, meta=None):
        self.models, self.meta = [m.eval() for m in models], meta or {}

    def __call__(self, X, f):
        X, f = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(f, dtype=torch.float32)
        o = [predict(m, X, f) for m in self.models]
        s11, s21 = torch.stack([a for a, _ in o]).numpy(), torch.stack([b for _, b in o]).numpy()
        return s11.mean(0), s21.mean(0), np.sqrt((np.abs(s21 - s21.mean(0)) ** 2).mean(0)), s21

    def save(self, path):
        torch.save(dict(states=[m.state_dict() for m in self.models], K=self.models[0].K, meta=self.meta), path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, weights_only=True)
        ms = []
        for s in d["states"]:
            m = FosterNet(d["K"]); m.load_state_dict(s); ms.append(m)
        return cls(ms, d["meta"])
