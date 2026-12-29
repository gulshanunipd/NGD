"""Conditional generators over (family, shape vector) and over binary masks."""
from __future__ import annotations
import copy
import math
import numpy as np
import torch
from torch import nn
from ..config import F_MAX, F_MIN
from ..geometry.cells import SHAPE_DIM, UNUSED, USED as _USED, pin
from .surrogate import NFAM, mlp, predict, tau_t

NC = 101                                   # condition samples of S21 over the band
USED = torch.as_tensor(_USED, dtype=torch.float32)
DESC = 3


def condition(f, s21, f0, tau0, xm, mode="full"):
    """Condition vector: Re/Im S21 on 101 points, three NGD descriptors, substrate.

    mode='descriptor' zeroes the complex response (ablation for RQ2).
    """
    s21 = np.atleast_2d(s21)
    g = np.linspace(F_MIN, F_MAX, NC)
    i = np.abs(np.asarray(f)[None] - g[:, None]).argmin(1)
    r = np.hstack([s21[:, i].real, s21[:, i].imag])
    i0 = np.abs(np.asarray(f)[None] - np.atleast_1d(f0)[:, None]).argmin(1)
    mag = np.abs(s21[np.arange(len(s21)), i0])
    if mode == "descriptor":
        r, mag = r * 0, mag * 0
    d = np.c_[(np.atleast_1d(f0) / 1e9 - 3), np.atleast_1d(tau0) * 1e9 / 5, mag]
    return np.hstack([r, d, np.atleast_2d(xm)]).astype(np.float32)


NCOND = 2 * NC + DESC + 3


class CondNet(nn.Module):
    def __init__(self, out=128):
        super().__init__()
        self.net = mlp(NCOND, out, 256, 2)

    def forward(self, c):
        return self.net(c)


class VectorCVAE(nn.Module):
    kind = "cvae"

    def __init__(self, z=8, w=256):
        super().__init__()
        self.z = z
        self.c = CondNet()
        self.enc = mlp(NFAM + SHAPE_DIM + 128, 2 * z, w, 3)
        self.dec = mlp(z + 128, NFAM + SHAPE_DIM, w, 3)

    def encode(self, x, h):
        m, lv = self.enc(torch.cat([x, h], 1)).chunk(2, 1)
        return m, lv.clamp(-8, 4)

    def decode(self, z, h):
        o = self.dec(torch.cat([z, h], 1))
        return o[:, :NFAM], torch.sigmoid(o[:, NFAM:])

    @torch.no_grad()
    def sample(self, cond, n, seed=0, temp=1.0):
        self.eval()
        g = torch.Generator().manual_seed(seed)
        z = torch.randn(n, self.z, generator=g) * temp
        h = self.c(torch.as_tensor(cond, dtype=torch.float32).reshape(1, -1)).expand(n, -1)
        lo, u = self.decode(z, h)
        fam = torch.multinomial(torch.softmax(lo, 1), 1, generator=g)[:, 0]
        return fam.numpy(), pin(fam.numpy(), u.numpy()), z.numpy()


class InverseMLP(nn.Module):
    """Deterministic one-to-one baseline."""
    kind = "inverse_mlp"

    def __init__(self, w=256):
        super().__init__()
        self.c = CondNet()
        self.dec = mlp(128, NFAM + SHAPE_DIM, w, 3)

    def forward(self, c):
        o = self.dec(self.c(c))
        return o[:, :NFAM], torch.sigmoid(o[:, NFAM:])


class VectorDiffusion(nn.Module):
    """DDPM over [scaled one-hot family, shape] with v = noise prediction."""
    kind = "diffusion"
    T = 200

    def __init__(self, w=384):
        super().__init__()
        self.c = CondNet()
        self.net = mlp(NFAM + SHAPE_DIM + 128 + 32, NFAM + SHAPE_DIM, w, 4)
        s = 0.008
        t = torch.arange(self.T + 1) / self.T
        ab = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        ab = ab / ab[0]
        self.register_buffer("beta", (1 - ab[1:] / ab[:-1]).clamp(max=0.999))
        self.register_buffer("ab", torch.cumprod(1 - self.beta, 0))

    def eps(self, x, t, h):
        k = torch.exp(torch.arange(16) * -math.log(1000) / 15)
        e = t[:, None].float() * k
        return self.net(torch.cat([x, h, e.sin(), e.cos()], 1))

    @torch.no_grad()
    def sample(self, cond, n, seed=0, temp=1.0):
        self.eval()
        g = torch.Generator().manual_seed(seed)
        h = self.c(torch.as_tensor(cond, dtype=torch.float32).reshape(1, -1)).expand(n, -1)
        x0 = x = torch.randn(n, NFAM + SHAPE_DIM, generator=g)
        for t in range(self.T - 1, -1, -1):
            b, ab = self.beta[t], self.ab[t]
            e = self.eps(x, torch.full((n,), t), h)
            p0 = ((x - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(-1, 1)
            abp = self.ab[t - 1] if t else torch.tensor(1.0)
            mu = abp.sqrt() * b / (1 - ab) * p0 + (1 - b).sqrt() * (1 - abp) / (1 - ab) * x
            x = mu + (b * (1 - abp) / (1 - ab)).sqrt() * torch.randn(x.shape, generator=g) * (t > 0)
        fam = x[:, :NFAM].argmax(1).numpy()
        return fam, pin(fam, ((x[:, NFAM:] + 1) / 2).clamp(0, 1).numpy()), x0.numpy()


def _recon(lo, u, x):
    fam = x[:, :NFAM].argmax(1)
    m = USED[fam]
    return nn.functional.cross_entropy(lo, fam) + 10 * (((u - x[:, NFAM:NFAM + SHAPE_DIM]).abs() * m).sum(1) / m.sum(1)).mean()


def train_vector(kind, X, C, S21, f, Xv, Cv, sur=None, epochs=150, bs=128, lr=1e-3, seed=0,
                 beta=0.05, l_sur=1.0, l_div=0.1):
    """X rows are surrogate features (family, shape, substrate).  sur: frozen surrogate for L_surrogate."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = dict(cvae=VectorCVAE, inverse_mlp=InverseMLP, diffusion=VectorDiffusion)[kind]()
    X, C, Xv, Cv = (torch.as_tensor(a, dtype=torch.float32) for a in (X, C, Xv, Cv))
    S = torch.as_tensor(S21, dtype=torch.complex64)
    ft = torch.as_tensor(f, dtype=torch.float32)
    if sur is not None:
        sur.eval()
        for p in sur.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(X) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    best, state, hist = np.inf, None, []

    def response_loss(lo, u, xb, sb, fade):
        """Straight-through family choice, then surrogate error weighted toward the notch."""
        p = torch.softmax(lo, 1)
        hard = nn.functional.one_hot(torch.multinomial(p, 1)[:, 0], NFAM).float()
        k = hard @ USED                     # unused inputs are pinned, so they cannot lower the loss
        xg = torch.cat([hard + p - p.detach(), u * k + UNUSED * (1 - k), xb[:, -3:]], 1)
        j = torch.as_tensor(rng.integers(0, 6) + np.arange(0, len(f) - 6, 6))
        _, s = sur(xg, ft[j])
        t = sb[:, j]
        return fade * ((s - t).abs() / (t.abs() + 0.1)).mean()

    def val():
        model.eval()
        with torch.no_grad():
            if kind == "diffusion":
                g = torch.Generator().manual_seed(1)
                return float(_dloss(Xv, Cv, g))
            h = model.c(Cv)
            if kind == "cvae":
                m, lv = model.encode(Xv[:, :-3], h)
                return float(_recon(*model.decode(m, h), Xv) + beta * _kl(m, lv))
            return float(_recon(*model(Cv), Xv))

    def _dloss(x, c, g=None):
        x0 = torch.cat([x[:, :NFAM] * 2 - 1, x[:, NFAM:NFAM + SHAPE_DIM] * 2 - 1], 1)
        t = torch.randint(0, model.T, (len(x),), generator=g)
        n = torch.randn(x0.shape, generator=g)
        ab = model.ab[t][:, None]
        return ((model.eps(ab.sqrt() * x0 + (1 - ab).sqrt() * n, t, model.c(c)) - n) ** 2).mean()

    def _kl(m, lv):
        return 0.5 * (m**2 + lv.exp() - 1 - lv).sum(1).mean()
    for ep in range(epochs):
        model.train()
        fade = min(1.0, ep / (0.3 * epochs))
        for b in torch.as_tensor(rng.permutation(len(X))).split(bs):
            x, c = X[b], C[b]
            if kind == "diffusion":
                loss = _dloss(x, c)
            elif kind == "inverse_mlp":
                lo, u = model(c)
                loss = _recon(lo, u, x)
                if sur is not None and l_sur:
                    loss = loss + l_sur * response_loss(lo, u, x, S[b], fade)
            else:
                h = model.c(c)
                m, lv = model.encode(x[:, :-3], h)
                z = m + torch.randn_like(m) * (lv / 2).exp()
                loss = _recon(*model.decode(z, h), x) + beta * _kl(m, lv)
                z1, z2 = torch.randn_like(z), torch.randn_like(z)
                lo1, u1 = model.decode(z1, h)
                if sur is not None and l_sur:
                    loss = loss + l_sur * response_loss(lo1, u1, x, S[b], fade)
                if l_div:                       # hinge on the distance between two prior draws
                    lo2, u2 = model.decode(z2, h)
                    p1, p2 = torch.softmax(lo1, 1), torch.softmax(lo2, 1)
                    k = USED[p1.argmax(1)]
                    d = ((u1 - u2).abs() * k).sum(1) / k.sum(1) + (p1 - p2).abs().sum(1) / 2
                    loss = loss + l_div * nn.functional.relu(0.3 - d).mean() / 0.3
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
        v = val(); hist.append(v)
        if v < best or ep < 0.35 * epochs:
            best, state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model.eval(), hist


class MaskCVAE(nn.Module):
    """Convolutional cVAE over the upper half (24 x 48) of a mirror-symmetric 48 x 48 mask."""
    def __init__(self, z=32):
        super().__init__()
        self.z = z
        self.c = CondNet()
        self.e = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.SiLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
                               nn.Conv2d(64, 96, 4, 2, 1), nn.SiLU(), nn.Flatten())
        self.em = nn.Linear(96 * 18 + 128, 2 * z)
        self.d0 = nn.Linear(z + 128, 96 * 18)
        self.d = nn.Sequential(nn.SiLU(), nn.ConvTranspose2d(96, 64, 4, 2, 1), nn.SiLU(),
                               nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(32, 16, 4, 2, 1),
                               nn.SiLU(), nn.Conv2d(16, 1, 3, padding=1))

    def encode(self, m, h):
        a, b = self.em(torch.cat([self.e(m), h], 1)).chunk(2, 1)
        return a, b.clamp(-8, 4)

    def decode(self, z, h):
        return self.d(self.d0(torch.cat([z, h], 1)).reshape(-1, 96, 3, 6))

    @torch.no_grad()
    def sample(self, cond, n, seed=0):
        self.eval()
        z = torch.randn(n, self.z, generator=torch.Generator().manual_seed(seed))
        h = self.c(torch.as_tensor(cond, dtype=torch.float32).reshape(1, -1)).expand(n, -1)
        up = (self.decode(z, h)[:, 0] > 0).numpy()
        return np.concatenate([up[:, ::-1], up], 1)          # rows ordered by increasing y


def feature_penalty(p):
    """Soft minimum-feature penalty: an isolated metal (or gap) pixel run of length one is penalised."""
    def run(q):
        a = nn.functional.pad(q, (1, 1, 0, 0), value=0)
        b = nn.functional.pad(q, (0, 0, 1, 1), mode="replicate")
        return (q * (1 - a[..., :-2]) * (1 - a[..., 2:])).mean() + (q * (1 - b[..., :-2, :]) * (1 - b[..., 2:, :])).mean()
    return run(p) + run(1 - p)


def train_mask(M, C, Mv, Cv, epochs=60, bs=128, lr=1e-3, beta=0.02, l_man=1.0, seed=0):
    """M: (n, 24, 48) binary upper halves."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MaskCVAE()
    M, C, Mv, Cv = (torch.as_tensor(np.asarray(a), dtype=torch.float32) for a in (M, C, Mv, Cv))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    def loss_fn(m, c, train):
        h = model.c(c)
        mu, lv = model.encode(m[:, None], h)
        z = mu + torch.randn_like(mu) * (lv / 2).exp() if train else mu
        lo = model.decode(z, h)[:, 0]
        p = torch.sigmoid(lo)
        dice = 1 - ((2 * (p * m).sum((1, 2)) + 1) / (p.sum((1, 2)) + m.sum((1, 2)) + 1)).mean()
        kl = 0.5 * (mu**2 + lv.exp() - 1 - lv).sum(1).mean()
        return 5 * nn.functional.binary_cross_entropy_with_logits(lo, m) + dice + beta * kl + l_man * feature_penalty(p)
    best, st = np.inf, None
    for ep in range(epochs):
        model.train()
        for b in torch.as_tensor(rng.permutation(len(M))).split(bs):
            l = loss_fn(M[b], C[b], True)
            opt.zero_grad(); l.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = float(loss_fn(Mv, Cv, False))
        if v < best:
            best, st = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(st)
    return model.eval()


def save(model, path, meta=None):
    torch.save(dict(kind=model.kind, state=model.state_dict(), meta=meta or {}), path)


def load(path):
    d = torch.load(path, weights_only=True)
    m = dict(cvae=VectorCVAE, inverse_mlp=InverseMLP, diffusion=VectorDiffusion)[d["kind"]]()
    m.load_state_dict(d["state"])
    return m.eval()
